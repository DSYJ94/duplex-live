class CaptureFrames extends AudioWorkletProcessor {
  constructor(options = {}) {
    super();
    this.frame = new Float32Array(1920);
    this.offset = 0;
    const threshold = options.processorOptions?.onsetThreshold;
    if (Number.isFinite(threshold) && threshold > 0) {
      const barge = options.processorOptions?.bargeThreshold;
      const minOnset = options.processorOptions?.minOnsetWindows;
      this.onsetPower = threshold ** 2;
      this.bargePower = (Number.isFinite(barge) && barge > 0 ? barge : threshold) ** 2;
      this.minOnsetWindows = Number.isInteger(minOnset) && minOnset >= 1 ? minOnset : 2;
      this.speechBandFilter = options.processorOptions?.speechBandFilter === true;
      this.bargeTotalWindows = this.speechBandFilter ? 18 : 14;
      this.bargeMinVoiced = this.speechBandFilter ? 12 : 8;
      this.hpPrev = 0;
      this.xPrev = 0;
      this.playing = false;
      this.windowSize = Math.round(sampleRate / 100);
      this.windowSamples = this.windowPower = this.voicedWindows = this.quietWindows = 0;
      this.inputSamples = 0;
      this.armed = true;
      this.confirmBargeIn = options.processorOptions?.confirmBargeIn === true;
      this.barge = null;
      this.port.onmessage = ({data}) => {
        if (data?.kind !== 'config') return;
        if (typeof data.playing === 'boolean') this.playing = data.playing;
        if (Number.isFinite(data.onsetThreshold) && data.onsetThreshold > 0) {
          this.onsetPower = data.onsetThreshold ** 2;
        }
      };
    }
  }
  observeOnset(sample) {
    this.inputSamples++;
    let s = sample;
    if (this.speechBandFilter) {
      const hp = 0.936 * (this.hpPrev + sample - this.xPrev);
      this.hpPrev = hp;
      this.xPrev = sample;
      s = hp;
    }
    this.windowPower += s * s;
    if (++this.windowSamples < this.windowSize) return;
    const activePower = this.playing ? this.bargePower : this.onsetPower;
    const voiced = this.windowPower >= this.windowSize * activePower;
    this.windowPower = this.windowSamples = 0;
    if (this.barge) {
      this.barge.voiced += Number(voiced);
      this.barge.windows++;
      if (this.speechBandFilter && this.barge.voiced >= this.bargeMinVoiced) {
        this.port.postMessage({kind: 'barge_confirmed', sample: this.barge.sample});
        this.barge = null;
      } else if (this.barge.windows === this.bargeTotalWindows) {
        this.port.postMessage({kind: this.barge.voiced >= this.bargeMinVoiced ? 'barge_confirmed' : 'barge_brief',
          sample: this.barge.sample});
        this.barge = null;
      }
    }
    if (voiced) {
      this.quietWindows = 0;
      if (++this.voicedWindows >= this.minOnsetWindows && this.armed && !this.barge) {
        this.armed = false;
        this.port.postMessage({kind: 'voiced_onset', sample: this.inputSamples});
        if (this.confirmBargeIn) this.barge = {sample: this.inputSamples, windows: 0, voiced: 0};
      }
    } else {
      this.voicedWindows = 0;
      if (++this.quietWindows >= 2) this.armed = true;
    }
  }
  process(inputs, outputs) {
    for (const channels of outputs) for (const channel of channels) channel.fill(0);
    const mono = inputs[0]?.[0];
    if (mono) for (let i = 0; i < mono.length; i++) {
      const sample = mono[i];
      this.frame[this.offset++] = sample;
      if (this.onsetPower !== undefined) this.observeOnset(sample);
      if (this.offset === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Float32Array(1920); this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('capture-frames', CaptureFrames);
