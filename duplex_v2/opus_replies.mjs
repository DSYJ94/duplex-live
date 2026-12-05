// Recover speech packets without ever playing data for a retired speech generation.
const FRAME = 480;
const PRIMING = 60;
const HEADER = 16;
const MAX_AHEAD = 24;
const OPUS = {codec:'opus', sampleRate:24000, numberOfChannels:1};

export class OpusReplies {
  constructor({play, loss, fail}) {
    this.play = play;
    this.loss = loss;
    this.fail = fail;
    this.active = null;
    this.highest = 0;
    this.early = new Map();
    this.earlyOwner = 0;
  }

  begin(id) {
    if (!Number.isSafeInteger(id) || id <= this.highest) return false;
    if (this.active) this.retire(this.active.id);
    this.highest = id;
    const state = {id, decodeAt:0, playAt:0, metadata:new Map(), decoded:new Map(),
      reorderMs:40, last:0, pending:this.earlyOwner === id ? this.early : new Map(), timer:null};
    state.decoder = new AudioDecoder({output:audio => this.decoded(state, audio), error:() => this.failed(state)});
    state.decoder.configure(OPUS);
    this.active = state;
    if (this.earlyOwner <= id) { this.early = new Map(); this.earlyOwner = 0; }
    this.decode(state);
    return true;
  }

  retire(id) {
    if (!Number.isSafeInteger(id) || id < 1) return;
    this.highest = Math.max(this.highest, id);
    if (this.earlyOwner <= this.highest) { this.early = new Map(); this.earlyOwner = 0; }
    if (this.active?.id !== id) return;
    const state = this.active;
    this.active = null;
    clearTimeout(state.timer);
    if (state.decoder.state !== 'closed') state.decoder.close();
  }

  append(data) {
    if (!(data instanceof ArrayBuffer) || data.byteLength <= HEADER || data.byteLength > HEADER + 1275) return false;
    const view = new DataView(data);
    const id = view.getUint32(0, true), ordinal = view.getUint32(4, true), sequence = view.getUint32(8, true);
    const skip = view.getUint16(12, true), count = view.getUint16(14, true);
    if (!id || !count || skip + count > FRAME || sequence < ordinal) return false;
    const packet = {ordinal, sequence, skip, count, data:new Uint8Array(data, HEADER)};
    const state = this.active;
    if (state?.id === id) {
      if (ordinal < state.decodeAt || ordinal >= state.playAt + MAX_AHEAD || state.pending.has(ordinal)) return false;
      state.pending.set(ordinal, packet);
      this.decode(state);
      return true;
    }
    if (id <= this.highest || id < this.earlyOwner || ordinal >= MAX_AHEAD) return false;
    if (id > this.earlyOwner) { this.earlyOwner = id; this.early.clear(); }
    this.early.set(ordinal, packet);
    return true;
  }

  finish(id, nextSequence, samples) {
    const state = this.active;
    if (state?.id !== id || !Number.isSafeInteger(nextSequence) ||
        !Number.isSafeInteger(samples) || samples < 1) return;
    const end = Math.ceil((samples + PRIMING) / FRAME);
    if (end < state.decodeAt || nextSequence < end) return;
    state.end = {ordinal:end, sequence:nextSequence, samples};
    this.decode(state);
    this.playReady(state);
  }

  decode(state) {
    while (state.pending.has(state.decodeAt)) {
      clearTimeout(state.timer);
      state.timer = null;
      const ordinal = state.decodeAt++;
      const packet = state.pending.get(ordinal);
      state.pending.delete(ordinal);
      state.metadata.set(ordinal, packet);
      state.decoder.decode(new EncodedAudioChunk({type:'key', timestamp:ordinal * 20000, data:packet.data}));
    }
    if ((!state.pending.size && !(state.end?.ordinal > state.decodeAt)) || state.timer !== null) return;
    state.timer = setTimeout(() => {
      if (this.active !== state) return;
      state.timer = null;
      state.reorderMs = Math.min(80, state.reorderMs + 10);
      const following = state.pending.get(Math.min(...state.pending.keys())) ?? state.end;
      while (state.decodeAt < following.ordinal && state.decodeAt < state.playAt + MAX_AHEAD) {
        const ordinal = state.decodeAt++;
        state.decoded.set(ordinal, {sequence:following.sequence - following.ordinal + ordinal, concealed:true});
      }
      this.playReady(state);
      this.decode(state);
    }, state.reorderMs);
  }

  decoded(state, audio) {
    try {
      if (this.active !== state) return;
      // Chrome can return continuous output timestamps across an input gap.
      // Each fixed-duration decode emits one frame in submission order.
      const [ordinal, packet] = state.metadata.entries().next().value ?? [];
      state.metadata.delete(ordinal);
      const stride = audio.sampleRate / OPUS.sampleRate;
      if (!packet || ![1, 2].includes(stride) || audio.numberOfFrames < (packet.skip + packet.count) * stride) {
        this.failed(state);
        return;
      }
      const samples = new Float32Array(audio.numberOfFrames);
      audio.copyTo(samples, {planeIndex:0, format:'f32-planar'});
      const pcm = new Float32Array(packet.count);
      for (let i = 0; i < pcm.length; i++) {
        const source = (packet.skip + i) * stride;
        pcm[i] = stride === 1 ? samples[source] : (samples[source] + samples[source + 1]) * .5;
      }
      state.decoded.set(ordinal, {sequence:packet.sequence, pcm});
      this.playReady(state);
    } finally {
      audio.close();
    }
  }

  playReady(state) {
    while (this.active === state && state.decoded.has(state.playAt)) {
      const ordinal = state.playAt++;
      const sample = state.decoded.get(ordinal);
      state.decoded.delete(ordinal);
      if (sample.concealed) {
        const start = Math.max(0, ordinal * FRAME - PRIMING);
        const end = Math.min(state.end?.samples ?? Infinity, (ordinal + 1) * FRAME - PRIMING);
        const length = end - start;
        sample.pcm = Float32Array.from({length}, (_, i) => state.last * Math.max(0, 1 - i / 120));
        this.loss(state.id, sample.sequence);
      }
      state.last = sample.pcm.at(-1);
      this.play(state.id, sample.sequence, sample.pcm);
    }
    if (this.active === state && state.playAt === state.end?.ordinal) this.retire(state.id);
  }

  failed(state) {
    if (this.active !== state) return;
    this.retire(state.id);
    this.fail(state.id);
  }
}
