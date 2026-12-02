import { AudioPlayout } from '../serving/hybrid/playout.js';

const RATE = 24000;
const FADE_SAMPLES = 192;

export function acceptsSpeechStart(message, captureEpoch, capturing, revision, paused = false) {
  const ownsFloor = message.continuing === true ? capturing && paused : !capturing;
  return ownsFloor && message.capture_epoch === captureEpoch &&
    (message.revision === null || message.revision === revision);
}

function scheduledSamples(segment, cut) {
  let count = 0;
  for (const { buffer, start, firstSample } of segment.nodes.values()) {
    count += Math.max(0, Math.min(buffer.length - firstSample, cut - start));
  }
  return count;
}

export class DuplexPlayout extends AudioPlayout {
  constructor(context, receipt) {
    super(context, receipt, { leadSamples: 1920, minPacketSamples: 1 });
  }

  markText(identity, sample, offset) {
    const state = this.events.get(identity);
    if (!state) return;
    const marks = state.textAlignment ??= [];
    const previous = marks.at(-1);
    if (!Number.isSafeInteger(sample) || !Number.isSafeInteger(offset) || sample <= (previous?.sample ?? 0) ||
        offset <= (previous?.offset ?? 0)) throw new Error('Invalid audio-to-text boundary');
    marks.push({sample, offset});
  }

  _schedule(state, buffer, firstSample = 0) {
    const start = super._schedule(state, buffer, firstSample);
    const segment = state.segment;
    segment.state = state;
    const [node] = [...segment.nodes].at(-1);
    const onended = node.onended;
    node.onended = () => {
      if (!segment.retired) {
        state.playedSamples = (state.playedSamples ?? 0) + buffer.length - firstSample;
      }
      onended();
    };
    return start;
  }

  _retire(segment) {
    if (segment) {
      const cut = Math.round(this.context.currentTime * RATE) + FADE_SAMPLES;
      segment.state.playedSamples =
        (segment.state.playedSamples ?? 0) + scheduledSamples(segment, cut);
    }
    super._retire(segment);
  }

  // Alignment offsets are cumulative across the whole speech event.
  interrupt(identity, alignment) {
    const state = this.events.get(identity);
    super.interrupt(identity);
    const playedSamples = state?.playedSamples ?? 0;
    return {
      identity,
      played_ms: playedSamples * 1000 / RATE,
      played_text_offset: (alignment ?? state?.textAlignment ?? []).filter(mark => mark.sample <= playedSamples).at(-1)?.offset ?? null,
      clock: 'browser-audio-context',
    };
  }
}
