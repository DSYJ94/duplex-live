// Drive the production page with synthetic PCM through Chrome's AudioWorklet.
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { startMutedChrome } from './chrome_cdp.mjs';
import { scoreMutedGate, verifyInterruptedPlayout } from './chrome_gate.mjs';
import assert from 'node:assert/strict';

const [address, planPath, resultPath, auditPath] = process.argv.slice(2);
assert(address && planPath && resultPath, 'Usage: node duplex_v2/replay_chrome.mjs URL PLAN.json RESULT.json');
const url = new URL(address);
const remote = url.protocol === 'https:';
const signedInProfile = process.env.DUPLEX_CHROME_REPLAY_PROFILE;
assert(!url.username && !url.password && (remote ? url.pathname === '/' && !url.hash && !url.search :
  url.protocol === 'http:' && url.hostname === '127.0.0.1'),
  'Use HTTPS or the permitted local loopback origin without URL credentials');
assert(remote || !signedInProfile, 'Use a signed-in replay profile only for HTTPS');
const planBytes = await readFile(planPath);
const plan = JSON.parse(planBytes);
assert(Array.isArray(plan.steps) && plan.steps.length, 'Expected nonempty steps');
if (plan.gateC) {
  assert(auditPath && /^[a-f0-9]{64}$/.test(plan.gateC.foregroundExportSha256) &&
    /^[a-f0-9]{64}$/.test(plan.gateC.roomReadinessSha256), 'Bind Gate C to the matching room and timing trace');
}
if (remote) {
  assert.equal(plan.gateC?.roomOrigin, url.origin, 'Bind the replay plan to this exact HTTPS origin');
  assert(/^[a-f0-9]{32}$/.test(plan.gateC.localRoomId) && /^[a-f0-9]{64}$/.test(plan.gateC.foregroundRestoreSha256),
    'HTTPS replay requires a restore-bound readiness plan');
}
// Execute before live.html. This supplies a synthetic MediaStream while leaving the page's
// capture, WebSocket and playback paths in control of the real browser.
function installProbe() {
  const events = [];
  let sourceContext;
  let input;
  let inputClock;
  let activePacket;
  const speechOwners = new Map();
  const scheduledSources = new WeakMap();
  const note = (kind, data = {}) => events.push({ kind, at: performance.now(), ...data });
  const received = new Set(['ready', 'heard', 'microphone_endpoint', 'recognition_empty',
    'foreground_result', 'foreground_failed', 'speech_started', 'speech_failed',
    'background_started', 'background_result', 'background_model_selected', 'background_task_retired']);
  const sent = new Set(['mic_start', 'mic_end', 'playback_underrun', 'playback_cutoff']);
  const baseSocket = window.WebSocket;
  window.WebSocket = class extends baseSocket {
    constructor(...args) {
      super(...args);
      this.addEventListener('message', ({ data }) => {
        activePacket = undefined;
        if (data instanceof ArrayBuffer) {
          const header = new DataView(data);
          activePacket = { speechId: header.getUint32(0, true), sequence: header.getUint32(4, true) };
          note('pcm', activePacket);
          return;
        }
        const event = JSON.parse(data);
        if (event.kind === 'speech_started') {
          speechOwners.set(event.id, { epoch: event.capture_epoch, continuing: Boolean(event.continuing) });
        }
        if (received.has(event.kind)) note(event.kind, { ...event, direction: 'received' });
      });
    }
    send(data) {
      if (typeof data === 'string') {
        const event = JSON.parse(data);
        if (sent.has(event.kind)) note(event.kind, { ...event, direction: 'sent' });
      } else if (data instanceof ArrayBuffer) note('mic_pcm_sent');
      return super.send(data);
    }
  };
  const start = AudioBufferSourceNode.prototype.start;
  const stop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.start = function (when, ...args) {
    if (this.context !== sourceContext && activePacket) {
      const clock = this.context.getOutputTimestamp();
      // Use the browser's output clock when it is initialized. Both clocks are software.
      const scheduledAt = clock.performanceTime > 0
        ? clock.performanceTime + (when - clock.contextTime) * 1000
        : performance.now() + (when - this.context.currentTime) * 1000;
      const durationMs = Math.max(0, this.buffer.duration - (args[0] || 0)) * 1000;
      const meta = { ...activePacket, scheduledAt, durationMs };
      scheduledSources.set(this, { ...activePacket, scheduledAt, startContextTime: when });
      const owner = speechOwners.get(activePacket.speechId);
      note('playout_scheduled', {
        ...meta, capture_epoch: owner?.epoch, continuing: owner?.continuing ?? false,
      });
      this.addEventListener?.('ended', () => {
        note('playout_ended', { ...meta, endedAt: performance.now() });
      }, { once: true });
    }
    return start.call(this, when, ...args);
  };
  AudioBufferSourceNode.prototype.stop = function (when = 0) {
    const result = stop.call(this, when);
    const source = scheduledSources.get(this);
    if (source) {
      const stopAt = source.scheduledAt + (Math.max(when, this.context.currentTime) - source.startContextTime) * 1000;
      note('playout_stopped', { speechId: source.speechId, sequence: source.sequence, stopAt });
    }
    return result;
  };
  navigator.mediaDevices.getUserMedia = async () => {
    sourceContext ??= new AudioContext({ sampleRate: 24000 });
    await sourceContext.resume();
    const baseTime = sourceContext.currentTime;
    const deadline = performance.now() + 4_000;
    while (sourceContext.currentTime <= baseTime + 0.02) {
      if (performance.now() > deadline) throw new Error('Synthetic AudioContext clock did not start');
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    input = sourceContext.createMediaStreamDestination();
    // Keep an otherwise silent synthetic track producing fixed-rate frames during ICE setup.
    inputClock?.stop();
    inputClock = sourceContext.createConstantSource();
    inputClock.offset.value = 0.00001;
    inputClock.connect(input);
    inputClock.start();
    note('mic_opened');
    return input.stream;
  };
  window.addEventListener('error', () => note('page_error'));
  window.addEventListener('unhandledrejection', () => note('page_error'));
  window.addEventListener('duplex-rtc-route', event => note('rtc_route', event.detail));
  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (label, options) {
    const channel = createDataChannel.call(this, label, options);
    if (label === 'duplex-opus-replies') {
      channel.addEventListener('message', ({data}) => {
        if (!(data instanceof ArrayBuffer) || data.byteLength <= 16) return;
        const header = new DataView(data);
        note('opus_wire', {speechId:header.getUint32(0, true), sequence:header.getUint32(8, true)});
      });
    }
    return channel;
  };
  window.addEventListener('duplex-opus-playout', event => {
    activePacket = event.detail;
    note('opus', activePacket);
    queueMicrotask(() => { activePacket = undefined; });
  });
  window.addEventListener('duplex-opus-loss', event => note('opus_loss', event.detail));
  window.duplexReplay = {
    events,
    async play(encoded, speechEndMs, pause) {
      if (!input?.stream.getAudioTracks().some(track => track.readyState === 'live')) {
        throw new Error('Synthetic microphone is off');
      }
      const bytes = Uint8Array.from(atob(encoded), letter => letter.charCodeAt(0));
      const buffer = await sourceContext.decodeAudioData(bytes.buffer);
      if (!(speechEndMs > 0 && speechEndMs <= buffer.duration * 1000 + 1)) {
        throw new Error('Speech end must be inside the input file');
      }
      const signal = buffer.getChannelData(0);
      const width = Math.round(buffer.sampleRate / 100);
      const energies = [];
      for (let first = 0; first + width <= signal.length; first += width) {
        let squared = 0;
        for (let j = first; j < first + width; j++) squared += signal[j] ** 2;
        energies.push(squared / width);
      }
      const firstVoiced = energies.findIndex((energy, index) =>
        energy >= .018 ** 2 && energies[index + 1] >= .018 ** 2);
      if (pause) {
        const [left, right] = pause;
        const quiet = energies.slice(Math.ceil(left / 10), Math.floor(right / 10));
        if (!(0 < left && left < right && right < speechEndMs && quiet.length &&
          quiet.every(energy => energy < .008 ** 2) &&
          energies.slice(0, Math.floor(left / 10)).some(energy => energy >= .018 ** 2) &&
          energies.slice(Math.ceil(right / 10), Math.ceil(speechEndMs / 10)).some(energy => energy >= .018 ** 2))) {
          throw new Error('Expected a verified quiet interval between voiced parts of the fixture');
        }
      }
      const node = sourceContext.createBufferSource();
      node.buffer = buffer;
      node.connect(input);
      node.onended = () => node.disconnect();
      const when = sourceContext.currentTime + .15;
      const startAt = performance.now() + (when - sourceContext.currentTime) * 1000;
      node.start(when);
      return { startAt, endAt: startAt + speechEndMs, voicedAt: firstVoiced < 0 ? null : startAt + firstVoiced * 10 };
    },
  };
}

let report = { url: url.origin, clock: 'Chrome Web Audio software schedule', audioMuted: true, steps: [], passed: false };
let browser;
try {
  browser = await startMutedChrome({ signedInProfile });
  const { call, page } = browser;
  report.chrome = browser.version;
  let cursor = 0;
  async function findEvent(fields, since, timeoutMs = 30_000) {
    assert(timeoutMs > 0 && timeoutMs <= 30_000, 'Expected a bounded event wait');
    return page(async (fields, since, timeoutMs) => {
      const deadline = performance.now() + timeoutMs;
      do {
        const events = window.duplexReplay?.events ?? [];
        const { textRegex, ...rest } = fields;
        const pattern = textRegex ? new RegExp(textRegex, 'i') : null;
        const index = events.findIndex((event, i) => i >= since && (!pattern || pattern.test(event.text ?? '')) &&
          Object.entries(rest).every(([key, value]) => key === 'textIncludes'
            ? event.text?.toLowerCase().includes(value.toLowerCase())
            : event[key] === value));
        if (index >= 0) return { index, event: events[index] };
        await new Promise(resolve => setTimeout(resolve, 20));
      } while (performance.now() < deadline);
      return null;
    }, fields, since, timeoutMs);
  }
  async function waitFor(fields, since, timeoutMs) {
    const result = await findEvent(fields, since, timeoutMs);
    assert(result, 'Timed out waiting for ' + JSON.stringify(fields));
    return result;
  }
  await call('Page.enable');
  await call('Page.addScriptToEvaluateOnNewDocument', { source: '(' + installProbe + ')()' });
  const navigation = await call('Page.navigate', { url: url.href });
  assert(!navigation.errorText, 'Chrome could not load the room over the requested transport');
  if (remote) {
    let roomLoaded = false;
    for (let attempt = 0; attempt < 100; attempt++) {
      try {
        const location = await page(() => ({ origin: window.location.origin, mic: Boolean(document.querySelector('#mic')) }));
        if (location.origin === url.origin && location.mic) { roomLoaded = true; break; }
        if (location.origin !== 'null' && location.origin !== url.origin) break;
      } catch (error) {
        if (!/context|navigation/i.test(error.message)) throw error;
      }
      await delay(100);
    }
    assert(roomLoaded, 'The authenticated HTTPS replay did not reach the Duplex room');
  }
  const ready = await waitFor({ kind: 'ready', microphone: true, speaker: true }, 0);
  report.providers = ready.event.providers;
  report.webrtcMicrophone = ready.event.webrtc_microphone === true;
  report.webrtcReplies = ready.event.webrtc_replies === true;
  if (plan.requireLateInterruptedOpus) assert(report.webrtcReplies, 'Expected a WebRTC reply room');
  report.partialEndpoint = ready.event.partial_endpoint === true;
  if (plan.gateC) assert.equal(ready.event.model_turns, true, 'The room must run streamed S1 turns');
  report.candidateIdentity = ready.event.candidate_identity ?? null;
  if (plan.gateC) assert(report.candidateIdentity?.foreground_export_sha256 === plan.gateC.foregroundExportSha256 &&
    report.candidateIdentity.room_readiness_sha256 === plan.gateC.roomReadinessSha256,
    'The browser reached a different room or foreground export');
  if (remote) assert(report.candidateIdentity.local_room_id === plan.gateC.localRoomId &&
    report.candidateIdentity.foreground_restore_sha256 === plan.gateC.foregroundRestoreSha256,
    'HTTPS replay requires the restore-bound room named in the plan');
  if (plan.requirePartialEndpoint) assert(report.partialEndpoint, 'Partial endpoint is disabled');
  cursor = ready.index + 1;
  const visits = new Set();
  const starts = new Map();
  const failures = [];
  let lastSpeech;
  let lastCapture;
  for (const step of plan.steps) {
    assert(step.label && !starts.has(step.label), 'Expected a unique step label');
    starts.set(step.label, cursor);
    const result = { label: step.label, action: step.action };
    report.steps.push(result);
    if (step.action === 'mic') {
      const before = await page(() => document.querySelector('#mic').textContent);
      assert.equal(before, step.enabled ? 'Start microphone' : 'Stop microphone');
      await page(() => document.querySelector('#mic').click());
      if (step.enabled) {
        const opened = await waitFor({ kind: 'mic_opened' }, cursor);
        cursor = opened.index + 1;
      }
      await page(async (enabled, webrtc) => {
        const expected = enabled ? 'Stop microphone' : 'Start microphone';
        const deadline = performance.now() + (enabled && webrtc ? 13_000 : 4_000);
        while (document.querySelector('#mic').textContent !== expected ||
          (enabled && document.querySelector('#mic-status').textContent !== 'Microphone receiving audio')) {
          if (performance.now() > deadline) {
            throw new Error('Microphone control did not settle: ' + document.querySelector('#status').textContent);
          }
          await new Promise(resolve => setTimeout(resolve, 20));
        }
      }, step.enabled, report.webrtcMicrophone);
    } else if (step.action === 'select') {
      await page(provider => {
        const select = document.querySelector('#provider');
        select.value = provider;
        select.dispatchEvent(new Event('change'));
      }, step.provider);
      const selected = await waitFor({ kind: 'background_model_selected', provider: step.provider }, cursor);
      cursor = selected.index + 1;
      visits.add(step.provider);
      result.observation = { kind: selected.event.kind, at: selected.event.at, provider: selected.event.provider };
    } else if (step.action === 'delegate') {
      await page(question => {
        document.querySelector('#question').value = question;
        document.querySelector('#task').requestSubmit();
      }, step.question);
    } else if (step.action === 'speak') {
      const source = resolve(dirname(planPath), step.wav);
      const bytes = await readFile(source);
      assert(bytes.length < 2_000_000, 'Use a bounded synthetic WAV');
      if (step.expectCutoff) {
        await page(async () => {
          const scheduled = (window.duplexReplay?.events ?? [])
            .filter(event => event.kind === 'playout_scheduled' && event.continuing !== true);
          const latest = scheduled.at(-1);
          if (!latest) return;
          const deadline = Math.min(latest.scheduledAt + 20, performance.now() + 600);
          while (performance.now() < deadline) {
            await new Promise(resolve => setTimeout(resolve, 10));
          }
        });
      }
      lastSpeech = await page((wave, end, pause) => window.duplexReplay.play(wave, end, pause),
        bytes.toString('base64'), step.speechEndMs, step.pause ?? null);
      result.inputSha256 = createHash('sha256').update(bytes).digest('hex');
      if (step.wavSha256) assert.equal(result.inputSha256, step.wavSha256, 'Synthetic audio changed after sealing');
      if (plan.gateC) assert(step.wavSha256, 'Gate C requires sealed audio for each spoken input');
      result.inputEndAt = lastSpeech.endAt;
      if (step.pause) result.pauseMs = step.pause[1] - step.pause[0];
      const capture = await waitFor({ kind: 'mic_start' }, cursor);
      if (step.expectCutoff) {
        const cutoff = await page((startAt, from) => {
          const events = window.duplexReplay.events;
          return events.slice(from).find(event =>
            event.kind === 'playback_cutoff' && event.at >= startAt && event.played_ms > 0 &&
            events.some(packet => packet.kind === 'playout_scheduled' && packet.speechId === event.speech_id &&
              packet.scheduledAt <= event.at && packet.scheduledAt + packet.durationMs > event.at));
        }, lastSpeech.startAt, cursor);
        if (cutoff) {
          result.cutoffBeforeMicStartMs = Math.round(capture.event.at - cutoff.at);
          result.committedCutoffAfterMicStartMs = Math.round(cutoff.at - capture.event.at);
          if (lastSpeech.voicedAt !== null) result.cutoffAfterFixtureOnsetMs = cutoff.at - lastSpeech.voicedAt;
          result.interruptedSpeechId = cutoff.speech_id;
          result.interruptReceiptAt = cutoff.at;
          result.interruptFixtureOnsetAt = lastSpeech.voicedAt;
        }
        else failures.push(step.label + ' did not interrupt scheduled speech');
      }
      cursor = capture.index + 1;
      result.captureEpoch = capture.event.capture_epoch;
      lastCapture = result.captureEpoch;
      result.onsetLagMs = Math.round(capture.event.at - lastSpeech.startAt);
    } else if (step.action === 'expect') {
      const since = step.fromLabel ? starts.get(step.fromLabel) : cursor;
      assert(since !== undefined, 'Expected a preceding label for the event search');
      const fields = step.sameCapture ? { ...step.match, capture_epoch: lastCapture } : step.match;
      const observed = await waitFor(fields, since, step.timeoutMs);
      cursor = Math.max(cursor, observed.index + 1);
      const event = observed.event;
      result.observation = { kind: event.kind, at: event.at, captureEpoch: event.capture_epoch ?? null,
        revision: event.revision ?? null, provider: event.provider ?? null, error: Boolean(event.error),
        checkedText: Boolean(step.match.text || step.match.textIncludes || step.match.textRegex) };
      if (step.sameCapture || (plan.requireTurnReceipts && step.maxLatencyMs !== undefined)) {
        assert(Number.isInteger(lastCapture), 'No capture precedes a same-turn check');
        if (observed.event.capture_epoch !== lastCapture) {
          failures.push(step.label + ' belongs to a different capture');
        }
      }
      if (step.afterSpeechEnd && lastSpeech) {
        result.afterSpeechEndMs = Math.round(observed.event.at - lastSpeech.endAt);
        if (result.afterSpeechEndMs < 0) failures.push(step.label + ' occurred during fixture speech');
      }
      if (step.maxLatencyMs !== undefined) {
        assert(lastSpeech && observed.event.kind === 'playout_scheduled', 'Latency requires a playout event');
        result.latencyMs = observed.event.scheduledAt - lastSpeech.endAt;
        if (result.latencyMs < 0 || result.latencyMs > step.maxLatencyMs) {
          failures.push(step.label + ' exceeded the speech-end budget');
        }
      }
    } else if (step.action === 'forbid') {
      const since = starts.get(step.since);
      assert(since !== undefined, 'Expected a previous step label for forbidden events');
      if (await findEvent(step.match, since, step.timeoutMs)) failures.push(step.label + ' observed a forbidden event');
    } else {
      throw new Error('Unknown replay action: ' + step.action);
    }
    result.passed = !failures.some(failure => failure.startsWith(step.label + ' '));
  }
  const events = await page(() => window.duplexReplay.events);
  if (report.webrtcMicrophone) {
    report.microphoneIceCandidates = events.filter(row => row.kind === 'rtc_route').map(row => row.candidateType);
    report.microphoneRelayOnly = events.filter(row => row.kind === 'rtc_route').map(row => row.relayOnly);
    report.microphoneWebSocketPcmPackets = events.filter(row => row.kind === 'mic_pcm_sent').length;
    assert.equal(report.microphoneWebSocketPcmPackets, 0, 'WebRTC microphone sent PCM on the control WebSocket');
  }
  if (report.webrtcReplies) {
    report.replyOpusWirePackets = events.filter(row => row.kind === 'opus_wire').length;
    report.replyOpusPackets = events.filter(row => row.kind === 'opus').length;
    report.replyOpusConcealments = events.filter(row => row.kind === 'opus_loss').length;
    report.replyWebSocketPcmPackets = events.filter(row => row.kind === 'pcm').length;
    report.lateInterruptedOpusPackets = report.steps.flatMap(step => events.filter(row =>
      row.kind === 'opus_wire' && row.speechId === step.interruptedSpeechId && row.at > step.interruptReceiptAt)).length;
    assert.equal(report.replyWebSocketPcmPackets, 0, 'WebRTC replies sent PCM on the control WebSocket');
    assert(!events.some(row => row.kind === 'playout_scheduled') || report.replyOpusPackets > 0);
    if (plan.requireLateInterruptedOpus) {
      assert(report.lateInterruptedOpusPackets > 0, 'Expected a late Opus packet from the interrupted reply');
    }
  }
  for (const [index, step] of plan.steps.entries()) {
    if (step.expectCutoff && report.steps[index].interruptedSpeechId !== undefined) {
      report.steps[index].softwareCutoffMs = verifyInterruptedPlayout(report.steps[index], events);
    }
  }
  report.captures = events.filter(event => event.kind === 'mic_start').length;
  report.turnReceipts = report.steps.filter(step => step.action === 'speak').map(step => {
    const turn = events.filter(event => event.capture_epoch === step.captureEpoch);
    return {
      label: step.label, captureEpoch: step.captureEpoch,
      recognized: turn.filter(event => event.kind === 'heard').length,
      speechStarted: turn.filter(event => event.kind === 'speech_started').length,
      scheduledPackets: turn.filter(event => event.kind === 'playout_scheduled').length,
    };
  });
  report.backgroundResponses = events.filter(event => event.kind === 'background_result')
    .map(({ provider, revision, error, receipt }) => ({
      provider, revision, failed: Boolean(error), verifiedRegisterReceipt: Boolean(receipt),
    }));
  report.underruns = events.filter(event => event.kind === 'playback_underrun').length;
  report.errors = events.filter(event => ['page_error', 'foreground_failed', 'recognition_empty', 'speech_failed']
    .includes(event.kind) || (event.kind === 'background_result' && event.error)).map(event => event.kind);
  report.selectedProviders = [...visits];
  report.failedChecks = failures;
  assert.equal(report.captures, plan.steps.filter(step => step.action === 'speak').length);
  if (plan.requireTurnReceipts) {
    const epochs = report.turnReceipts.map(turn => turn.captureEpoch);
    assert(epochs.every(Number.isInteger) && new Set(epochs).size === epochs.length, 'Expected distinct capture epochs');
    assert(report.turnReceipts.every(turn => turn.recognized === 1), 'A capture did not return exactly one transcript');
  }
  assert.equal(report.underruns, 0);
  assert.deepEqual(report.errors, []);
  assert.deepEqual(failures, []);
  if (plan.gateC) {
    const traceBytes = await readFile(auditPath);
    const audit = traceBytes.toString('utf8').trim().split('\n').map(line => JSON.parse(line));
    report.gateC = scoreMutedGate(plan.gateC, report.steps, events, audit, report.candidateIdentity);
    report.planSha256 = createHash('sha256').update(planBytes).digest('hex');
    report.auditSha256 = createHash('sha256').update(traceBytes).digest('hex');
    await writeFile(resultPath + '.server-trace.jsonl', traceBytes, { flag: 'wx', mode: 0o600 });
  }
  report.passed = true;
} catch (error) {
  report.error = error.message;
  process.exitCode = 1;
} finally {
  await browser?.close();
  await writeFile(resultPath, JSON.stringify(report, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
}
