// Drive the production page with synthetic PCM through Chrome's AudioWorklet.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import assert from 'node:assert/strict';

const [address, planPath, resultPath] = process.argv.slice(2);
assert(address && planPath && resultPath, 'Usage: node duplex_v2/replay_chrome.mjs URL PLAN.json RESULT.json');
const url = new URL(address);
assert(url.protocol === 'http:' && url.hostname === '127.0.0.1', 'Use the local Mac-switch origin');
const plan = JSON.parse(await readFile(planPath, 'utf8'));
assert(Array.isArray(plan.steps) && plan.steps.length, 'Expected nonempty steps');
const profile = await mkdtemp(join(tmpdir(), 'duplex-chrome-'));
const executable = process.env.DUPLEX_CHROME ||
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const chrome = spawn(executable, ['--headless', '--mute-audio', '--no-first-run', '--disable-background-networking',
  '--remote-debugging-pipe', '--user-data-dir=' + profile, 'about:blank'],
{ stdio: ['ignore', 'ignore', 'inherit', 'pipe', 'pipe'] });

const pending = new Map();
let requestId = 0;
let receiveBuffer = '';
let chromeError;
function disconnected(error) {
  chromeError = error;
  for (const { reject } of pending.values()) reject(error);
}
chrome.once('error', disconnected);
chrome.once('exit', (code, signal) => disconnected(new Error('Chrome exited: ' + (signal || code))));
chrome.stdio[3].on('error', disconnected);
chrome.stdio[4].setEncoding('utf8').on('data', data => {
  receiveBuffer += data;
  let end;
  while ((end = receiveBuffer.indexOf('\0')) >= 0) {
    const message = JSON.parse(receiveBuffer.slice(0, end));
    receiveBuffer = receiveBuffer.slice(end + 1);
    const item = pending.get(message.id);
    if (item) {
      if (message.error) item.reject(new Error(message.error.message));
      else item.resolve(message.result);
    }
  }
});

async function cdp(method, params = {}, sessionId) {
  if (chromeError) throw chromeError;
  const id = ++requestId;
  let timer;
  try {
    return await new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      timer = setTimeout(() => reject(new Error('Chrome command timed out: ' + method)), 35_000);
      chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0');
    });
  } finally {
    clearTimeout(timer);
    pending.delete(id);
  }
}

// Execute before live.html. This supplies a synthetic MediaStream while leaving the page's
// capture, WebSocket and playback paths in control of the real browser.
function installProbe() {
  const events = [];
  let sourceContext;
  let input;
  let activePacket;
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
        if (received.has(event.kind)) note(event.kind, { ...event, direction: 'received' });
      });
    }
    send(data) {
      if (typeof data === 'string') {
        const event = JSON.parse(data);
        if (sent.has(event.kind)) note(event.kind, { ...event, direction: 'sent' });
      }
      return super.send(data);
    }
  };
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (when, ...args) {
    if (this.context !== sourceContext && activePacket) {
      const clock = this.context.getOutputTimestamp();
      // Use the browser's output clock when it is initialized. Both clocks are software.
      const scheduledAt = clock.performanceTime > 0
        ? clock.performanceTime + (when - clock.contextTime) * 1000
        : performance.now() + (when - this.context.currentTime) * 1000;
      const durationMs = Math.max(0, this.buffer.duration - (args[0] || 0)) * 1000;
      note('playout_scheduled', { ...activePacket, scheduledAt, durationMs });
    }
    return start.call(this, when, ...args);
  };
  navigator.mediaDevices.getUserMedia = async () => {
    sourceContext ??= new AudioContext({ sampleRate: 24000 });
    await sourceContext.resume();
    input = sourceContext.createMediaStreamDestination();
    note('mic_opened');
    return input.stream;
  };
  window.addEventListener('error', () => note('page_error'));
  window.addEventListener('unhandledrejection', () => note('page_error'));
  window.duplexReplay = {
    events,
    async play(encoded, speechEndMs) {
      if (!input?.stream.getAudioTracks().some(track => track.readyState === 'live')) {
        throw new Error('Synthetic microphone is off');
      }
      const bytes = Uint8Array.from(atob(encoded), letter => letter.charCodeAt(0));
      const buffer = await sourceContext.decodeAudioData(bytes.buffer);
      if (!(speechEndMs > 0 && speechEndMs <= buffer.duration * 1000 + 1)) {
        throw new Error('Speech end must be inside the input file');
      }
      const node = sourceContext.createBufferSource();
      node.buffer = buffer;
      node.connect(input);
      node.onended = () => node.disconnect();
      const when = sourceContext.currentTime + .15;
      const startAt = performance.now() + (when - sourceContext.currentTime) * 1000;
      node.start(when);
      return { startAt, endAt: startAt + speechEndMs };
    },
  };
}

let report = { url: url.origin, clock: 'Chrome Web Audio software schedule', audioMuted: true, steps: [], passed: false };
try {
  const version = await cdp('Browser.getVersion');
  report.chrome = version.product;
  const { targetId } = await cdp('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await cdp('Target.attachToTarget', { targetId, flatten: true });
  const call = (method, params) => cdp(method, params, sessionId);
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await call('Runtime.evaluate', {
      expression, awaitPromise: true, returnByValue: true, userGesture: true,
    });
    if (exceptionDetails) throw new Error(result.description || exceptionDetails.text);
    return result.value;
  };
  const page = (fn, ...args) => evaluate('(' + fn + ')(...'+ JSON.stringify(args) + ')');
  let cursor = 0;
  async function findEvent(fields, since, timeoutMs = 30_000) {
    assert(timeoutMs > 0 && timeoutMs <= 30_000, 'Expected a bounded event wait');
    return page(async (fields, since, timeoutMs) => {
      const deadline = performance.now() + timeoutMs;
      do {
        const events = window.duplexReplay?.events ?? [];
        const index = events.findIndex((event, i) => i >= since && Object.entries(fields).every(([key, value]) =>
          key === 'textIncludes'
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
  await call('Page.navigate', { url: url.href });
  const ready = await waitFor({ kind: 'ready', microphone: true, speaker: true }, 0);
  report.providers = ready.event.providers;
  report.partialEndpoint = ready.event.partial_endpoint === true;
  if (plan.requirePartialEndpoint) assert(report.partialEndpoint, 'Partial endpoint is disabled');
  cursor = ready.index + 1;
  const visits = new Set();
  const starts = new Map();
  const failures = [];
  let lastSpeech;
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
      await page(async enabled => {
        const expected = enabled ? 'Stop microphone' : 'Start microphone';
        const deadline = performance.now() + 4_000;
        while (document.querySelector('#mic').textContent !== expected) {
          if (performance.now() > deadline) throw new Error('Microphone control did not settle');
          await new Promise(resolve => setTimeout(resolve, 20));
        }
      }, step.enabled);
    } else if (step.action === 'select') {
      await page(provider => {
        const select = document.querySelector('#provider');
        select.value = provider;
        select.dispatchEvent(new Event('change'));
      }, step.provider);
      const selected = await waitFor({ kind: 'background_model_selected', provider: step.provider }, cursor);
      cursor = selected.index + 1;
      visits.add(step.provider);
    } else if (step.action === 'delegate') {
      await page(question => {
        document.querySelector('#question').value = question;
        document.querySelector('#task').requestSubmit();
      }, step.question);
    } else if (step.action === 'speak') {
      const source = resolve(dirname(planPath), step.wav);
      const bytes = await readFile(source);
      assert(bytes.length < 2_000_000, 'Use a bounded synthetic WAV');
      lastSpeech = await page((wave, end) => window.duplexReplay.play(wave, end),
        bytes.toString('base64'), step.speechEndMs);
      const capture = await waitFor({ kind: 'mic_start' }, cursor);
      if (step.expectCutoff) {
        const cutoff = await page((startAt, from, to) => {
          const events = window.duplexReplay.events.slice(0, to);
          return events.slice(from).find(event =>
            event.kind === 'playback_cutoff' && event.at >= startAt && event.played_ms > 0 &&
            events.some(packet => packet.kind === 'playout_scheduled' && packet.speechId === event.speech_id &&
              packet.scheduledAt <= event.at && packet.scheduledAt + packet.durationMs > event.at));
        }, lastSpeech.startAt, cursor, capture.index);
        if (cutoff) result.cutoffBeforeMicStartMs = Math.round(capture.event.at - cutoff.at);
        else failures.push(step.label + ' did not interrupt scheduled speech');
      }
      cursor = capture.index + 1;
      result.captureEpoch = capture.event.capture_epoch;
      result.onsetLagMs = Math.round(capture.event.at - lastSpeech.startAt);
    } else if (step.action === 'expect') {
      const observed = await waitFor(step.match, cursor, step.timeoutMs);
      cursor = observed.index + 1;
      if (step.afterSpeechEnd && lastSpeech) {
        result.afterSpeechEndMs = Math.round(observed.event.at - lastSpeech.endAt);
        if (result.afterSpeechEndMs < 0) failures.push(step.label + ' occurred during fixture speech');
      }
      if (step.maxLatencyMs !== undefined) {
        assert(lastSpeech && observed.event.kind === 'playout_scheduled', 'Latency requires a playout event');
        result.latencyMs = Math.round(observed.event.scheduledAt - lastSpeech.endAt);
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
  report.captures = events.filter(event => event.kind === 'mic_start').length;
  report.underruns = events.filter(event => event.kind === 'playback_underrun').length;
  report.errors = events.filter(event => ['page_error', 'foreground_failed', 'recognition_empty', 'speech_failed']
    .includes(event.kind) || (event.kind === 'background_result' && event.error)).map(event => event.kind);
  report.selectedProviders = [...visits];
  report.failedChecks = failures;
  assert.equal(report.captures, plan.steps.filter(step => step.action === 'speak').length);
  assert.equal(report.underruns, 0);
  assert.deepEqual(report.errors, []);
  assert.deepEqual(failures, []);
  report.passed = true;
} catch (error) {
  report.error = error.message;
  process.exitCode = 1;
} finally {
  try {
    await cdp('Browser.close');
  } catch {
    chrome.kill();
  }
  if (chrome.exitCode === null && chrome.signalCode === null) await once(chrome, 'exit').catch(() => {});
  await rm(profile, { recursive: true, force: true });
  await writeFile(resultPath, JSON.stringify(report, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
}
