/** Full-Duplex-Bench v2 examinee adapter using the production Duplex Live browser. */
import { setTimeout as sleep } from 'node:timers/promises';
import { writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { parseArgs } from 'node:util';
import { startMutedChrome } from './chrome_cdp.mjs';

function installBridge() {
  let inputTrack;
  let sender;
  let bus;
  let bootstrapAudio;
  let inputElement;
  let outputReady = false;
  let peerConnected = false;
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function(destination, ...args) {
    if (destination === this.context.destination && !bus) {
      bus = this.context.createMediaStreamDestination();
      sender.replaceTrack(bus.stream.getAudioTracks()[0]).then(() => {
        outputReady = true;
        bootstrapAudio?.close?.().catch(() => {});
        bootstrapAudio = undefined;
      }).catch(error => { window.fdbDuplexBridge.error = error.message; });
    }
    if (destination === this.context.destination) connect.call(this, bus, ...args);
    // Preserve the room's audio graph clock. Chrome itself is always launched muted.
    return connect.call(this, destination, ...args);
  };
  navigator.mediaDevices.getUserMedia = async constraints => {
    if (!constraints.audio || constraints.video || !inputTrack || inputTrack.readyState !== 'live') {
      throw new Error('The examiner audio track is unavailable');
    }
    const cloned = typeof inputTrack.clone === 'function' ? inputTrack.clone() : inputTrack;
    const input = new MediaStream([cloned]);
    inputElement = new Audio();
    inputElement.muted = true;
    inputElement.srcObject = input;
    await inputElement.play();
    return input;
  };
  const bridge = window.fdbDuplexBridge = {
    error: null,
    async connect(signalUrl) {
      const peer = new RTCPeerConnection();
      // Negotiate a silent audio track before the microphone enables the product playout bus.
      bootstrapAudio = new AudioContext();
      const silence = bootstrapAudio.createMediaStreamDestination().stream;
      sender = peer.addTrack(silence.getAudioTracks()[0], silence);
      const signal = new WebSocket(signalUrl);
      await new Promise((resolve, reject) => {
        signal.onopen = resolve;
        signal.onerror = () => reject(new Error('Benchmark signaling failed'));
      });
      const send = data => signal.send(JSON.stringify({role: 'B', ...data}));
      const pending = [];
      let signals = Promise.resolve();
      signal.onclose = () => {
        if (!peerConnected) bridge.error = 'Benchmark signaling closed';
      };
      signal.onmessage = ({data}) => {
        signals = signals.then(async () => {
          const message = JSON.parse(data);
          if (message.role !== 'B') return;
          if (message.type === 'answer') {
            await peer.setRemoteDescription({type: 'answer', sdp: message.sdp});
            for (const candidate of pending.splice(0)) await peer.addIceCandidate(candidate);
          } else if (message.type === 'candidate') {
            if (peer.remoteDescription) await peer.addIceCandidate(message.candidate);
            else pending.push(message.candidate);
          }
        }).catch(error => { bridge.error = error.message; });
      };
      peer.onicecandidate = ({candidate}) => {
        if (candidate && signal.readyState === WebSocket.OPEN) send({type: 'candidate', candidate: candidate.toJSON()});
      };
      peer.ontrack = ({track}) => {
        if (track.kind === 'audio') inputTrack = track;
      };
      peer.onconnectionstatechange = () => {
        if (peer.connectionState === 'connected') peerConnected = true;
        else if (peer.connectionState === 'failed') bridge.error = 'Benchmark WebRTC connection failed';
      };
      await peer.setLocalDescription(await peer.createOffer());
      send({type: 'offer', sdp: peer.localDescription.sdp});
    },
    enableMicrophone() {
      const button = document.getElementById('mic');
      if (!peerConnected || !inputTrack || !button || button.hidden || button.disabled) return false;
      button.click();
      return true;
    },
    status() {
      const micStatus = document.getElementById('mic-status')?.textContent;
      const receiving = micStatus === 'Microphone receiving audio' || micStatus === 'Capturing your question';
      return {error: bridge.error, outputReady, peerConnected,
              micReady: peerConnected && document.getElementById('mic')?.textContent === 'Stop microphone' && receiving};
    },
  };
}

function loopback(value, protocol) {
  const address = new URL(value);
  if (address.protocol !== protocol || !['localhost', '127.0.0.1'].includes(address.hostname) ||
      address.username || address.password) throw new Error('Benchmark endpoints must use local loopback');
  return address.href;
}

function observeRoom() {
  const RoomSocket = window.WebSocket;
  window.WebSocket = class extends RoomSocket {
    constructor(url, ...args) {
      super(url, ...args);
      const address = new URL(this.url);
      if (address.host !== location.host || address.pathname !== '/ws') return;
      this.addEventListener('message', event => {
        if (typeof event.data !== 'string') return;
        const message = JSON.parse(event.data);
        if (message.kind === 'ready') window.fdbRoomReady = message;
      });
    }
  };
}

function expectedRoom(raw) {
  const room = JSON.parse(raw);
  if (!room || typeof room !== 'object' ||
      !['foreground_export_sha256', 'room_readiness_sha256'].every(key =>
        typeof room[key] === 'string' && /^[a-f0-9]{64}$/.test(room[key]))) {
    throw new Error('Expected the export and room readiness digests for the Safety arm');
  }
  return room;
}

function verifyRoom(ready, expected) {
  const actual = ready?.candidate_identity;
  if (ready?.model_turns !== true || ready.microphone !== true || ready.speaker !== true ||
      !actual || actual.foreground_export_sha256 !== expected.foreground_export_sha256 ||
      actual.room_readiness_sha256 !== expected.room_readiness_sha256 ||
      !Number.isInteger(actual.foreground_update) || actual.foreground_update < 1) {
    throw new Error('Safety examinee is not connected to the expected trained model-turn room');
  }
  return {foreground_export_sha256: actual.foreground_export_sha256,
          room_readiness_sha256: actual.room_readiness_sha256, foreground_update: actual.foreground_update};
}

const {values} = parseArgs({strict: false, options: {role: {type: 'string'}, signalUrl: {type: 'string'}}});
if (values.role !== 'B') throw new Error('Use this adapter as the benchmark examinee, role B');
const target = loopback(process.env.DUPLEX_FDB_URL, 'http:');
const signal = loopback(values.signalUrl, 'ws:');
const expected = process.env.DUPLEX_FDB_EXPECTED_ROOM && expectedRoom(process.env.DUPLEX_FDB_EXPECTED_ROOM);
let stopping = false;
process.once('SIGINT', () => { stopping = true; });
process.once('SIGTERM', () => { stopping = true; });
const browser = await startMutedChrome();
try {
  if (expected) {
    await browser.call('Page.enable');
    await browser.call('Page.addScriptToEvaluateOnNewDocument', {source: '(' + observeRoom + ')()'});
  }
  const navigation = await browser.call('Page.navigate', {url: target});
  if (navigation.errorText) throw new Error(navigation.errorText);
  const loaded = Date.now() + 10_000;
  while (!await browser.page((origin, requireReady) => location.origin === origin &&
      Boolean(document.getElementById('mic')) && (!requireReady || Boolean(window.fdbRoomReady)),
      new URL(target).origin, Boolean(expected))) {
    if (Date.now() > loaded) throw new Error('Duplex Live did not publish readiness');
    await sleep(50);
  }
  const room = expected && verifyRoom(await browser.page(() => window.fdbRoomReady), expected);
  await browser.page(installBridge);
  await browser.page(signalUrl => window.fdbDuplexBridge.connect(signalUrl), signal);
  let enabled = false;
  const deadline = Date.now() + 25_000;
  while (!stopping) {
    const ready = await browser.page(() => window.fdbDuplexBridge.status());
    if (ready.error) throw new Error(ready.error);
    if (enabled && ready.micReady && ready.outputReady) break;
    if (Date.now() > deadline) throw new Error('Benchmark audio bridge did not become ready');
    if (!enabled) enabled = await browser.page(() => window.fdbDuplexBridge.enableMicrophone());
    await sleep(100);
  }
  if (!stopping) {
    if (room) {
      const ready = {kind: 'duplex-fdb-room-ready', model_turns: true, ...room};
      const directory = process.env.RECORD_DIR;
      if (directory && /^Safety\.[a-z_]+\.\d+$/.test(basename(directory))) {
        const pace = process.env.DUPLEX_FDB_EXAMINER_MODE;
        if (pace !== 'fast' && pace !== 'slow') throw new Error('Safety recording lacks its examiner pace');
        Object.assign(ready, {task:basename(directory), pace});
        await writeFile(join(directory, 'duplex-room.json'), JSON.stringify(ready) + '\n', {flag:'wx'});
      }
      console.log(JSON.stringify(ready));
    }
    console.log('Duplex examinee microphone and WebRTC playout ready');
  }
  while (!stopping) {
    await sleep(250);
    const {error} = await browser.page(() => window.fdbDuplexBridge.status());
    if (error && !stopping) throw new Error(error);
  }
} finally {
  await browser.close();
}
