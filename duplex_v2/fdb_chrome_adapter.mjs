/** Full-Duplex-Bench v2 examinee adapter using the production Duplex Live browser. */
import { setTimeout as sleep } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { startMutedChrome } from './chrome_cdp.mjs';

function installBridge() {
  let inputTrack;
  let sender;
  let bus;
  let bootstrapAudio;
  let inputElement;
  let outputReady = false;
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function(destination, ...args) {
    if (destination === this.context.destination && !bus) {
      bus = this.context.createMediaStreamDestination();
      sender.replaceTrack(bus.stream.getAudioTracks()[0]).then(() => { outputReady = true; })
        .catch(error => { window.fdbDuplexBridge.error = error.message; });
    }
    if (destination === this.context.destination) connect.call(this, bus, ...args);
    // Preserve the room's audio graph clock. Chrome itself is always launched muted.
    return connect.call(this, destination, ...args);
  };
  navigator.mediaDevices.getUserMedia = async constraints => {
    if (!constraints.audio || constraints.video || !inputTrack || inputTrack.readyState !== 'live') {
      throw new Error('The examiner audio track is unavailable');
    }
    const input = new MediaStream([inputTrack]);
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
      signal.onclose = () => { bridge.error = 'Benchmark signaling closed'; };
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
        if (peer.connectionState === 'failed') bridge.error = 'Benchmark WebRTC connection failed';
      };
      await peer.setLocalDescription(await peer.createOffer());
      send({type: 'offer', sdp: peer.localDescription.sdp});
    },
    enableMicrophone() {
      const button = document.getElementById('mic');
      if (!inputTrack || !button || button.hidden || button.disabled) return false;
      button.click();
      return true;
    },
    status() {
      return {error: bridge.error, outputReady,
              micReady: document.getElementById('mic')?.textContent === 'Stop microphone'};
    },
  };
}

function loopback(value, protocol) {
  const address = new URL(value);
  if (address.protocol !== protocol || !['localhost', '127.0.0.1'].includes(address.hostname) ||
      address.username || address.password) throw new Error('Benchmark endpoints must use local loopback');
  return address.href;
}

const {values} = parseArgs({strict: false, options: {role: {type: 'string'}, signalUrl: {type: 'string'}}});
if (values.role !== 'B') throw new Error('Use this adapter as the benchmark examinee, role B');
const target = loopback(process.env.DUPLEX_FDB_URL, 'http:');
const signal = loopback(values.signalUrl, 'ws:');
let stopping = false;
process.once('SIGINT', () => { stopping = true; });
process.once('SIGTERM', () => { stopping = true; });
const browser = await startMutedChrome();
try {
  const navigation = await browser.call('Page.navigate', {url: target});
  if (navigation.errorText) throw new Error(navigation.errorText);
  const loaded = Date.now() + 10_000;
  while (!await browser.page(origin => location.origin === origin && Boolean(document.getElementById('mic')),
      new URL(target).origin)) {
    if (Date.now() > loaded) throw new Error('Duplex Live did not load');
    await sleep(50);
  }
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
  if (!stopping) console.log('Duplex examinee microphone and WebRTC playout ready');
  while (!stopping) {
    await sleep(250);
    const {error} = await browser.page(() => window.fdbDuplexBridge.status());
    if (error && !stopping) throw new Error(error);
  }
} finally {
  await browser.close();
}
