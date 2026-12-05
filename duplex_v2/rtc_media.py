"""One full-duplex WebRTC/Opus media peer at the room's 24 kHz PCM boundary."""

import asyncio
from base64 import b64encode
from dataclasses import dataclass, field
from fractions import Fraction
import hmac
import re
from struct import Struct
from time import time
from uuid import uuid4

import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCRtpSender, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame, AudioResampler, CodecContext


RATE = 24_000
RTP_FRAME = RATE // 50
ROOM_FRAME = 1_920
MAX_PENDING_BYTES = RATE * 4 // 2
TURN_CREDENTIAL_SECONDS = 3600
_OPUS_REPLY_HEADER = Struct('<IIIHH')
_TURN_URL = re.compile(r'(turns?):([a-zA-Z0-9.-]+|\[[0-9a-fA-F:]+\])(?::([0-9]+))?(?:\?transport=(udp|tcp))?')


@dataclass(frozen=True)
class TurnRelay:
    url: str
    secret: str = field(repr=False)
    relay_only: bool = False

    def __post_init__(self):
        match = _TURN_URL.fullmatch(self.url)
        if (not match or (match[3] and not 1 <= int(match[3]) <= 65535)
                or (match[1] == 'turns' and match[4] == 'udp')):
            raise ValueError('Expected a TURN URL without embedded credentials')
        if not self.secret or self.secret.strip() != self.secret:
            raise ValueError('Expected the TURN authentication secret from the gateway environment')

    def ice_config(self, *, now=None):
        expires = int(time() if now is None else now) + TURN_CREDENTIAL_SECONDS
        username = f'{expires}:{uuid4().hex}'
        credential = b64encode(hmac.digest(self.secret.encode(), username.encode(), 'sha1')).decode('ascii')
        ice = dict(urls=self.url, username=username, credential=credential)
        return ice, RTCConfiguration(iceServers=[RTCIceServer(**ice)]), expires


class OpusReplyEncoder:
    """Encode one speech generation, including exact priming and tail trim marks."""

    def __init__(self, speech_id):
        if type(speech_id) is not int or not 0 < speech_id < 2**32:
            raise ValueError('Invalid Opus reply speech identity')
        self.speech_id = speech_id
        self.sample_count = self.encoded = 0
        self.ordinal = 0
        self.pending = bytearray()
        self.codec = CodecContext.create('libopus', 'w')
        self.codec.sample_rate = RATE
        self.codec.layout = 'mono'
        self.codec.format = 's16'
        self.codec.time_base = Fraction(1, RATE)
        self.codec.bit_rate = 32_000
        self.codec.options = {'application': 'lowdelay', 'frame_duration': '20', 'vbr': 'constrained'}
        self.codec.open()
        if self.codec.frame_size != RTP_FRAME:
            raise RuntimeError('Unexpected Opus encoder packet duration')

    def _wrap(self, packets, sequence):
        result = []
        for packet in packets:
            start = max(0, -packet.pts)
            count = min(packet.pts + RTP_FRAME, self.sample_count) - max(packet.pts, 0)
            if count <= 0:
                continue
            header = _OPUS_REPLY_HEADER.pack(self.speech_id, self.ordinal, sequence + len(result), start, count)
            result.append(header + bytes(packet))
            self.ordinal += 1
        return result

    def _frame(self, samples):
        pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        frame = AudioFrame.from_ndarray(pcm, format='s16', layout='mono')
        frame.sample_rate = RATE
        frame.time_base = self.codec.time_base
        frame.pts = self.encoded
        self.encoded += len(samples)
        return frame

    def append(self, pcm, sequence):
        if not 0 < len(pcm) <= ROOM_FRAME * 4 or len(pcm) % 4:
            raise ValueError('Expected one bounded 24 kHz float PCM packet')
        samples = np.frombuffer(pcm, dtype='<f4')
        if not np.isfinite(samples).all():
            raise ValueError('Cannot encode nonfinite room audio')
        self.sample_count += len(samples)
        self.pending.extend(pcm)
        packets = []
        while len(self.pending) >= RTP_FRAME * 4:
            samples = np.frombuffer(self.pending[:RTP_FRAME * 4], dtype='<f4')
            del self.pending[:RTP_FRAME * 4]
            packets.extend(self.codec.encode(self._frame(samples)))
        return self._wrap(packets, sequence)

    def finish(self, sequence):
        packets = []
        if self.pending:
            samples = np.frombuffer(self.pending, dtype='<f4')
            padded = np.pad(samples, (0, RTP_FRAME - len(samples)))
            packets.extend(self.codec.encode(self._frame(padded)))
            del samples
            self.pending.clear()
        packets.extend(self.codec.encode(None))
        return self._wrap(packets, sequence)


class RoomAudioTrack(MediaStreamTrack):
    """Pace output continuously, discarding locally queued audio when its speech retires."""

    kind = 'audio'

    def __init__(self):
        super().__init__()
        self.pending = bytearray()
        self.latest = 0
        self.speech = None
        self.samples_sent = 0
        self.next_packet = None

    def begin(self, identity):
        if type(identity) is not int or identity <= self.latest:
            raise ValueError('WebRTC speech identities must increase')
        self.latest = self.speech = identity
        self.pending.clear()

    def append(self, identity, pcm):
        if self.speech is None or identity != self.speech:
            return False
        if not 0 < len(pcm) <= ROOM_FRAME * 4 or len(pcm) % 4:
            raise ValueError('Expected one bounded 24 kHz float PCM packet')
        samples = np.frombuffer(pcm, dtype='<f4')
        if not np.isfinite(samples).all():
            raise ValueError('Cannot encode nonfinite room audio')
        if len(self.pending) + len(pcm) > MAX_PENDING_BYTES:
            raise BufferError('WebRTC audio queue exceeded half a second')
        self.pending.extend(pcm)
        return True

    def retire(self, identity):
        if identity == self.speech:
            self.speech = None
            self.pending.clear()

    async def recv(self):
        if self.readyState != 'live':
            raise MediaStreamError
        loop = asyncio.get_running_loop()
        now = loop.time()
        # Advance by one packet even when silent. After a scheduler stall, avoid a burst of old packet deadlines.
        if self.next_packet is None or self.next_packet < now - .04:
            self.next_packet = now
        await asyncio.sleep(max(0, self.next_packet - now))
        self.next_packet += RTP_FRAME / RATE
        length = min(RTP_FRAME * 4, len(self.pending))
        pcm = np.zeros((1, RTP_FRAME), dtype=np.int16)
        if length:
            source = np.frombuffer(self.pending[:length], dtype='<f4')
            pcm[0, :len(source)] = np.rint(np.clip(source, -1, 1) * 32767).astype(np.int16)
            del self.pending[:length]
        frame = AudioFrame.from_ndarray(pcm, format='s16', layout='mono')
        frame.sample_rate = RATE
        frame.time_base = Fraction(1, RATE)
        frame.pts = self.samples_sent
        self.samples_sent += RTP_FRAME
        return frame


REPLY_CHANNEL = 'duplex-opus-replies'


class RoomOpusPeer:
    """Negotiate only Opus audio and give the room 80 ms microphone PCM frames."""

    def __init__(self, on_pcm, configuration=None, *, receive_only=False, replies=False):
        self.peer = RTCPeerConnection(configuration or RTCConfiguration(iceServers=[]))
        self.output = None if receive_only else RoomAudioTrack()
        transceiver = self.peer.addTransceiver('audio' if receive_only else self.output,
                                               direction='recvonly' if receive_only else 'sendrecv')
        transceiver.setCodecPreferences([codec for codec in RTCRtpSender.getCapabilities('audio').codecs
                                         if codec.mimeType.lower() == 'audio/opus'])
        self.receive_task = None
        self.replies = replies
        self.reply_channel = None

        @self.peer.on('datachannel')
        def datachannel(channel):
            if (not self.replies or self.reply_channel is not None or channel.label != REPLY_CHANNEL
                    or channel.ordered or channel.maxRetransmits != 0):
                channel.close()
                return
            self.reply_channel = channel

        @self.peer.on('track')
        def started(track):
            if track.kind == 'audio' and self.receive_task is None:
                self.receive_task = asyncio.create_task(self._receive(track, on_pcm))

    @staticmethod
    async def _receive(track, on_pcm):
        resampler = AudioResampler(format='flt', layout='mono', rate=RATE)
        pending = bytearray()
        delivered = 0
        try:
            while True:
                for frame in resampler.resample(await track.recv()):
                    pending.extend(frame.to_ndarray().astype('<f4', copy=False).tobytes())
                    while len(pending) >= ROOM_FRAME * 4:
                        pcm = bytes(pending[:ROOM_FRAME * 4])
                        del pending[:ROOM_FRAME * 4]
                        delivered += ROOM_FRAME
                        await on_pcm(pcm, delivered)
        except MediaStreamError:
            return

    async def answer(self, offer):
        media = [line.split() for line in offer.splitlines() if line.startswith('m=')]
        expected = ['m=audio', 'm=application'] if self.replies else ['m=audio']
        if len(offer) > 65_536 or [section[0] for section in media] != expected:
            raise ValueError('Unexpected WebRTC media sections')
        await self.peer.setRemoteDescription(RTCSessionDescription(sdp=offer, type='offer'))
        await self.peer.setLocalDescription(await self.peer.createAnswer())
        return self.peer.localDescription.sdp

    async def close(self):
        if self.receive_task is not None:
            self.receive_task.cancel()
            await asyncio.gather(self.receive_task, return_exceptions=True)
        if self.output is not None:
            self.output.stop()
        await self.peer.close()
