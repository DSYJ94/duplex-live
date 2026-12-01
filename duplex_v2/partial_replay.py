"""Capture actual Nemotron partials against the assembled stereo scene clock."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

from duplex_v2.dynamics_reward import interaction_window
from duplex_v2.dynamics_rollout import FRAME, read_microphone
from duplex_v2.gate_b_audio import RATE

MAX_FRAMES = 150
OBSERVATION_FRAMES = 8


async def capture(session, endpoint, audio):
    """Use the room's 80 ms float PCM and finish protocol, paced by a monotonic clock."""
    if len(audio) % FRAME or not 1 <= len(audio) // FRAME <= MAX_FRAMES:
        raise ValueError('The replay must fit the room recognition protocol')
    loop = asyncio.get_running_loop()
    uploads = []
    partials = []
    async with session.ws_connect(endpoint, max_msg_size=16_384) as socket:
        start = loop.time()

        def elapsed():
            return round((loop.time() - start) * 1_000_000)

        async def send():
            for offset in range(0, len(audio), FRAME):
                deadline = start + (offset + FRAME) / RATE
                await asyncio.sleep(max(0, deadline - loop.time()))
                await socket.send_bytes(audio[offset:offset + FRAME].astype('<f4', copy=False).tobytes())
                uploads.append(elapsed())
            await socket.send_json({'kind': 'finish'})
            return elapsed()

        sending = asyncio.create_task(send())
        try:
            async with asyncio.timeout(26):
                async for message in socket:
                    if message.type != aiohttp.WSMsgType.TEXT:
                        break
                    arrived = elapsed()
                    event = message.json()
                    text = event.get('text')
                    if event.get('kind') == 'partial' and isinstance(text, str):
                        covered = event.get('input_samples')
                        if type(covered) is not int or not 0 < covered <= len(uploads) * 1280:
                            raise ValueError('A partial claimed samples the client had not sent')
                        partials.append(dict(arrived_us=arrived, input_samples=covered, text=text))
                    elif event.get('kind') == 'recognized' and isinstance(text, str):
                        finished = await sending
                        return dict(status='recognized', upload_us=uploads, partials=partials,
                                    finish_us=finished, final_us=arrived, final_text=text)
                    else:
                        break
        except TimeoutError:
            return dict(status='timeout', upload_us=uploads, partials=partials)
        finally:
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)
    return dict(status='recognition_error', upload_us=uploads, partials=partials)


def replay_span(row):
    """Start overlap recognition with the assistant turn, after the earlier user turn."""
    prior = row.get('prior_speech')
    origin = prior[0] // FRAME * FRAME if prior else 0
    window = row['window']
    release_frame = (window['turn_onset'] + FRAME - 1) // FRAME
    end = min(window['samples'] // FRAME, origin // FRAME + MAX_FRAMES,
              release_frame + OBSERVATION_FRAMES) * FRAME
    return origin, end


async def replay(scenes, endpoint, output):
    inventory = json.loads((scenes / 'summary.json').read_bytes())['timing_windows']
    rows = [row for line in (scenes / 'audio.jsonl').read_bytes().splitlines()
            if (row := json.loads(line))['timing'] is not None]
    if len(rows) != sum(inventory.values()) or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Replay inventory does not match the assembled timing scenes')
    async with aiohttp.ClientSession() as session:
        with output.open('x', buffering=1) as receipts:
            for scene in rows:
                row = interaction_window(scene)
                origin, end = replay_span(row)
                released = row['window']['turn_onset']
                if end < released + RATE * 400 // 1000:
                    receipt = dict(status='insufficient_observation_window')
                else:
                    audio = read_microphone(scenes, row)
                    receipt = await capture(session, endpoint, audio[origin:end])
                receipts.write(json.dumps(dict(id=row['id'], timing_id=row['timing_id'], kind=row['kind'],
                                               meeting=scene['timing']['meeting'], origin_sample=origin,
                                               release_sample=released, end_sample=end,
                                               **receipt)) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('endpoint')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    asyncio.run(replay(args.scenes, args.endpoint, args.output))


if __name__ == '__main__':
    main()
