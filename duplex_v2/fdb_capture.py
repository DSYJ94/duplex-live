"""Run one bound Safety capture on a clock shared by the examiner and recorder."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import wave

from duplex_v2.retention import file_hash


SESSION_SECONDS = 120
STARTUP_SECONDS = 15
CLOSE_SECONDS = 9


def capture(directory, command, *, seconds=SESSION_SECONDS, startup_seconds=STARTUP_SECONDS):
    markers = ['duplex-room.json', 'duplex-examiner-ready', 'duplex-capture-start',
               'duplex-examiner-started', 'duplex-capture.json']
    if any((directory / name).exists() for name in (*markers, 'A.wav', 'B.wav')):
        raise ValueError('Expected a fresh Safety capture directory')
    process = subprocess.Popen(command, start_new_session=True,
                               env={**os.environ, 'DUPLEX_FDB_TIMED_CAPTURE': '1'})

    def await_marker(name, deadline):
        while not (directory / name).exists():
            if process.poll() is not None:
                raise RuntimeError(f'Safety launcher exited before {name}')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Safety startup timed out before {name}')
            time.sleep(.05)

    try:
        deadline = time.monotonic() + startup_seconds
        await_marker('duplex-room.json', deadline)
        await_marker('duplex-examiner-ready', deadline)
        (directory / 'duplex-capture-start').touch(exist_ok=False)
        await_marker('duplex-examiner-started', deadline)
        start = time.monotonic()
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - start
        else:
            raise RuntimeError('Safety launcher exited during capture')
        process.terminate()
        if process.wait(timeout=CLOSE_SECONDS) != 0:
            raise RuntimeError('Safety launcher failed to finalize the recordings')
    finally:
        # Also end any children left behind by a failed startup or interrupted launcher.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()

    recordings = {}
    for role in ('A', 'B'):
        path = directory / f'{role}.wav'
        with wave.open(str(path)) as wav:
            frames = wav.getnframes()
            if frames < seconds * wav.getframerate():
                raise ValueError(f'Safety recording is shorter than the scheduled window: {role}')
            wav.setpos(frames - 1)
            if not wav.readframes(1):
                raise ValueError(f'Truncated Safety recording: {role}')
            recordings[role] = dict(samples=frames, sample_rate=wav.getframerate(), sha256=file_hash(path))
    report = dict(case=directory.name, seconds=seconds, elapsed_seconds=elapsed,
                  room_receipt_sha256=file_hash(directory / 'duplex-room.json'), recordings=recordings)
    with (directory / 'duplex-capture.json').open('x') as output:
        json.dump(report, output)
        output.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('duration', type=int, choices=[SESSION_SECONDS])
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error('Expected the pinned benchmark launcher command')
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    capture(args.directory.resolve(), args.command, seconds=args.duration)


if __name__ == '__main__':
    main()
