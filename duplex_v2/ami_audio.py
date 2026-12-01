"""Acquire the pinned AMI headset roster and index windows on its sample clock."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import wave

if __package__:
    from .ami_timing import HEADSET_ROOT
else:
    from ami_timing import HEADSET_ROOT


RATE = 16_000


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def pinned_rows(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'AMI input changed: {path.name}')
    return [json.loads(line) for line in raw.splitlines()]


def track_path(row):
    meeting, channel = row['meeting'], row['channel']
    if not isinstance(meeting, str) or not re.fullmatch(r'[A-Za-z0-9]+', meeting):
        raise ValueError('Invalid AMI meeting identifier')
    if type(channel) is not int or not 0 <= channel <= 7:
        raise ValueError('Invalid AMI headset channel')
    if row['fold'] not in ('train', 'dev', 'heldout'):
        raise ValueError('Missing AMI fold')
    filename = f'{meeting}.Headset-{channel}.wav'
    if row['url'] != f'{HEADSET_ROOT}/{meeting}/audio/{filename}':
        raise ValueError(f'Unexpected publisher URL for {filename}')
    return Path(meeting) / filename


def inspect_wav(path):
    with wave.open(str(path), 'rb') as reader:
        channels = reader.getnchannels()
        if channels not in (1, 2) or (reader.getsampwidth(), reader.getframerate()) != (2, RATE):
            raise ValueError('Expected 16 kHz PCM16 AMI headset audio')
        frames = reader.getnframes()
        if frames < RATE:
            raise ValueError('Unexpectedly short AMI headset track')
        if channels == 2:
            remaining = frames
            while remaining:
                count = min(remaining, 262_144)
                block = reader.readframes(count)
                if len(block) != count * 4:
                    raise ValueError('Truncated AMI headset payload')
                if block[0::4] != block[2::4] or block[1::4] != block[3::4]:
                    raise ValueError('Unexpected independent channels in an AMI headset track')
                remaining -= count
        else:
            reader.setpos(frames - 1)
            if len(reader.readframes(1)) != 2:
                raise ValueError('Truncated AMI headset payload')
    return dict(frames=frames, sample_rate=RATE, channels=channels,
                channel_layout='mono' if channels == 1 else 'identical-dual-mono',
                sha256=sha256(path), bytes=path.stat().st_size)


def materialize(row, output, cache, cached_hashes, published_hashes, allow_download):
    relative = track_path(row)
    destination = output / relative
    destination.parent.mkdir(exist_ok=True)
    reused = cache / relative.name if cache is not None and relative.name in cached_hashes else None
    expected = published_hashes.get(str(relative), cached_hashes.get(relative.name))
    if destination.is_file():
        proof = inspect_wav(destination)
        if expected is not None and proof['sha256'] != expected:
            raise ValueError(f'Previously verified AMI track changed: {relative}')
        return dict(row, file=str(relative), **proof)
    if reused is None and not allow_download:
        raise FileNotFoundError(f'AMI track is not cached: {relative}')
    with tempfile.TemporaryDirectory(prefix='.incoming-', dir=destination.parent) as stage:
        staged = Path(stage) / relative.name
        if reused is not None and reused.is_file():
            shutil.copyfile(reused, staged)
        elif allow_download:
            subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location',
                            '--proto', '=https', '--proto-redir', '=https', '--max-redirs', '3',
                            '--connect-timeout', '15', '--max-time', '180', '--retry', '2',
                            '--retry-max-time', '240', '--limit-rate', '6M',
                            '--output', str(staged), row['url']], check=True)
        else:
            raise FileNotFoundError(f'AMI track is not cached: {relative}')
        proof = inspect_wav(staged)
        if expected is not None and proof['sha256'] != expected:
            raise ValueError(f'Known AMI track changed: {relative}')
        staged.replace(destination)
    return dict(row, file=str(relative), **proof)


def index_window(event, tracks):
    """Join the annotated endpoints to verified files using original sample offsets."""
    meeting = event['meeting']
    onset = event['start_ms'] * (RATE // 1000)
    release = event['prev_end_ms'] * (RATE // 1000)
    selected = {}
    for speaker, headset in event['headset'].items():
        track = tracks[meeting, headset['channel']]
        if track['fold'] != event['fold'] or track['speaker'] != speaker or track['participant'] != headset['participant']:
            raise ValueError(f'AMI participant or split changed: {meeting}/{speaker}')
        selected[speaker] = dict(file=track['file'], sha256=track['sha256'], channel=track['channel'])
    length = min(tracks[meeting, item['channel']]['frames'] for item in selected.values())
    if not (0 <= onset < length and 0 <= release < length):
        return None
    return dict(event, headset=selected, sample_rate=RATE, onset_sample=onset,
                previous_end_sample=release, first_sample=max(0, min(onset, release) - RATE),
                stop_sample=min(length, max(onset, release) + RATE))


def curriculum_windows(windows, count):
    """Select unique TRAIN sample-clock events, spreading each class across meetings."""
    groups = {kind: defaultdict(list) for kind in ('same_speaker_pause', 'overlap')}
    seen = set()
    for row in windows:
        kind = row['kind']
        if row['fold'] != 'train' or kind not in groups:
            continue
        onset, release = row['onset_sample'], row['previous_end_sample']
        gap = row['gap_ms']
        if not (row['sample_rate'] == RATE and onset - release == gap * (RATE // 1000)
                and row['first_sample'] <= min(onset, release)
                and max(onset, release) < row['stop_sample']
                and (1500 <= gap <= 2500 if kind == 'same_speaker_pause' else gap < 0)):
            raise ValueError('Inconsistent AMI curriculum sample clock')
        speakers = tuple(row[role] for role in ('previous', 'next'))
        channels = tuple(row['headset'][speaker]['channel'] for speaker in speakers)
        event = (row['meeting'], channels, onset, release)
        if event in seen:
            raise ValueError('Duplicate AMI curriculum event')
        seen.add(event)
        event_id = hashlib.sha256(json.dumps(event).encode()).hexdigest()
        groups[kind][row['meeting']].append((event_id, row))

    available = {kind: sum(map(len, meetings.values())) for kind, meetings in groups.items()}
    pauses = min(count // 2, available['same_speaker_pause'])
    required = {'same_speaker_pause': pauses, 'overlap': count - pauses}
    if not pauses or available['overlap'] < required['overlap']:
        raise ValueError(f'Insufficient unique AMI timing windows: {available}')
    chosen = []
    for kind, meetings in groups.items():
        spread = [(rank, event_id, row) for events in meetings.values()
                  for rank, (event_id, row) in enumerate(sorted(events))]
        for _, event_id, row in sorted(spread)[:required[kind]]:
            chosen.append(dict(id=f'ami-{event_id}', **row))
    return chosen, available


def export_curriculum_windows(archive, output, index_sha, episode_targets):
    index_path = archive / 'audio-index.json'
    if sha256(index_path) != index_sha:
        raise ValueError('AMI headset index changed')
    index = json.loads(index_path.read_text())
    windows = pinned_rows(archive / 'windows.jsonl', index['windows_sha256'])
    # One in five episodes is an interaction case. Larger mixtures reuse the smaller slate.
    batches = [(episodes, *curriculum_windows(windows, episodes // 5)) for episodes in episode_targets]
    output.mkdir(exist_ok=False)
    reports = {}
    for episodes, chosen, available in batches:
        artifact = output / f'windows-{episodes}.jsonl'
        with artifact.open('x') as stream:
            for row in chosen:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
        counts = Counter(row['kind'] for row in chosen)
        reports[episodes] = dict(path=artifact.name, sha256=sha256(artifact),
                                 unique_events=len(chosen), selected=counts, available=available,
                                 meetings=len({row['meeting'] for row in chosen}))
    result = dict(license=index['license'], credit=index['credit'], audio_index_sha256=index_sha,
                  source_windows_sha256=index['windows_sha256'], targets=reports,
                  teacher_episodes=0, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def acquire(source, output, identity, cache=None, allow_download=False):
    if allow_download and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Use a scheduled Isambard job for the full AMI audio transfer')
    rows = pinned_rows(source / 'headsets.jsonl', identity['roster_sha256'])
    events = pinned_rows(source / 'events.jsonl', identity['events_sha256'])
    keys = {track_path(row) for row in rows}
    if len(keys) != len(rows) or not rows or not events:
        raise ValueError('Expected one roster entry per headset and a nonempty timing index')
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / '.transfer.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        journal = output / 'transfer.jsonl'
        published = {}
        if journal.is_file():
            with journal.open() as log:
                for line in log:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A job can stop in the middle of appending a row.
                    if 'sha256' in record:
                        published[record['file']] = record['sha256']

        def fetch(row):
            try:
                return materialize(row, output, cache, identity['cached_tracks'], published, allow_download)
            except (OSError, EOFError, ValueError, wave.Error, subprocess.CalledProcessError) as error:
                return dict(row, error=f'{type(error).__name__}: {error}')

        tracks = {}
        failures = 0
        with journal.open('a', buffering=1) as log:
            for result in pool.map(fetch, rows):
                log.write(json.dumps(result, sort_keys=True) + '\n')
                if 'error' in result:
                    failures += 1
                else:
                    tracks[result['meeting'], result['channel']] = result
        print(f'Verified {len(tracks)}/{len(rows)} AMI headsets, {failures} unavailable.', flush=True)
        if failures:
            raise RuntimeError('AMI transfer incomplete. Resume with the same output directory.')

        counts = Counter()
        rejected = Counter()
        meeting_lengths = defaultdict(set)
        for track in tracks.values():
            meeting_lengths[track['meeting']].add(track['frames'])
        with tempfile.TemporaryDirectory(prefix='.index-', dir=output) as temporary:
            staging = Path(temporary)
            with (staging / 'tracks.jsonl').open('w') as manifest:
                for item in tracks.values():
                    manifest.write(json.dumps(item, sort_keys=True) + '\n')
            with (staging / 'windows.jsonl').open('w') as manifest:
                for event in events:
                    window = index_window(event, tracks)
                    if window is None:
                        rejected[event['kind']] += 1
                        continue
                    manifest.write(json.dumps(window, sort_keys=True) + '\n')
                    counts[event['kind']] += 1
            summary = dict(license='CC BY 4.0', credit='AMI Consortium',
                           roster_sha256=identity['roster_sha256'], source_events_sha256=identity['events_sha256'],
                           tracks_sha256=sha256(staging / 'tracks.jsonl'), windows_sha256=sha256(staging / 'windows.jsonl'),
                           tracks=len(tracks), windows=counts, outside_audio=rejected,
                           common_meeting_hours=sum(min(lengths) for lengths in meeting_lengths.values()) / RATE / 3600,
                           unequal_duration_meetings=sorted(meeting for meeting, lengths in meeting_lengths.items()
                                                            if len(lengths) != 1), training_admitted=False)
            (staging / 'audio-index.json').write_text(json.dumps(summary, indent=2) + '\n')
            for name in ('tracks.jsonl', 'windows.jsonl', 'audio-index.json'):
                (staging / name).replace(output / name)
