"""Prepare and score a blinded British voice listening panel."""
from array import array
from collections import defaultdict
from csv import DictReader, DictWriter
from hashlib import file_digest, sha256
import json
from secrets import SystemRandom, token_hex
from statistics import fmean
import wave


RATINGS = ('naturalness', 'british_fit', 'pacing')
FIELDS = ('panel', 'listener', 'clip', *RATINGS)


def excerpt(path, start, end, channel):
    """Extract one assistant channel with its original PCM and sample rate."""
    with wave.open(str(path), 'rb') as source:
        channels, rate = source.getnchannels(), source.getframerate()
        if (channels not in (1, 2) or rate < 16_000 or source.getsampwidth() != 2
                or any(type(value) is not int for value in (start, end, channel))
                or not 0 <= channel < channels or not 0 <= start < end <= source.getnframes()):
            raise ValueError(f'Invalid assistant excerpt in {path.name}')
        source.setpos(start)
        samples = array('h')
        samples.frombytes(source.readframes(end - start))
    if len(samples) != (end - start) * channels:
        raise ValueError(f'Truncated excerpt in {path.name}')
    assistant = samples[channel::channels]
    if not any(assistant):
        raise ValueError(f'Empty assistant excerpt in {path.name}')
    return assistant.tobytes(), rate


def pack(manifest, out, config):
    raw = manifest.read_bytes()
    header, *prompts = [json.loads(line) for line in raw.splitlines()]
    arms = header['arms']
    if (len(arms) != 2 or len(set(arms)) != 2 or header['basis'] not in ('live_capture', 'fixture')
            or len(prompts) < config['min_prompts'] or len({row['prompt'] for row in prompts}) != len(prompts)):
        raise ValueError('A/B panel needs the declared pair of arms and the matched prompt inventory')
    candidates, clip_hashes, source_hashes = [], set(), {}
    for row in prompts:
        if set(row['clips']) != set(arms):
            raise ValueError('Every prompt needs an excerpt from both arms')
        for arm, clip in row['clips'].items():
            source = (manifest.parent / clip['file']).resolve()
            if source not in source_hashes:
                with source.open('rb') as audio:
                    source_hashes[source] = file_digest(audio, 'sha256').hexdigest()
            if source_hashes[source] != clip['sha256']:
                raise ValueError(f'Source recording changed for {row["prompt"]}')
            pcm, rate = excerpt(source, clip['start'], clip['end'], clip['channel'])
            sound = sha256(pcm + rate.to_bytes(4, 'little')).hexdigest()
            if sound in clip_hashes:
                raise ValueError('Each blinded clip needs distinct audio')
            clip_hashes.add(sound)
            candidates.append((row['prompt'], arm, pcm, rate))

    panel = token_hex(8)
    SystemRandom().shuffle(candidates)
    out.mkdir(mode=0o700, exist_ok=False)
    public = out / 'listener'
    public.mkdir()
    keys = []
    for index, (prompt, arm, pcm, rate) in enumerate(candidates, start=1):
        clip = f'{index:03d}.wav'
        path = public / clip
        with wave.open(str(path), 'wb') as target:
            target.setparams((1, 2, rate, 0, 'NONE', 'PCM'))
            target.writeframes(pcm)
        keys.append(dict(clip=clip, prompt=prompt, arm=arm, sha256=sha256(path.read_bytes()).hexdigest()))
    with (public / 'ratings.csv').open('x', newline='') as file:
        writer = DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(dict(panel=panel, clip=key['clip']) for key in keys)
    (out / 'key.json').write_text(json.dumps(dict(panel=panel, basis=header['basis'], arms=arms,
        source_sha256=sha256(raw).hexdigest(), clips=keys), indent=2) + '\n')


def score(panel, ratings, out, config):
    key_raw = (panel / 'key.json').read_bytes()
    key = json.loads(key_raw)
    clips = {row['clip']: row for row in key['clips']}
    cohorts = defaultdict(set)
    for clip in clips.values():
        cohorts[clip['arm']].add(clip['prompt'])
    first, second = key['arms']
    if (first == second or set(cohorts) != {first, second} or cohorts[first] != cohorts[second]
            or len(cohorts[first]) < config['min_prompts'] or len(clips) != len(key['clips'])
            or len(clips) != 2 * len(cohorts[first]) or key['basis'] not in ('live_capture', 'fixture')):
        raise ValueError('The private key must contain both complete matched cohorts')
    for name, clip in clips.items():
        if ((panel / 'listener' / name).name != name or
                sha256((panel / 'listener' / name).read_bytes()).hexdigest() != clip['sha256']):
            raise ValueError('A blinded clip is missing or changed')
    listeners = defaultdict(dict)
    with ratings.open(newline='') as file:
        reader = DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError('Use the blinded panel ratings template')
        for row in reader:
            clip, listener = row['clip'], row['listener'].strip().lower()
            if (row['panel'] != key['panel'] or clip not in clips or not listener
                    or clip in listeners[listener] or any(row[name] not in {'1', '2', '3', '4', '5'} for name in RATINGS)):
                raise ValueError('Each listener must rate each clip once on the 1–5 scale')
            listeners[listener][clip] = tuple(int(row[name]) for name in RATINGS)
    if len(listeners) < config['min_listeners'] or any(rows.keys() != clips.keys() for rows in listeners.values()):
        raise ValueError(f'The panel requires all clips from at least {config["min_listeners"]} listeners')
    scores = {}
    for arm in key['arms']:
        names = [name for name, clip in clips.items() if clip['arm'] == arm]
        means = {axis: fmean(rows[name][index] for rows in listeners.values() for name in names)
                 for index, axis in enumerate(RATINGS)}
        qualifies = all(means[axis] >= config['min_mos'] for axis in ('naturalness', 'british_fit'))
        scores[arm] = dict(clips=len(names), **{axis: round(value, 3) for axis, value in means.items()},
                           passed=key['basis'] == 'live_capture' and qualifies)
    with out.open('x') as file:
        json.dump(dict(basis=key['basis'], panel=key['panel'], listeners=len(listeners), scores=scores,
                       key_sha256=sha256(key_raw).hexdigest(), ratings_sha256=sha256(ratings.read_bytes()).hexdigest()),
                  file, indent=2)
        file.write('\n')
