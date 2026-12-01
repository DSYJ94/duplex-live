"""Assemble Gate B scene timelines from 24 kHz mono speech clips."""
from array import array
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import wave


RATE = 24_000
SAMPLES_PER_MS = RATE // 1000
QUIET = 240 * SAMPLES_PER_MS
RECEIPT_DELAY = 960 * SAMPLES_PER_MS
NATIVE_FRAME = 1920


class TimingFitError(ValueError):
    def __init__(self, clips):
        super().__init__('Rendered utterances are too short for the measured AMI overlap')
        self.clips = clips


def ami_gap(timing):
    gap = timing['gap_ms'] * SAMPLES_PER_MS
    onset, release, rate = (timing[key] for key in ('onset_sample', 'previous_end_sample', 'sample_rate'))
    kind = timing['kind']
    if (rate != 16_000 or (onset - release) * RATE != gap * rate or timing['fold'] != 'train'
            or not (kind == 'same_speaker_pause' and 1500 <= timing['gap_ms'] <= 2500
                    or kind == 'overlap' and gap < 0)):
        raise ValueError('Invalid AMI sample clock')
    return gap


def write_rows(path, rows, *, buffering=-1):
    with path.open('x', buffering=buffering) as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + '\n')


def spoken_turn(turn):
    role = turn['role']
    if role not in ('user', 'assistant') or not turn['text']:
        return None
    text = turn.get('acoustic_text', turn['text'])
    if turn.get('action') == 'readout' and (code := re.fullmatch(r'([A-Z]+)-(\d+)', text)):
        text = ' '.join(' '.join(part) for part in code.groups()) + '.'
    clip_id = sha256(f'{role}\n{text}'.encode()).hexdigest()
    return dict(clip_id=clip_id, role=role, spoken_text=text)


def load_clip(path):
    raw = path.read_bytes()
    with wave.open(BytesIO(raw), 'rb') as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f'Expected 24 kHz 16-bit mono PCM in {path.name}')
        expected = source.getnframes() * 2
        pcm = source.readframes(source.getnframes())
    if len(pcm) != expected:
        raise ValueError(f'Truncated speech clip {path.name}')
    waveform = array('h', pcm)
    if sys.byteorder == 'big':
        waveform.byteswap()
    window = 10 * SAMPLES_PER_MS
    active = []
    for start in range(0, len(waveform), window):
        block = waveform[start:start + window]
        if sum(sample * sample for sample in block) > len(block) * 327**2:
            active.append(start)
    if not active:
        raise ValueError(f'No active speech window in {path.name}')
    end = min(active[-1] + window, len(waveform))
    return pcm[2 * active[0]:2 * end], sha256(raw).hexdigest()


def layout(scene, get_pcm, *, strict_timing=False):
    """Return speech segments and sample-indexed events on one shared clock."""
    segments, events = [], []
    cursor = QUIET
    last_end = 0
    timing = scene.get('timing')
    for index, turn in enumerate(scene['turns']):
        role = turn['role']
        clip = spoken_turn(turn)
        if role == 'tool':
            events.append(dict(turn=index, role=role, sample=cursor, receipt=turn['receipt']))
            cursor += QUIET
            continue
        if clip is None:
            events.append(dict(turn=index, role=role, sample=cursor, action=turn['action']))
            continue

        start = cursor
        pcm, source_hash = get_pcm(clip['clip_id'])
        n_samples = len(pcm) // 2
        if index == 2 and timing:
            previous = segments[-1]
            gap = timing['gap_ms'] * SAMPLES_PER_MS
            if strict_timing:
                gap = ami_gap(timing)
                same_speaker = previous['role'] == role
                if same_speaker != (timing['kind'] == 'same_speaker_pause'):
                    raise ValueError(f'AMI timing roles changed for {scene["id"]}')
            if timing['kind'] == 'same_speaker_pause' and 1500 <= timing['gap_ms'] <= 2500:
                start = previous['end_sample'] + gap
            elif timing['kind'] == 'overlap' and gap < 0:
                prior_samples = previous['end_sample'] - previous['start_sample']
                overlap = min(-gap, prior_samples - 1, n_samples)
                if strict_timing and overlap != -gap:
                    needed = ((previous['clip_id'], prior_samples, -gap + 1), (clip['clip_id'], n_samples, -gap))
                    raise TimingFitError([dict(clip_id=identity, observed_samples=actual, minimum_samples=required)
                                          for identity, actual, required in needed if actual < required])
                if overlap <= 0:
                    raise ValueError('Expected positive overlap between spoken segments')
                start = previous['end_sample'] - overlap
            else:
                raise ValueError(f'Invalid timing template for {scene["id"]}')
        end = start + n_samples
        segments.append(dict(turn=index, **clip, start_sample=start, end_sample=end,
                             source_wav_sha256=source_hash, pcm=pcm))
        event = dict(turn=index, role=role, sample=start)
        event.update({key: turn[key] for key in ('action', 'call', 'task_id', 'revision') if key in turn})
        events.append(event)
        next_is_receipt = index + 1 < len(scene['turns']) and scene['turns'][index + 1]['role'] == 'tool'
        last_end = max(last_end, end)
        cursor = last_end + (RECEIPT_DELAY if next_is_receipt else QUIET)
    return segments, events, cursor


def write_audio(path, segments, length):
    stereo = bytearray(4 * length)
    for segment in segments:
        offset = 0 if segment['role'] == 'user' else 2
        start = 4 * segment['start_sample'] + offset
        stop = 4 * segment['end_sample'] + offset
        stereo[start:stop:4] = segment['pcm'][::2]
        stereo[start + 1:stop + 1:4] = segment['pcm'][1::2]
    with wave.open(str(path), 'wb') as target:
        target.setparams((2, 2, RATE, 0, 'NONE', 'not compressed'))
        target.writeframes(stereo)


def assemble(source, output, identity, audio=None, *, strict_timing=False):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != identity:
        raise ValueError('Gate B scene hash does not match the sprint pin')
    scenes = [json.loads(row) for row in raw.splitlines()]
    requested = {}
    for scene in scenes:
        for turn in scene['turns']:
            if clip := spoken_turn(turn):
                requested[clip['clip_id']] = clip
    if audio:
        provenance = json.loads((audio / 'provenance.json').read_text())
        if not all(provenance.get(field) for field in ('renderer', 'revision', 'voice_by_role', 'source')):
            raise ValueError('Speech provenance must identify the renderer, its revision, voices and source')
        if strict_timing and provenance.get('synthetic_assistant_sources_sha256') and not provenance.get('clip_catalog_sha256'):
            raise ValueError('Synthetic assistant speech requires a sealed clip catalog')
        catalog = {}
        if strict_timing and 'clip_catalog_sha256' in provenance:
            raw_catalog = (audio / 'clips.jsonl').read_bytes()
            records = [json.loads(line) for line in raw_catalog.splitlines()]
            catalog = {row['clip_id']: row for row in records}
            if (sha256(raw_catalog).hexdigest() != provenance['clip_catalog_sha256']
                    or len(catalog) != len(records) or catalog.keys() != requested.keys()):
                raise ValueError('Combined clip catalog differs from the speech requests')
        for clip_id in requested:
            path = audio / f'{clip_id}.wav'
            _, digest = load_clip(path)
            if catalog and (catalog[clip_id]['wav_sha256'] != digest
                            or any(catalog[clip_id][key] != value for key, value in requested[clip_id].items())):
                raise ValueError('Combined speech clip differs from the sealed catalog')

    output.mkdir(exist_ok=False)
    write_rows(output / 'speech_requests.jsonl', requested.values())
    rejected = []
    if audio:
        def clip_rows():
            for scene in scenes:
                try:
                    segments, events, samples = layout(scene, lambda key: load_clip(audio / f'{key}.wav'),
                                                       strict_timing=strict_timing)
                except TimingFitError as error:
                    rejected.append(dict(id=scene['id'], reason=str(error), timing_clips=error.clips))
                    continue
                wav = output / f'{scene["id"]}.wav'
                write_audio(wav, segments, samples)
                for segment in segments:
                    del segment['pcm']
                yield dict(id=scene['id'], family=scene['family'], timing=scene.get('timing'),
                           wav=wav.name, wav_sha256=sha256(wav.read_bytes()).hexdigest(), samples=samples,
                           segments=segments, events=events)

        write_rows(output / 'audio.jsonl', clip_rows())
        if strict_timing:
            write_rows(output / 'timing-rejected.jsonl', rejected)
        (output / 'speech_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        if strict_timing and provenance.get('synthetic_assistant_sources_sha256'):
            (output / 'clips.jsonl').write_bytes(raw_catalog)
    summary = dict(source_scenes_sha256=identity, scenes=len(scenes), speech_clips=len(requested),
                   sample_rate=RATE, channels=['user', 'assistant'], audio_rendered=bool(audio),
                   word_aligned=False, training_admitted=False)
    if strict_timing:
        summary.update(requires_exact_ami_timing=True, rendered_scenes=len(scenes) - len(rejected) if audio else 0,
                       timing_rejected=len(rejected),
                       speech_requests_sha256=sha256((output / 'speech_requests.jsonl').read_bytes()).hexdigest())
        if audio:
            summary.update(audio_sha256=sha256((output / 'audio.jsonl').read_bytes()).hexdigest(),
                           speech_provenance_sha256=sha256((output / 'speech_provenance.json').read_bytes()).hexdigest(),
                           timing_rejected_sha256=sha256((output / 'timing-rejected.jsonl').read_bytes()).hexdigest())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def native_pcm(assembled, row):
    """Verify the original stereo and provide assistant-left/user-right codec input."""
    import numpy as np

    name = Path(row['wav'])
    if name.name != str(name):
        raise ValueError('Native speech input must be a scene WAV in the assembly directory')
    source = (assembled / name).read_bytes()
    if sha256(source).hexdigest() != row['wav_sha256']:
        raise ValueError(f'Native input WAV changed for {row["id"]}')
    with wave.open(BytesIO(source), 'rb') as reader:
        samples = reader.getnframes()
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), samples) != (RATE, 2, 2, row['samples']):
            raise ValueError(f'Invalid native WAV layout for {row["id"]}')
        payload = reader.readframes(samples)
    if len(payload) != samples * 4:
        raise ValueError(f'Truncated native PCM for {row["id"]}')
    signal = np.frombuffer(payload, dtype='<i2').reshape(-1, 2)[:, ::-1].astype(np.float32) / 32768
    return np.pad(signal, ((0, (-samples) % NATIVE_FRAME), (0, 0)))


def align_scene(scene, row, clips):
    """Join an independent speech clock to the exact scene and receipt events."""
    turns = scene['turns']
    events = row['events']
    planned_speech = {index: clip for index, turn in enumerate(turns) if (clip := spoken_turn(turn))}
    if (len(events) != len(turns) or len(row['segments']) != len(planned_speech)
            or {segment['turn'] for segment in row['segments']} != set(planned_speech)):
        raise ValueError('Scene is missing a timeline segment or receipt event')
    earliest = 0
    for index, (event, turn) in enumerate(zip(events, turns)):
        planned = {name: turn[name] for name in ('role', 'action', 'call', 'task_id', 'revision', 'receipt') if name in turn}
        position = event['sample']
        if ({key: value for key, value in event.items() if key != 'sample'} != dict(turn=index, **planned)
                or not earliest <= position < row['samples']):
            raise ValueError('Scene event or sample clock differs from the plan')
        earliest = position

    rejects = []
    words = {'user': [], 'assistant': []}
    tail = {'user': 0, 'assistant': 0}
    for piece in row['segments']:
        index = piece['turn']
        prompt = planned_speech[index]
        speech = clips[prompt['clip_id']]
        if (any(item[key] != value for item in (piece, speech) for key, value in prompt.items())
                or piece['source_wav_sha256'] != speech['wav_sha256']):
            raise ValueError('The waveform, spoken words or role differs from its independent audit')
        start, end, role = piece['start_sample'], piece['end_sample'], piece['role']
        if start != events[index]['sample'] or not tail[role] <= start < end <= row['samples']:
            raise ValueError('A speech segment is outside its sample range or overlaps its own channel')
        tail[role] = end
        if not speech['passed']:
            rejects.append(prompt['clip_id'])
            continue
        if not speech['timing']:
            raise ValueError('An accepted utterance must have independently timed words')
        last = start
        for word in speech['timing']:
            begin, finish = start + word['start_sample'], start + word['end_sample']
            if not last <= begin < finish <= end:
                raise ValueError('Independent word timestamps fall outside their source clip')
            words[role].append(dict(text=word['text'], start_sample=begin, end_sample=finish, turn=index))
            last = finish
    return words, rejects


def describe_clip_repairs(plans, clips, rejected):
    repairs = {}
    for exclusion in rejected:
        scene = plans[exclusion['id']]
        scoped = {clip['clip_id']: clip for turn in scene['turns'] if (clip := spoken_turn(turn))}
        failures = [(key, 0, 'speech_audit') for key in exclusion.get('failed_clips', [])]
        failures.extend((row['clip_id'], row['minimum_samples'], 'ami_overlap')
                        for row in exclusion.get('timing_clips', []))
        if not failures:
            raise ValueError('Excluded scene does not identify its failed speech clips')
        for key, samples, reason in failures:
            if key not in scoped or type(samples) is not int or samples < 0:
                raise ValueError('Repair target does not match its excluded scene')
            repair = repairs.setdefault(key, dict(**scoped[key], wav_sha256=clips[key]['wav_sha256'],
                                                  minimum_active_samples=0, scene_ids=set(), reasons=set()))
            repair['scene_ids'].add(scene['id'])
            repair['reasons'].add(reason)
            repair['minimum_active_samples'] = max(repair['minimum_active_samples'], samples)
    return [dict(row, scene_ids=sorted(row['scene_ids']), reasons=sorted(row['reasons']))
            for _, row in sorted(repairs.items())]


def native_alignment(source, assembled, audited, output, plan_sha256, *, strict_timing=False):
    plan = source.read_bytes()
    aligned = (assembled / 'audio.jsonl').read_bytes()
    evidence = (audited / 'quality.jsonl').read_bytes()
    if sha256(plan).hexdigest() != plan_sha256:
        raise ValueError('Gate B scene specification does not match the sprint pin')
    plans = {row['id']: row for row in map(json.loads, plan.splitlines())}
    rows = {row['id']: row for row in map(json.loads, aligned.splitlines())}
    clips = {row['clip_id']: row for row in map(json.loads, evidence.splitlines())}
    rejected = []
    if strict_timing:
        receipt = json.loads((assembled / 'summary.json').read_bytes())
        speech_provenance = (assembled / 'speech_provenance.json').read_bytes()
        excluded = (assembled / 'timing-rejected.jsonl').read_bytes()
        rejected = list(map(json.loads, excluded.splitlines()))
        rejected_ids = {row['id'] for row in rejected}
        if (receipt['requires_exact_ami_timing'] is not True or receipt['source_scenes_sha256'] != plan_sha256
                or receipt['rendered_scenes'] != len(rows) or receipt['timing_rejected'] != len(rejected)
                or receipt['audio_sha256'] != sha256(aligned).hexdigest()
                or receipt['speech_provenance_sha256'] != sha256(speech_provenance).hexdigest()
                or receipt['timing_rejected_sha256'] != sha256(excluded).hexdigest()
                or len(rejected_ids) != len(rejected) or rejected_ids & rows.keys()
                or any((plans.get(key, {}).get('timing') or {}).get('kind') != 'overlap' for key in rejected_ids)):
            raise ValueError('Exact timing assembly receipt does not match the rendered and rejected scenes')
        provenance = json.loads(speech_provenance)
        if 'clip_catalog_sha256' in provenance:
            audit_receipt = json.loads((audited / 'summary.json').read_bytes())
            if (audit_receipt['rendered_sha256'] != provenance['clip_catalog_sha256']
                    or audit_receipt['speech_requests_sha256'] != receipt['speech_requests_sha256']
                    or audit_receipt['quality_sha256'] != sha256(evidence).hexdigest()):
                raise ValueError('Independent speech audit does not match the assembled curriculum clips')
    else:
        rejected_ids = set()
    expected_ids = {clip['clip_id'] for scene in plans.values() for turn in scene['turns'] if (clip := spoken_turn(turn))}
    if (not rows or len(rows) != len(aligned.splitlines()) or len(plans) != len(plan.splitlines())
            or rows.keys() | rejected_ids != plans.keys()
            or len(clips) != len(evidence.splitlines()) or clips.keys() != expected_ids
            or any(scene['fold'] != 'train' for scene in plans.values())):
        raise ValueError('Expected the complete original TRAIN audio, scene and speech audit inventories')
    output.mkdir(exist_ok=False)
    accepted = []
    for identity, row in rows.items():
        scene = plans[identity]
        if strict_timing and (timing := scene.get('timing')):
            before, after = next((left, right) for left, right in zip(row['segments'], row['segments'][1:])
                                 if right['turn'] == 2)
            if (row['timing'] != timing or after['start_sample'] - before['end_sample'] != ami_gap(timing)
                    or (before['role'] == after['role']) != (timing['kind'] == 'same_speaker_pause')):
                raise ValueError(f'Rendered sample clock differs from the AMI timing for {identity}')
        words, failed = align_scene(scene, row, clips)
        if failed:
            rejected.append(dict(id=identity, failed_clips=sorted(set(failed))))
            continue
        audio = native_pcm(assembled, row)
        alignments = [[word['text'], [word['start_sample'] / RATE, word['end_sample'] / RATE], 'SPEAKER_MAIN']
                      for word in words['assistant']]
        if not alignments or not words['user']:
            raise ValueError(f'No qualified word alignment for both speakers in {identity}')
        accepted.append(dict(id=identity, wav=row['wav'], wav_sha256=row['wav_sha256'], samples=row['samples'],
                             frames=len(audio) // NATIVE_FRAME, fold='TRAIN', alignments=alignments, words=words,
                             events=[dict(event, causal_frame=(event['sample'] + NATIVE_FRAME - 1) // NATIVE_FRAME)
                                     for event in row['events']]))
    native_rows = output / 'native-input.jsonl'
    rejected_rows = output / 'rejected.jsonl'
    write_rows(native_rows, accepted)
    write_rows(rejected_rows, rejected)
    summary = dict(scenes=len(plans), covered=len(accepted), rejected=len(rejected), plan_sha256=plan_sha256,
                   audio_sha256=sha256(aligned).hexdigest(),
                   audit_sha256=sha256(evidence).hexdigest(), native_channel_order=['assistant', 'user'],
                   all_word_clocks_present=len(accepted) == len(plans), training_admitted=False)
    if strict_timing:
        accepted_ids = {row['id'] for row in accepted}
        coverage = defaultdict(lambda: dict(planned=0, aligned=0, timing_rejected=0, speech_rejected=0))
        for key, scene in plans.items():
            category = coverage[scene['category']]
            category['planned'] += 1
            if key in accepted_ids:
                category['aligned'] += 1
            elif key in rejected_ids:
                category['timing_rejected'] += 1
            else:
                category['speech_rejected'] += 1
        repair_rows = output / 'clip-repairs.jsonl'
        repairs = describe_clip_repairs(plans, clips, rejected)
        write_rows(repair_rows, repairs)
        summary.update(timing_rejected=len(rejected_ids),
                       coverage_by_category=dict(coverage),
                       speech_provenance_sha256=sha256(speech_provenance).hexdigest(),
                       native_input_sha256=sha256(native_rows.read_bytes()).hexdigest(),
                       rejected_sha256=sha256(rejected_rows.read_bytes()).hexdigest(),
                       repair_clips=len(repairs), repair_clips_sha256=sha256(repair_rows.read_bytes()).hexdigest())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
