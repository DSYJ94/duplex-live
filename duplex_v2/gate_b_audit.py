"""Independently transcribe and time the rendered Gate B utterances."""
from hashlib import sha256
from collections import Counter
from importlib import metadata
from inspect import getfile
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from data.venus.asr import enable_complete_word_timestamps, wer, words

if __package__:
    from .gate_b_audio import RATE, load_clip, spoken_turn, write_rows
else:
    from gate_b_audio import RATE, load_clip, spoken_turn, write_rows


DIGITS = dict(zip('zero one two three four five six seven eight nine'.split(), '0123456789'))
SPOKEN_DIGITS = {value: key for key, value in DIGITS.items()}
UNIT_SPELLINGS = {'liter': 'litre', 'liters': 'litres', 'meter': 'metre', 'meters': 'metres'}


def normalize(text, reference):
    if re.fullmatch(r'[A-Z] [A-Z](?: \d){4}\.', reference):
        return ''.join(DIGITS.get(word, word) for word in words(text))

    from num2words import num2words

    # Whisper can print the same quantity without spelling out the sign or grouping.
    text = re.sub(r'\b[0-9]{1,3}(?:,[0-9]{3})+\b', lambda match: match[0].replace(',', ''), text)
    text = re.sub(r'(?<=\d)\s*%', ' percent', text)
    text = re.sub(r'\bper\s+cent\b', 'percent', text, flags=re.IGNORECASE)
    text = text.replace('£', ' pound sterling ')
    authored = set(words(reference))
    out = []
    for token in words(text):
        spelling = UNIT_SPELLINGS.get(token)
        if spelling in authored:
            token = spelling
        out.extend(words(num2words(int(token), lang='en_GB')) if token.isdigit() else [token])
    return ' '.join(out)


def reassess(requests, clips, prior, output, pin, audit_sha256):
    """Recheck display forms against the exact persisted independent audio evidence."""
    raw = requests.read_bytes()
    rendered = (clips / 'clips.jsonl').read_bytes()
    evidence = (prior / 'quality.jsonl').read_bytes()
    prior_summary = json.loads((prior / 'summary.json').read_text())
    if (sha256(raw).hexdigest() != pin['requests_sha256'] or sha256(evidence).hexdigest() != audit_sha256
            or prior_summary['recognizer'] != pin['asr_revision']
            or prior_summary['rendered_sha256'] != sha256(rendered).hexdigest()):
        raise ValueError('Expected the exact completed Gate B speech audit')
    expected = {row['clip_id']: row for row in map(json.loads, raw.splitlines())}
    render = {row['clip_id']: row for row in map(json.loads, rendered.splitlines())}
    rows = [json.loads(line) for line in evidence.splitlines()]
    if (len(rows) != len(expected) or len(rows) != len(raw.splitlines())
            or len(rows) != len(rendered.splitlines()) or len(rows) != prior_summary['clips']
            or {row['clip_id'] for row in rows} != expected.keys() or render.keys() != expected.keys()
            or sum(row['passed'] for row in rows) != prior_summary['passed']):
        raise ValueError('Audit and speech inventories disagree')

    reviewed, unresolved = [], []
    formatting_passes = withdrawn = 0
    for row in rows:
        identity = row['clip_id']
        source = render[identity]
        if (any(row[key] != value for key, value in expected[identity].items())
                or any(row[key] != source[key] for key in ('wav_sha256', 'peak', 'missing_phonemes'))):
            raise ValueError('Speech evidence differs from the rendered clip')
        reference = row['spoken_text']
        wording = normalize(reference, reference) == normalize(row['recognized'], reference)
        passed = wording and row['usable_word_clock'] and bool(row['timing']) and row['peak'] <= .995 and not row['missing_phonemes']
        formatting_passes += int(passed and not row['passed'])
        withdrawn += int(row['passed'] and not passed)
        reviewed.append(dict(row, same_normalized_words=wording, passed=passed))
        if not passed:
            unresolved.append(dict(**expected[identity], recognized=row['recognized'],
                                   wording_verified=wording, word_clock_verified=row['usable_word_clock'],
                                   previously_passed=row['passed']))
    output.mkdir(exist_ok=False)
    reviewed_path = output / 'quality.jsonl'
    write_rows(reviewed_path, reviewed)
    write_rows(output / 'unresolved.jsonl', unresolved)
    report = dict(clips=len(rows), passed=len(rows) - len(unresolved), unresolved=len(unresolved),
                  formatting_passes=formatting_passes, withdrawn=withdrawn, source_audit_sha256=audit_sha256,
                  reviewed_sha256=sha256(reviewed_path.read_bytes()).hexdigest(),
                  rendered_sha256=prior_summary['rendered_sha256'], recognizer=pin['asr_revision'],
                  new_recognizer_calls=0, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def repair_utterance(prompt):
    """Keep the original task, answer and record value while clarifying its spoken form."""
    from num2words import num2words

    text = prompt['spoken_text']
    if re.fullmatch(r'[A-Z] [A-Z](?: \d){4}\.', text):
        tokens = text.rstrip('.').split()
        render = ' '.join(SPOKEN_DIGITS.get(token, token) for token in tokens) + '.'
        return text, render, 'spell_register_digits'
    if prompt['role'] == 'assistant' and (number := re.fullmatch(r'(\d+)( each)?\.?', text)):
        count = num2words(int(number[1]), lang='en_GB')
        target = f'That gives {count} each.' if number[2] else f'The answer is {count}.'
        return target, target, 'expand_numeric_answer'
    if re.search(r'\bpears\b', text):
        target = re.sub(r'\bpears\b', 'ripe pears', text)
        return target, target, 'disambiguate_fruit'
    if (budget := re.fullmatch(r'Can you convert the (\w+) budget of (\d+) to pounds\?', text)):
        amount = num2words(int(budget[2]), lang='en_GB')
        target = f'Can you convert the {budget[1]} budget of {amount} into British pounds?'
        return target, target, 'disambiguate_target_currency'
    return text, text, 'slow_same_words'


def remaining_utterance(prompt):
    """Rephrase the sparse failures in the pinned second audit without changing their labels."""
    from num2words import num2words

    role, text = prompt['role'], prompt['spoken_text']
    if role == 'assistant':
        if re.fullmatch(r'[A-Z] [A-Z](?: \d){4}\.', text):
            prefix, digits = text[:3], text[4:-1].split()
            render = '. '.join(prefix.split()) + '. ' + ', '.join(SPOKEN_DIGITS[digit] for digit in digits) + '.'
            return text, render, 'separate_register_digits'
        if count := re.fullmatch(r'That gives ([a-z-]+) each\.', text):
            target = f'Each person gets {count[1]}.'
            return target, target, 'put_answer_last'
    if budget := re.fullmatch(r'Can you convert the (\w+) budget of (.+) into British pounds\?', text):
        target = f'The {budget[1]} budget total is {budget[2]}. Can you express that amount in pounds?'
        return target, target, 'separate_amount_and_target_currency'
    if total := re.fullmatch(r'Can you explain how to split (\d+) ripe pears equally between two people\?', text):
        quantity = num2words(int(total[1]), lang='en_GB')
        target = f'There are {quantity} ripe pears. How do two people share them equally?'
        return target, target, 'put_quantity_in_context'
    if duration := re.fullmatch(r'minutes (\d+) hours would be\?', text):
        hours = num2words(int(duration[1]), lang='en_GB')
        target = f'whole minutes are in {hours} hours?'
        return target, target, 'keep_plural_word_in_sentence'
    if transfer := re.fullmatch(r'Actually, I meant Elm Dispatch (\d+)\. Could you check that one instead\?', text):
        number = num2words(int(transfer[1]), lang='en_GB')
        target = f'Actually, could you check Elm Dispatch {number} instead?'
        return target, target, 'rephrase_same_record_redirect'
    if text == 'Could you tell me how many, um':
        target = 'Could you tell me how many, let me think'
        return target, target + '…', 'retain_mid_turn_hesitation'
    raise ValueError(f'No reviewed correction for remaining {role} clip {prompt["clip_id"]}')


def closing_utterance(prompt):
    # These are the three exact failures of the prior pinned independent audit.
    original = prompt['role'], prompt['spoken_text']
    replacements = {
        ('user', 'The office budget total is ninety-nine. Can you express that amount in pounds?'):
            'My office budget is one less than one hundred. What is that worth in pounds?',
        ('assistant', 'Each person gets sixty-eight.'):
            'The share per person is sixty plus eight.',
        ('user', 'There are two hundred and two ripe pears. How do two people share them equally?'):
            'There are two hundred and two pieces of fruit from a pear tree. How should two people share them equally?',
    }
    if original not in replacements:
        raise ValueError(f'No reviewed correction for remaining clip {prompt["clip_id"]}')
    target = replacements[original]
    return target, target, 'express_the_same_exact_quantity_and_subject'


def repair_plan(source, review, output, plan_sha256, review_sha256, *, correction=repair_utterance):
    from collections import Counter

    plan = source.read_bytes()
    raw = (review / 'quality.jsonl').read_bytes()
    if (sha256(plan).hexdigest() != plan_sha256 or sha256(raw).hexdigest() != review_sha256):
        raise ValueError('Repair needs the exact original scenes and reviewed speech evidence')
    scenes = [json.loads(line) for line in plan.splitlines()]
    audited = {row['clip_id']: row for row in map(json.loads, raw.splitlines())}
    original = {prompt['clip_id']: prompt for scene in scenes for turn in scene['turns']
                if (prompt := spoken_turn(turn))}
    if (len(scenes) != 500 or len(audited) != len(raw.splitlines()) or audited.keys() != original.keys()
            or any(audited[key][name] != value for key, row in original.items() for name, value in row.items())):
        raise ValueError('The reviewed evidence does not cover the original speech prompts')
    corrections = {}
    proposals = {}
    reuses = {}
    reasons = Counter()
    for key, prompt in original.items():
        if not audited[key]['passed']:
            corrections[key] = correction(prompt)
    for scene in scenes:
        for turn in scene['turns']:
            prompt = spoken_turn(turn)
            if not prompt:
                continue
            original_key = prompt['clip_id']
            if original_key in corrections:
                text, render, reason = corrections[original_key]
                if text != prompt['spoken_text']:
                    turn['acoustic_text'] = text
                    prompt = spoken_turn(turn)
                key = prompt['clip_id']
                if key in audited and audited[key]['passed']:
                    reuses[key] = dict(**prompt, wav_sha256=audited[key]['wav_sha256'])
                else:
                    candidate = dict(**prompt, render_text=render, speed=.9, repair_reason=reason)
                    if proposals.setdefault(key, candidate) != candidate:
                        raise ValueError('Two repair texts target the same clip identity')
            else:
                reuses[original_key] = dict(**prompt, wav_sha256=audited[original_key]['wav_sha256'])
    if proposals.keys() & reuses.keys():
        raise ValueError('A repaired clip cannot also reuse an old waveform')
    reasons.update(value['repair_reason'] for value in proposals.values())
    output.mkdir(exist_ok=False)
    repaired_scenes = output / 'scenes.jsonl'
    repaired_requests = output / 'requests-repair.jsonl'
    write_rows(repaired_scenes, scenes)
    write_rows(repaired_requests, (proposals[key] for key in sorted(proposals)))
    write_rows(output / 'reuse.jsonl', (reuses[key] for key in sorted(reuses)))
    report = dict(scenes=len(scenes), reused=len(reuses), repair_requests=len(proposals), repairs_by_reason=dict(reasons),
                  original_scenes_sha256=plan_sha256, source_review_sha256=review_sha256,
                  scenes_sha256=sha256(repaired_scenes.read_bytes()).hexdigest(),
                  requests_sha256=sha256(repaired_requests.read_bytes()).hexdigest(), training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def merge_repairs(plan, initial_clips, previous_review, repaired_clips, repaired_audit, output, pin):
    import os

    def read(path, expected=None):
        raw = path.read_bytes()
        if expected is not None and sha256(raw).hexdigest() != expected:
            raise ValueError(f'Unexpected speech inventory digest for {path.name}')
        rows = [json.loads(line) for line in raw.splitlines()]
        by_id = {row['clip_id']: row for row in rows}
        if len(by_id) != len(rows) or any(not re.fullmatch(r'[a-f0-9]{64}', key) for key in by_id):
            raise ValueError('Expected distinct content-addressed speech clips')
        return by_id

    reuse = read(plan / 'reuse.jsonl', pin['reuse_sha256'])
    requests = read(plan / 'requests-repair.jsonl', pin['requests_sha256'])
    past = read(previous_review / 'quality.jsonl', pin['review_sha256'])
    results = read(repaired_audit / 'quality.jsonl')
    summary = json.loads((repaired_audit / 'summary.json').read_text())
    if (set(reuse) & set(requests) or results.keys() != requests.keys()
            or summary['clips'] != len(requests) or summary['recognizer'] != pin['asr_revision']
            or summary['rendered_sha256'] != sha256((repaired_clips / 'clips.jsonl').read_bytes()).hexdigest()
            or sum(row['passed'] for row in results.values()) != summary['passed']):
        raise ValueError('Repair audio and independent audit must cover every replacement')
    sources, merged = {}, {}
    for subset, audit, root in ((reuse, past, initial_clips), (requests, results, repaired_clips)):
        for key, expected in subset.items():
            row = audit[key]
            if (any(row[field] != value for field, value in expected.items())
                    or (subset is reuse and not row['passed'])):
                raise ValueError('A reused or repaired waveform differs from its receipt')
            path = root / f'{key}.wav'
            if load_clip(path)[1] != row['wav_sha256']:
                raise ValueError('The verified speech waveform changed before assembly')
            sources[key], merged[key] = path, row
    provenance = json.loads((repaired_clips / 'provenance.json').read_text())
    provenance.update(source_review_sha256=pin['review_sha256'], repair_requests_sha256=pin['requests_sha256'],
                      unchanged_clips=len(reuse), repaired_clips=len(requests))
    output.mkdir(exist_ok=False)
    clips = output / 'clips'
    clips.mkdir()
    (clips / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for key, path in sources.items():
        os.link(path, clips / path.name)
    audit = output / 'audit'
    audit.mkdir()
    write_rows(audit / 'quality.jsonl', (merged[key] for key in sorted(merged)))
    report = dict(clips=len(merged), reused=len(reuse), repaired=len(requests),
                  passed=sum(row['passed'] for row in merged.values()), training_admitted=False)
    (audit / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def word_clock(chunks, samples):
    timed = []
    last_end = 0
    for chunk in chunks:
        start, end = chunk['timestamp']
        if (start is None or end is None or not (math.isfinite(start) and math.isfinite(end))
                or not 0 <= start < end <= samples / RATE + .02):
            return []
        begin = round(start * RATE)
        finish = min(samples, round(end * RATE))
        if finish <= begin or begin < last_end:
            return []
        timed.append(dict(text=chunk['text'].strip(), start_sample=begin, end_sample=finish))
        last_end = finish
    return timed


def whisper_recognizer(snapshot):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.float16,
                                                    low_cpu_mem_usage=True, attn_implementation='eager').cuda().eval()
    enable_complete_word_timestamps(model)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    return pipeline('automatic-speech-recognition', model=model, tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor, torch_dtype=torch.float16, device=0)


def review_method_sha256():
    """Bind cached review rows to the same normalization and recognizer implementation."""
    versions = {}
    for package in ('torch', 'transformers', 'numpy', 'scipy', 'num2words'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    parts = [Path(path).read_bytes() for path in (__file__, getfile(enable_complete_word_timestamps), getfile(load_clip))]
    parts.append(json.dumps(versions, sort_keys=True).encode())
    return sha256(b'\0'.join(parts)).hexdigest()


def reusable_word_rows(directory, revision, method):
    summary = json.loads((directory / 'summary.json').read_bytes())
    raw = (directory / 'quality.jsonl').read_bytes()
    if (summary.get('shard_rank') is not None or summary.get('recognizer') != revision
            or summary.get('review_method_sha256') != method
            or summary.get('quality_sha256') != sha256(raw).hexdigest()
            or summary.get('training_admitted') is not False):
        raise ValueError('Prior speech review must use the same pinned method and an intact merged receipt')
    rows = [json.loads(line) for line in raw.splitlines()]
    by_id = {row['clip_id']: row for row in rows}
    if len(rows) != len(by_id) or len(rows) != summary['clips']:
        raise ValueError('Prior speech review inventory is incomplete or repeated')
    return by_id


def audit(requests, clips, snapshot, output, pin, *, curriculum=False, shard=None, reuse=None):
    import numpy as np
    from scipy.signal import resample_poly

    raw = requests.read_bytes()
    if sha256(raw).hexdigest() != pin['requests_sha256'] or snapshot.name != pin['asr_revision']:
        raise ValueError('Expected the pinned speech requests and local Whisper revision')
    clips_raw = (clips / 'clips.jsonl').read_bytes()
    render = {row['clip_id']: row for row in map(json.loads, clips_raw.splitlines())}
    if len(render) != len(raw.splitlines()) or any('error' in row for row in render.values()):
        raise ValueError('Complete rendered inventory required for independent speech audit')
    selected = [json.loads(line) for line in raw.splitlines()]
    if curriculum:
        provenance = json.loads((clips / 'provenance.json').read_bytes())
        if (snapshot.resolve().parts[-3:] != ('models--openai--whisper-large-v3-turbo', 'snapshots', pin['asr_revision'])
                or sha256(clips_raw).hexdigest() != provenance['clip_catalog_sha256']
                or provenance['speech_requests_sha256'] != pin['requests_sha256']
                or len(render) != len(clips_raw.splitlines())
                or render.keys() != {row['clip_id'] for row in selected}
                or any(any(render[row['clip_id']][key] != value for key, value in row.items()) for row in selected)):
            raise ValueError('Curriculum speech audit requires the exact combined clip catalog and Whisper snapshot')
    if shard is not None:
        rank, world = shard
        if not curriculum or not 0 <= rank < world <= len(selected):
            raise ValueError('Invalid curriculum speech audit shard')
        selected = selected[rank::world]

    if reuse is not None and not curriculum:
        raise ValueError('Cached word reviews apply only to the curriculum audio audit')
    method = review_method_sha256() if curriculum else None
    cache = reusable_word_rows(reuse, pin['asr_revision'], method) if reuse else {}
    recognize = None
    output.mkdir(exist_ok=False)
    counts = dict(clips=0, wording_match=0, timed=0, passed=0)
    reused = 0

    def results():
        nonlocal recognize, reused
        for row in selected:
            clip_id = row['clip_id']
            rendered = render[clip_id]
            pcm, identity = load_clip(clips / f'{clip_id}.wav')
            if identity != rendered['wav_sha256']:
                raise ValueError(f'Rendered audio changed for {clip_id}')
            prior = cache.get(clip_id)
            if (prior and prior['wav_sha256'] == identity and all(prior.get(key) == value for key, value in row.items())
                    and all(prior[key] == rendered[key] for key in ('peak', 'missing_phonemes'))):
                counts['clips'] += 1
                counts['wording_match'] += prior['same_normalized_words']
                counts['timed'] += prior['usable_word_clock']
                counts['passed'] += prior['passed']
                reused += 1
                yield prior
                continue
            if recognize is None:
                recognize = whisper_recognizer(snapshot)
            samples = len(pcm) // 2
            signal = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
            data = resample_poly(signal, 2, 3)
            result = recognize(dict(array=data, sampling_rate=16_000), return_timestamps='word',
                               generate_kwargs=dict(language='en', task='transcribe', do_sample=False))
            reference, heard = row['spoken_text'], result['text']
            wording = normalize(reference, reference) == normalize(heard, reference)
            clock = word_clock(result.get('chunks', []), samples)
            aligned = bool(clock) and words(' '.join(word['text'] for word in clock)) == words(heard)
            clean = rendered['peak'] <= .995 and not rendered['missing_phonemes']
            passed = wording and aligned and clean
            counts['clips'] += 1
            counts['wording_match'] += wording
            counts['timed'] += aligned
            counts['passed'] += passed
            yield dict(**row, wav_sha256=identity, recognized=heard, raw_wer=wer(reference, heard),
                       same_normalized_words=wording, usable_word_clock=aligned, timing=clock,
                       peak=rendered['peak'], missing_phonemes=rendered['missing_phonemes'], passed=passed)

    write_rows(output / 'quality.jsonl', results())
    summary = dict(**counts, recognizer=pin['asr_revision'], rendered_sha256=sha256(clips_raw).hexdigest(),
                   word_clock='24 kHz samples relative to the trimmed clip origin',
                   acoustic_british_grade_available=False, training_admitted=False)
    if curriculum:
        summary.update(speech_requests_sha256=pin['requests_sha256'],
                       quality_sha256=sha256((output / 'quality.jsonl').read_bytes()).hexdigest(),
                       review_method_sha256=method, reused_clips=reused)
        if reuse:
            summary['source_review_sha256'] = sha256((reuse / 'summary.json').read_bytes()).hexdigest()
    if shard is not None:
        summary.update(shard_rank=rank, shard_world=world)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def audit_curriculum_shard(requests, clips, snapshot, output, pin, rank, world, *, reuse=None):
    """Atomically publish one completed shard, leaving any prior receipt intact."""
    output.mkdir(exist_ok=True)
    destination = output / f'shard-{rank:02d}'
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=output, prefix='.speech-audit-') as temporary:
        staging = Path(temporary) / 'ready'
        audit(requests, clips, snapshot, staging, pin, curriculum=True, shard=(rank, world), reuse=reuse)
        staging.rename(destination)


def merge_curriculum_audit(plan, clips, shards, output, world, revision):
    """Read every shard against the same clip bytes and restore request order."""
    from duplex_v2.curriculum_voice import curriculum_requests

    requests, requests_sha = curriculum_requests(plan)
    merge_word_audit(requests, requests_sha, clips, shards, output, world, revision)


def merge_word_audit(requests, requests_sha, clips, shards, output, world, revision):
    from duplex_v2.ami_audio import pinned_rows
    from duplex_v2.retention import file_hash

    provenance = json.loads((clips / 'provenance.json').read_bytes())
    catalog_sha = provenance['clip_catalog_sha256']
    catalog_rows = pinned_rows(clips / 'clips.jsonl', catalog_sha)
    catalog = {row['clip_id']: row for row in catalog_rows}
    if (not 0 < world <= len(requests) or provenance['speech_requests_sha256'] != requests_sha
            or len(catalog) != len(catalog_rows) or catalog.keys() != {row['clip_id'] for row in requests}):
        raise ValueError('Invalid curriculum audit roster or shard count')
    accepted, totals, inventory = {}, Counter(), {}
    methods, sources = set(), set()
    fields = {'same_normalized_words': 'wording_match', 'usable_word_clock': 'timed', 'passed': 'passed'}
    for rank in range(world):
        shard = shards / f'shard-{rank:02d}'
        receipt_path = shard / 'summary.json'
        if not receipt_path.is_file():
            raise ValueError(f'Missing completed speech audit shard {rank}')
        receipt = json.loads(receipt_path.read_bytes())
        methods.add(receipt.get('review_method_sha256'))
        if receipt.get('source_review_sha256'):
            sources.add(receipt['source_review_sha256'])
        expected = requests[rank::world]
        if (receipt['shard_rank'] != rank or receipt['shard_world'] != world or receipt['recognizer'] != revision
                or receipt['speech_requests_sha256'] != requests_sha or receipt['rendered_sha256'] != catalog_sha
                or receipt['clips'] != len(expected) or receipt['training_admitted'] is not False):
            raise ValueError('Speech audit shard identity differs from the frozen inputs')
        rows = pinned_rows(shard / 'quality.jsonl', receipt['quality_sha256'])
        if len(rows) != len(expected):
            raise ValueError('Speech audit shard coverage is incomplete')
        counts = Counter(clips=len(rows), wording_match=0, timed=0, passed=0)
        for row, request in zip(rows, expected, strict=True):
            key = request['clip_id']
            if (any(row[field] != value for field, value in request.items())
                    or row['wav_sha256'] != catalog[key]['wav_sha256'] or key in accepted
                    or any(type(row[field]) is not bool for field in fields)
                    or row['passed'] != (row['same_normalized_words'] and row['usable_word_clock']
                                         and catalog[key]['peak'] <= .995 and not catalog[key]['missing_phonemes'])):
                raise ValueError('Speech audit item differs from its requested clip')
            for field, count in fields.items():
                counts[count] += row[field]
            accepted[key] = row
        if any(receipt[key] != value for key, value in counts.items()):
            raise ValueError('Speech audit shard counts differ from the quality rows')
        totals.update(counts)
        reused = receipt.get('reused_clips', 0)
        if type(reused) is not int or not 0 <= reused <= len(rows):
            raise ValueError('Invalid count of reused speech review rows')
        totals['reused_clips'] += reused
        inventory[shard.name] = file_hash(receipt_path)
    if len(methods) != 1:
        raise ValueError('Speech audit shards use different review methods')
    with TemporaryDirectory(dir=output.parent, prefix='.speech-audit-merge-') as temporary:
        staging = Path(temporary) / 'ready'
        staging.mkdir()
        quality = staging / 'quality.jsonl'
        write_rows(quality, (accepted[row['clip_id']] for row in requests))
        summary = dict(**totals, recognizer=revision, rendered_sha256=catalog_sha,
                       speech_requests_sha256=requests_sha, quality_sha256=file_hash(quality),
                       shard_receipts=inventory, acoustic_british_grade_available=False, training_admitted=False)
        method, = methods
        if method is not None:
            summary['review_method_sha256'] = method
        if sources:
            summary['source_review_sha256'] = sorted(sources)
        (staging / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(json.dumps(summary), flush=True)
