import asyncio
from hashlib import sha256
import json
import struct
import threading
import unittest
import wave

import pytest

from duplex_v2.runtime import DelegationCoordinator
from serving.delegation.backends import MockBackend


def test_qwen_moe_flop_profile_counts_only_routed_experts():
    from math import prod
    from types import SimpleNamespace

    import pytest
    from duplex_v2.sft_train import qwen_flop_profile

    def tensor(*shape):
        return SimpleNamespace(shape=shape, ndim=len(shape), numel=lambda: prod(shape))

    parameters = [
        ('model.layers.0.mlp.experts.gate_up_proj', tensor(4, 6, 8)),
        ('model.layers.0.mlp.experts.down_proj', tensor(4, 8, 3)),
        ('model.layers.0.mlp.shared_expert.gate_proj.weight', tensor(3, 8)),
        ('model.layers.0.mlp.gate.weight', tensor(4, 8)),
        ('model.layers.0.input_layernorm.weight', tensor(8)),
        ('model.embed_tokens.weight', tensor(100, 8)),
    ]
    config = SimpleNamespace(model_type='qwen3_5_moe_text', num_experts=4, num_experts_per_tok=2,
                             layer_types=['full_attention'], num_attention_heads=2, head_dim=4)
    core = SimpleNamespace(config=config, named_parameters=lambda: iter(parameters),
                           lm_head=SimpleNamespace(weight=tensor(100, 8)))
    assert qwen_flop_profile(core) == dict(decoder_matrix_parameters=2 * (48 + 24) + 24 + 32,
                                          head_parameters=800, attention_width_sum=8)
    config.num_experts_per_tok = 1
    assert qwen_flop_profile(core)['decoder_matrix_parameters'] == 48 + 24 + 24 + 32
    parameters.pop(0)
    with pytest.raises(ValueError, match='expert layout'):
        qwen_flop_profile(core)


def test_ami_curriculum_uses_unique_train_windows_from_the_pinned_index(tmp_path):
    import pytest
    from duplex_v2.ami_audio import curriculum_windows, export_curriculum_windows

    def window(meeting, kind, fold='train', onset=50000):
        pause = kind == 'same_speaker_pause'
        previous, following = 'A', 'A' if pause else 'B'
        gap = 1900 if pause else -80
        release = onset - gap * 16
        return dict(meeting=meeting, kind=kind, fold=fold, previous=previous, next=following,
                    onset_sample=onset, previous_end_sample=release, gap_ms=gap,
                    first_sample=0, stop_sample=100000, sample_rate=16000,
                    headset={previous: {'channel': 0}, following: {'channel': int(not pause)}})

    rows = [window('M1', 'same_speaker_pause'), window('Mdev', 'same_speaker_pause', 'dev'),
            window('Mheld', 'overlap', 'heldout'), window('M1', 'overlap'),
            window('M1', 'overlap', onset=55000), window('M2', 'overlap'), window('M3', 'overlap')]
    with pytest.raises(ValueError, match='Duplicate'):
        curriculum_windows(rows + rows[:1], 2)
    with pytest.raises(ValueError, match='Insufficient'):
        curriculum_windows(rows, 6)
    (tmp_path / 'windows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    index_path = tmp_path / 'audio-index.json'
    index_path.write_text(json.dumps(dict(license='CC BY 4.0', credit='AMI Consortium',
                                          windows_sha256=sha256((tmp_path / 'windows.jsonl').read_bytes()).hexdigest())))
    index_sha = sha256(index_path.read_bytes()).hexdigest()
    output = tmp_path / 'export'
    export_curriculum_windows(tmp_path, output, index_sha, [10, 20])
    small, large = [[json.loads(line) for line in (output / f'windows-{size}.jsonl').read_text().splitlines()]
                    for size in (10, 20)]
    assert {row['id'] for row in small} <= {row['id'] for row in large}
    assert all(row['fold'] == 'train' for row in large)
    assert len({row['id'] for row in large}) == 4
    assert {row['meeting'] for row in large if row['kind'] == 'overlap'} == {'M1', 'M2', 'M3'}
    (tmp_path / 'windows.jsonl').write_text('')
    with pytest.raises(ValueError, match='AMI input changed'):
        export_curriculum_windows(tmp_path, tmp_path / 'bad', index_sha, [10])
    assert not (tmp_path / 'bad').exists()


def test_gate_b_audit_normalizes_display_without_accepting_wrong_words_or_digits():
    import pytest
    from duplex_v2.gate_b_audit import normalize

    pytest.importorskip('num2words')
    for reference, display in (
        ('What is 15 percent of 1200?', 'What is 15% of 1,200?'),
        ('8 identical runs used 32 litres.', 'Eight identical runs used 32 liters.'),
        ('What is that in metres?', 'What is that in meters?'),
        ('R W 1 1 2 1.', 'RW1121'),
    ):
        assert normalize(reference, reference) == normalize(display, reference)
    for reference, changed in (
        ('What is 15 percent of 1200?', 'What is 15% of 1,210?'),
        ('Split ninety pears equally.', 'Split ninety pairs equally.'),
        ('1022', '10.22'), ('R W 1 1 2 1.', 'RW121'), ('1', '£1'),
    ):
        assert normalize(reference, reference) != normalize(changed, reference)


def test_probe_render_reuses_only_complete_hash_matched_clips(tmp_path):
    import pytest
    from duplex_v2.gate_b_kokoro import reusable_clips

    pin = dict(requests_sha256='roster', revision='voice', assets={}, code={}, voice_by_role={'user': 'uk'})
    provenance = {k: v for k, v in pin.items() if k != 'requests_sha256'}
    (tmp_path / 'provenance.json').write_text(json.dumps(dict(provenance, speech_requests_sha256='roster')))
    waveform = struct.pack('<h', 5000) * 480
    rows = []
    for clip in ('complete', 'damaged', 'unpublished'):
        path = tmp_path / f'{clip}.wav'
        with wave.open(str(path), 'wb') as writer:
            writer.setparams((1, 2, 24000, 0, 'NONE', ''))
            writer.writeframes(waveform)
        rows.append(dict(clip_id=clip, samples=480, wav_sha256=sha256(path.read_bytes()).hexdigest()))
    (tmp_path / 'damaged.wav').write_bytes(b'interrupted')
    manifest = tmp_path / 'clips.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows[:2]) + '{"clip_id":"unpub')
    requested = {row['clip_id'] for row in rows}
    assert reusable_clips(tmp_path, requested, pin) == {'complete': rows[0]}
    with pytest.raises(ValueError, match='does not match the pinned'):
        reusable_clips(tmp_path, requested, dict(pin, requests_sha256='another-roster'))

    requests = {clip: dict(clip_id=clip, role='user', spoken_text=clip) for clip in requested}
    source = tmp_path / 'requests.jsonl'
    source.write_text(''.join(json.dumps(row) + '\n' for row in requests.values()))
    (tmp_path / 'provenance.json').write_text(json.dumps(dict(
        provenance, speech_requests_sha256=sha256(source.read_bytes()).hexdigest())))
    final = {'complete': requests['complete'], 'new': dict(clip_id='new', role='user', spoken_text='new')}
    assert reusable_clips(tmp_path, final.keys(), pin, request_rows=final) == {'complete': rows[0]}
    final['complete'] = dict(final['complete'], speed=.9)
    assert reusable_clips(tmp_path, final.keys(), pin, request_rows=final) == {}
    source.write_text('tampered')
    with pytest.raises(ValueError, match='inventory has changed'):
        reusable_clips(tmp_path, final.keys(), pin, request_rows=final)


def test_curriculum_truth_is_multiturn_and_teacher_cannot_rewrite_fixed_facts(tmp_path):
    from collections import Counter
    from contextlib import contextmanager
    from pathlib import Path
    import pytest
    from duplex_v2 import curriculum_teacher
    from duplex_v2.curriculum import generate

    windows = [
        dict(id=f'w{i}', fold='train', kind='same_speaker_pause' if i % 2 else 'overlap')
        for i in range(20)
    ]
    payload = '\n'.join(map(json.dumps, windows)).encode()
    (tmp_path / 'windows-100.jsonl').write_bytes(payload)
    output = tmp_path / 'plan'
    generate(tmp_path, output, dict(episodes=100, seed=2369, windows_sha256=sha256(payload).hexdigest()))
    truth, requests = [[json.loads(line) for line in (output / name).read_text().splitlines()]
                       for name in ('truth.jsonl', 'teacher-requests.jsonl')]
    assert Counter(row['category'] for row in truth) == dict(qa=30, clarify=20, delegation=30, interaction=20)
    assert {row['timing']['id'] for row in truth if 'timing' in row} == {row['id'] for row in windows}
    for scene, request in zip(truth, requests, strict=True):
        assert scene['id'] == request['id'] and 'records' not in request
        assert sum(t['role'] == 'user' for t in scene['turns']) >= 2
        actions = [t['action'] for t in scene['turns'] if 'action' in t]
        if scene['category'] == 'qa':
            assert actions == ['answer', 'answer']
        if scene['category'] == 'clarify':
            assert actions == ['clarify', 'answer']
        if scene['category'] == 'delegation':
            assert actions[:2] == ['delegate', 'answer']
            if scene['family'] == 'cancel':
                assert 'readout' not in actions
        for index, (turn, projected) in enumerate(zip(scene['turns'], request['turns'], strict=True)):
            if turn['role'] == 'tool' or turn.get('action') in {'readout', 'answer', 'answer-start', 'wait'}:
                assert projected == dict(turn=index, role=turn['role'], fixed=True)
            else:
                assert projected == dict(turn=index, role=turn['role'], reference=turn['text'])

    snapshot = tmp_path / 'duplex_v2'
    snapshot.mkdir()
    runner = snapshot / 'curriculum_teacher.py'
    runner.write_bytes(Path(curriculum_teacher.__file__).read_bytes())
    files = json.loads((output / 'summary.json').read_text())
    settings = dict(episodes=100, shards=2, batch_size=7, concurrency=1, requests_sha256=files['requests_sha256'])
    candidates = tmp_path / 'candidates'

    @contextmanager
    def teacher():
        def rewrite(identity, turns):
            choices = [dict(turn=turn['turn'], text=turn['text']) for turn in turns]
            if identity == truth[0]['id']:
                choices[0]['text'] += ' Count only the arrivals.'
            elif identity == truth[1]['id']:
                choices[0]['text'] += ' Thanks.'
            return json.dumps(dict(turns=choices))
        yield rewrite

    for rank in range(2):
        curriculum_teacher.shard(output, candidates, rank, dict(settings, model='fixture', revision='v1'), teacher)
    review = tmp_path / 'review'
    params = settings, files['truth_sha256'], ('fixture', 'v1')
    curriculum_teacher.review_requests(output, candidates, review, *params)
    report = json.loads((review / 'summary.json').read_text())
    assert report['counts'] == dict(needs_review=2, unchanged=98)
    assert report['training_admitted'] is False
    rows = [json.loads(line) for line in (review / 'review-requests.jsonl').read_text().splitlines()]
    flagged, valid = [row for row in rows if row['id'] not in report['controls']]
    change, = flagged['changes']
    assert flagged['id'] == truth[0]['id'] and change['candidate'].endswith('Count only the arrivals.')
    assert flagged['original'] == truth[0]['turns']
    assert Counter(report['controls'].values()) == {True: 8, False: 8}

    @contextmanager
    def judge():
        def evaluate(identity, view):
            assert set(view) == {'category', 'family', 'original', 'changes'}
            if identity == flagged['id']:
                return '{"accept": "true", "reason": "invalid boolean"}'
            return json.dumps({'accept': report['controls'].get(identity, True), 'reason': 'fixture'})
        yield evaluate

    decision_dir = tmp_path / 'decisions'
    decision_settings = dict(settings, episodes=len(rows), shards=1, requests_sha256=report['review_requests_sha256'],
                             model='judge', revision='v2', max_tokens=128)
    decisions = curriculum_teacher.shard(review, decision_dir, 0, decision_settings, judge, review=True)
    assert decisions['counts'] == dict(accepted=9, rejected=8, invalid=1)
    assert decisions['identity']['training_admitted'] is False
    audit_dir = tmp_path / 'audit'
    curriculum_teacher.audit_judgments(review, decision_dir, audit_dir,
        dict(decision_settings, audit_accepted=1, audit_other=1), files['truth_sha256'], ('fixture', 'v1'), ('judge', 'v2'))
    audited = json.loads((audit_dir / 'summary.json').read_text())
    assert audited['judge_controls'] == dict(passed=16, total=16)
    assert audited['strata'] == dict(qa=dict(invalid=dict(population=1, sampled=1),
                                            accepted=dict(population=1, sampled=1)))
    assert audited['training_admitted'] is False
    assert [json.loads(line) for line in (audit_dir / 'human-audit.jsonl').read_text().splitlines()] == [flagged, valid]
    ratings = tmp_path / 'ratings.jsonl'
    labels = [dict(audit_sha256=audited['human_audit_sha256'], reviewer='fixture'),
              dict(id=flagged['id'], accept=False, source_sha256=flagged['source_sha256']),
              dict(id=valid['id'], accept=False, source_sha256=valid['source_sha256'])]
    merged = tmp_path / 'merged'
    ratings.write_text('\n'.join(map(json.dumps, labels)))
    with pytest.raises(ValueError, match='found disagreement'):
        curriculum_teacher.merge_reviewed(output, audit_dir, ratings, merged, files['truth_sha256'], 100, ('judge', 'v2'))
    assert not merged.exists()
    labels[-1]['accept'] = True
    ratings.write_text('\n'.join(map(json.dumps, labels)))
    curriculum_teacher.merge_reviewed(output, audit_dir, ratings, merged, files['truth_sha256'], 100, ('judge', 'v2'))
    materialized = [json.loads(line) for line in (merged / 'scenes.jsonl').read_text().splitlines()]
    assert len(materialized) == 100 and materialized[0] == truth[0] and materialized[2:] == truth[2:]
    assert materialized[1]['turns'][0]['text'] == truth[1]['turns'][0]['text'] + ' Thanks.'
    assert materialized[1]['turns'][1:] == truth[1]['turns'][1:]
    changed_batch = candidates / 'shard-00' / 'batch-0000.json'
    changed_batch.write_bytes(changed_batch.read_bytes() + b' ')
    with pytest.raises(ValueError, match='batch checksum'):
        curriculum_teacher.review_requests(output, candidates, tmp_path / 'rejected', *params)


def test_studio_reference_uses_only_a_verified_training_take(tmp_path):
    import pytest
    from duplex_v2.voice_intake import RATE, prepare_reference

    permission = tmp_path / 'permission.txt'
    permission.write_text('Test fixture permission record.')
    recording = tmp_path / 'studio.wav'
    train_pcm = bytes((11, 22, 0)) * RATE
    listening_pcm = bytes((13, 24, 0)) * RATE
    with wave.open(str(recording), 'wb') as writer:
        writer.setparams((1, 3, RATE, 0, 'NONE', 'not compressed'))
        writer.writeframes(train_pcm + listening_pcm)
    header = dict(speaker_id='fixture', reference_take='condition', permission_sha256=sha256(permission.read_bytes()).hexdigest())
    take = dict(speaker_id='fixture', file='studio.wav', status='usable', transcript='Test words.')
    train = dict(take, id='condition', split='train', start_sample=0, end_sample=RATE)
    listening = dict(take, id='held', split='listening', start_sample=RATE, end_sample=RATE*2)
    index = tmp_path / 'index.jsonl'

    def set_index(*rows):
        index.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    set_index(header, train, listening)
    result = tmp_path / 'result'
    prepare_reference(index, tmp_path, permission, result, duration_seconds=(1, 2))
    manifest = json.loads((result/'summary.json').read_text())
    with wave.open(str(result/'reference.wav'), 'rb') as reader:
        assert reader.readframes(reader.getnframes()) == train_pcm
    assert manifest['usable_samples'] == {'train':RATE, 'listening':RATE}
    assert manifest['assistant_voice_permission_sha256'] == header['permission_sha256']
    assert manifest['assistant_voice_reference_sha256'] == sha256((result/'reference.wav').read_bytes()).hexdigest()
    set_index(header, train, dict(listening, start_sample=RATE-4))
    with pytest.raises(ValueError, match='overlap'):
        prepare_reference(index, tmp_path, permission, tmp_path/'overlap', duration_seconds=(1, 2))
    set_index(dict(header, reference_take='held'), train, listening)
    with pytest.raises(ValueError, match='TRAIN recording'):
        prepare_reference(index, tmp_path, permission, tmp_path/'held', duration_seconds=(1, 2))
    permission.write_text('Changed fixture file.')
    with pytest.raises(ValueError, match='permission record'):
        prepare_reference(index, tmp_path, permission, tmp_path/'wrong-permission', duration_seconds=(1, 2))


def test_synthetic_reference_matches_approved_voice_and_exact_waveform(tmp_path):
    import json
    import wave
    import pytest

    from duplex_v2.curriculum_voice import synthetic_reference_voice
    from duplex_v2.retention import file_hash

    reference, receipt, manifest = (tmp_path / name for name in ('voice.wav', 'render.json', 'sources.json'))
    with wave.open(str(reference), 'wb') as audio:
        audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\0\0' * 240000)
    source = dict(id='charlotte', provider='elevenlabs', model='model', voice='approved-id',
                  permission_sha256='b'*64, settings_sha256='a'*64)
    manifest.write_text(json.dumps(dict(schema='duplex-v2-synthetic-assistant-sources-v1', sources=[source])))
    proof = dict(provider='elevenlabs', model='model', voice_id='approved-id', submitted_script='Hello.',
                 wav_sha256=file_hash(reference), full_scale_samples=0)
    receipt.write_text(json.dumps(proof))
    assert synthetic_reference_voice(reference, receipt, manifest) == dict(
        assistant_voice_reference_sha256=proof['wav_sha256'],
        assistant_voice_permission_sha256=source['permission_sha256'], reference_transcript='Hello.')
    receipt.write_text(json.dumps(dict(proof, voice_id='different-id')))
    with pytest.raises(ValueError, match='approved voice'):
        synthetic_reference_voice(reference, receipt, manifest)
    receipt.write_text(json.dumps(proof))
    with reference.open('ab') as audio:
        audio.write(b'x')
    with pytest.raises(ValueError, match='render receipt'):
        synthetic_reference_voice(reference, receipt, manifest)


def test_curriculum_assistant_render_resumes_with_the_same_studio_reference(tmp_path, monkeypatch):
    from contextlib import contextmanager

    import pytest
    pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    pytest.importorskip('num2words')
    from duplex_v2 import gate_b_audit
    from duplex_v2.curriculum_voice import combine_voice_clips, render_assistant
    from duplex_v2.gate_b_audio import RATE, spoken_turn, write_rows

    plan, studio, output = (tmp_path / name for name in ('plan', 'studio', 'output'))
    plan.mkdir()
    studio.mkdir()
    reference = studio / 'reference.wav'
    reference.write_bytes(b'studio fixture')
    (studio/'summary.json').write_text(json.dumps(dict(schema='duplex-v2-studio-reference-v1', speaker_id='fixture',
        assistant_voice_reference_sha256=sha256(reference.read_bytes()).hexdigest(),
        assistant_voice_permission_sha256='b'*64, reference_transcript='A studio fixture.')))
    requests = [spoken_turn(dict(role=role, text=text)) for role,text in
                [('assistant','First answer.'), ('user','A question.'), ('assistant','Second answer.')]]
    roster = plan / 'speech_requests.jsonl'
    write_rows(roster, requests)
    (plan/'summary.json').write_text(json.dumps(dict(requires_exact_ami_timing=True, speech_clips=len(requests),
                                                   speech_requests_sha256=sha256(roster.read_bytes()).hexdigest())))
    calls = []
    failed = True

    class FixtureSpeaker:
        async def frames(self, text):
            calls.append(text)
            if failed and text == 'Second answer.':
                raise OSError('Fixture interruption')
            yield struct.pack('<f', 0.25) * 2400

    @contextmanager
    def open_speaker(path, voice):
        assert path == reference and voice['reference_transcript'] == 'A studio fixture.'
        yield FixtureSpeaker()

    pin = ('Qwen/fixture', 'dev')
    with pytest.raises(OSError, match='interruption'):
        render_assistant(plan, studio, output, pin, open_speaker, concurrency=1)
    first = output / f"{requests[0]['clip_id']}.wav"
    saved = first.read_bytes()
    failed = False
    complete = render_assistant(plan, studio, output, pin, open_speaker, concurrency=1)
    assert complete['assistant_clips'] == 2 and first.read_bytes() == saved
    assert calls == ['First answer.', 'Second answer.', 'Second answer.']
    with pytest.raises(ValueError, match='different text, voice or model pins'):
        render_assistant(plan, studio, output, ('Qwen/fixture', 'other'), open_speaker)
    sharded = tmp_path/'assistant-sharded'
    calls.clear()
    failed = True
    rank0 = render_assistant(plan, studio, sharded, pin, open_speaker, shard=(0, 2))
    assert rank0['shard_rank'] == 0 and not rank0['all_shards_complete']
    with pytest.raises(OSError, match='interruption'):
        render_assistant(plan, studio, sharded, pin, open_speaker, shard=(1, 2))
    assert not (sharded/'summary.json').exists()
    assert (sharded/first.name).read_bytes() == saved
    failed = False
    assert render_assistant(plan, studio, sharded, pin, open_speaker, shard=(1, 2))['assistant_clips'] == 2
    assert render_assistant(plan, studio, sharded, pin, open_speaker, shard=(0, 2))['assistant_clips'] == 2
    assert calls == ['First answer.', 'Second answer.', 'Second answer.']
    assert {clip.name: clip.read_bytes() for clip in sharded.glob('*.wav')} == {
        clip.name: clip.read_bytes() for clip in output.glob('*.wav')}
    user = tmp_path / 'user'
    user.mkdir()
    user_key = requests[1]['clip_id']
    user_wav = user / f'{user_key}.wav'
    with wave.open(str(user_wav), 'wb') as writer:
        writer.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        writer.writeframes(struct.pack('<h', 2000) * 2400)
    info = dict(clip_id=user_key, samples=2400, wav_sha256=sha256(user_wav.read_bytes()).hexdigest(),
                peak=.06104, missing_phonemes=[])
    index = user/'clips.jsonl'
    write_rows(index, [info])
    (user/'provenance.json').write_text(json.dumps(dict(speech_requests_sha256=sha256(roster.read_bytes()).hexdigest(),
        voice_by_role={'user':'fixture-user'}, revision='user-v1', closed_api_requests=0,
        upstream_discloses_closed_provider_audio=True)))
    merged = tmp_path / 'merged'
    combine_voice_clips(plan, sharded, user, merged)
    receipts = [json.loads(line) for line in (merged/'clips.jsonl').read_text().splitlines()]
    assert [row['clip_id'] for row in receipts] == [row['clip_id'] for row in requests]
    assert receipts[1]['peak'] == info['peak'] != 2000 / 32768
    assert (merged/user_wav.name).samefile(user_wav)
    merged_voice = json.loads((merged/'provenance.json').read_text())
    assert merged_voice['user_renderer_upstream_closed_audio'] is True
    assert merged_voice['assistant_voice_permission_sha256'] == 'b'*64
    manifest = tmp_path/'synthetic-voices.json'
    manifest.write_text(json.dumps(dict(schema='duplex-v2-synthetic-assistant-sources-v1', sources=[
        dict(id='halo', provider='gpt-live', model='gpt-live-1.1', voice='halo',
             settings_sha256='c'*64, permission_sha256='d'*64)])))
    manifest_sha = sha256(manifest.read_bytes()).hexdigest()
    assistant_provenance = sharded/'provenance.json'
    assistant_info = json.loads(assistant_provenance.read_bytes())
    assistant_info['synthetic_assistant_sources_sha256'] = manifest_sha
    assistant_provenance.write_text(json.dumps(assistant_info))
    (sharded/'summary.json').write_text(json.dumps(dict(assistant_clips=2,
        requests_sha256=sha256(roster.read_bytes()).hexdigest(),
        provenance_sha256=sha256(assistant_provenance.read_bytes()).hexdigest(), closed_api_requests=2)))
    for row in (requests[0], requests[2]):
        receipt = sharded/'receipts'/f"{row['clip_id']}.json"
        receipt.write_text(json.dumps(dict(json.loads(receipt.read_bytes()), synthetic_source_id='halo')))
    synthetic_merged = tmp_path/'synthetic-merged'
    combine_voice_clips(plan, sharded, user, synthetic_merged, synthetic_manifest=manifest)
    combined = json.loads((synthetic_merged/'provenance.json').read_bytes())
    assert combined['synthetic_assistant_sources_sha256'] == manifest_sha
    assert combined['closed_api_requests'] == 2
    merged_clips = [json.loads(line) for line in (synthetic_merged/'clips.jsonl').read_bytes().splitlines()]
    assert [clip.get('synthetic_source_id') for clip in merged_clips] == ['halo', None, 'halo']
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_bytes()), synthetic_source_id='qwen')))
    with pytest.raises(ValueError, match='unapproved synthetic source'):
        combine_voice_clips(plan, sharded, user, tmp_path/'unapproved', synthetic_manifest=manifest)
    responses = iter(['First answer.', 'Wrong spoken wording.', 'Second answer.'])

    def recognize(pcm, **options):
        assert pcm['sampling_rate'] == 16000 and options['return_timestamps'] == 'word'
        text = next(responses)
        chunks = [dict(text=word, timestamp=(index*.02, (index+1)*.02)) for index,word in enumerate(text.split())]
        return dict(text=text, chunks=chunks)

    snapshot = tmp_path / 'models--openai--whisper-large-v3-turbo' / 'snapshots' / 'fixture'
    snapshot.mkdir(parents=True)
    monkeypatch.setattr(gate_b_audit, 'whisper_recognizer', lambda path: recognize)
    speech_pin = dict(requests_sha256=sha256(roster.read_bytes()).hexdigest(), asr_revision=snapshot.name)
    reviewed = tmp_path/'audit'
    gate_b_audit.audit(roster, merged, snapshot, reviewed, speech_pin, curriculum=True)
    quality = [json.loads(line) for line in (reviewed/'quality.jsonl').read_text().splitlines()]
    assert [row['passed'] for row in quality] == [True, False, True]
    audit_summary = json.loads((reviewed/'summary.json').read_text())
    assert audit_summary['quality_sha256'] == sha256((reviewed/'quality.jsonl').read_bytes()).hexdigest()
    assert audit_summary['rendered_sha256'] == merged_voice['clip_catalog_sha256']
    early = tmp_path/'user-only-catalog'
    early.mkdir()
    early_requests = early/'requests.jsonl'
    write_rows(early_requests, [requests[1]])
    write_rows(early/'clips.jsonl', [dict(info, **requests[1])])
    early_pin = dict(speech_pin, requests_sha256=sha256(early_requests.read_bytes()).hexdigest())
    (early/'provenance.json').write_text(json.dumps(dict(speech_requests_sha256=early_pin['requests_sha256'],
        clip_catalog_sha256=sha256((early/'clips.jsonl').read_bytes()).hexdigest())))
    (early/user_wav.name).hardlink_to(user_wav)
    cache = tmp_path/'cache-review'
    early_shards = tmp_path/'user-only-shards'
    responses = iter(['Wrong spoken wording.'])
    gate_b_audit.audit_curriculum_shard(early_requests, early, snapshot, early_shards, early_pin, 0, 1)
    gate_b_audit.merge_word_audit([requests[1]], early_pin['requests_sha256'], early, early_shards,
                                 cache, 1, snapshot.name)
    responses = iter(['First answer.', 'Second answer.'])
    partly_reused = tmp_path/'partly-reused-audit'
    gate_b_audit.audit(roster, merged, snapshot, partly_reused, speech_pin, curriculum=True, reuse=cache)
    assert (partly_reused/'quality.jsonl').read_bytes() == (reviewed/'quality.jsonl').read_bytes()
    assert json.loads((partly_reused/'summary.json').read_bytes())['reused_clips'] == 1
    (cache/'quality.jsonl').write_text('changed')
    with pytest.raises(ValueError, match='intact merged receipt'):
        gate_b_audit.audit(roster, merged, snapshot, tmp_path/'tampered-review', speech_pin,
                           curriculum=True, reuse=cache)
    responses = iter(['First answer.', 'Second answer.', 'Wrong spoken wording.'])
    shards = tmp_path/'audit-shards'
    merged_audit = tmp_path/'merged-audit'
    gate_b_audit.audit_curriculum_shard(roster, merged, snapshot, shards, speech_pin, 0, 2)
    with pytest.raises(ValueError, match='Missing completed speech audit shard'):
        gate_b_audit.merge_curriculum_audit(plan, merged, shards, merged_audit, 2, snapshot.name)
    assert not merged_audit.exists()
    gate_b_audit.audit_curriculum_shard(roster, merged, snapshot, shards, speech_pin, 1, 2)
    gate_b_audit.merge_curriculum_audit(plan, merged, shards, merged_audit, 2, snapshot.name)
    assert (merged_audit/'quality.jsonl').read_bytes() == (reviewed/'quality.jsonl').read_bytes()
    with pytest.raises(FileExistsError):
        gate_b_audit.audit_curriculum_shard(roster, merged, snapshot, shards, speech_pin, 0, 2)
    index.write_text(json.dumps(dict(info, samples=2399)) + '\n')
    rejected = tmp_path/'rejected'
    with pytest.raises(ValueError, match='audio differs from the clip receipt'):
        combine_voice_clips(plan, output, user, rejected)
    assert not rejected.exists()


def test_elevenlabs_batch_verifies_review_before_render_and_resumes(tmp_path, monkeypatch):
    import pytest
    from duplex_v2 import elevenlabs_corpus as batch
    from duplex_v2.gate_b_audio import spoken_turn, write_rows
    from duplex_v2.retention import file_hash

    reviewed, plan = tmp_path/'reviewed', tmp_path/'plan'
    reviewed.mkdir()
    plan.mkdir()
    output = tmp_path/'render'
    turns = [dict(role='user', text='Can you check?'), dict(role='assistant', text='Of course.'),
             dict(role='assistant', text='The answer is three.')]
    write_rows(reviewed/'scenes.jsonl', [dict(id='fixture', turns=turns)])
    rows = list(map(spoken_turn, turns))
    write_rows(plan/'speech_requests.jsonl', rows)
    (plan/'summary.json').write_text(json.dumps(dict(requires_exact_ami_timing=True,
        speech_clips=len(rows), speech_requests_sha256=file_hash(plan/'speech_requests.jsonl'))))
    summary = dict(episodes=1, training_admitted=False, scenes_sha256=file_hash(reviewed/'scenes.jsonl'),
                   original_merge_sha256='a'*64, qualitative_merge_sha256='b'*64)
    (reviewed/'summary.json').write_text(json.dumps(summary))
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(schema='duplex-v2-synthetic-assistant-sources-v1', sources=[
        dict(id='charlotte', provider='elevenlabs', model=batch.ELEVEN_MODEL, voice=batch.VOICES['charlotte'],
             settings_sha256=batch.SETTINGS_SHA, permission_sha256='c'*64)])))
    calls = []
    interrupted = True

    def fetch(text, voice_id, key):
        assert voice_id == batch.VOICES['charlotte'] and key == 'fixture'
        calls.append(text)
        if interrupted and text == turns[2]['text']:
            raise OSError('fixture interruption')
        return struct.pack('<h', 3200) * 2400

    monkeypatch.setattr(batch, 'load_key', lambda *_: 'fixture')
    args = reviewed, plan, manifest, 'charlotte', output
    with pytest.raises(ValueError, match='Both reviewed merges'):
        batch.render(*args, workers=1, fetch_pcm=fetch)
    assert calls == [] and not output.exists()
    (reviewed/'summary.json').write_text(json.dumps(dict(summary, human_ratings_sha256='d'*64)))
    with pytest.raises(OSError, match='fixture interruption'):
        batch.render(*args, workers=1, fetch_pcm=fetch)
    assert not (output/'summary.json').exists()
    interrupted = False
    result = batch.render(*args, workers=1, fetch_pcm=fetch)
    assert result['assistant_clips'] == 2 and result['training_admitted'] is False
    assert calls == [turns[1]['text'], turns[2]['text'], turns[2]['text']]
    rows[2] = spoken_turn(dict(role='assistant', text='Wrong answer.'))
    (plan/'speech_requests.jsonl').unlink()
    write_rows(plan/'speech_requests.jsonl', rows)
    (plan/'summary.json').write_text(json.dumps(dict(requires_exact_ami_timing=True,
        speech_clips=len(rows), speech_requests_sha256=file_hash(plan/'speech_requests.jsonl'))))
    with pytest.raises(ValueError, match='Speech requests differ from the reviewed scenes'):
        batch.render(*args, workers=1, fetch_pcm=fetch)
    assert len(calls) == 3


def test_qwen_text_targets_keep_receipts_outside_assistant_targets(tmp_path):
    from copy import deepcopy
    from random import Random

    import pytest
    from duplex_v2.gate_b_scenes import delegation
    from duplex_v2.sft_data import export_text_targets, projection_contract, project_scene

    system, tools = projection_contract()
    assert {tool['function']['name'] for tool in tools} == {'lookup_record', 'replace_lookup', 'cancel_lookup'}
    scenes = [dict(delegation(index, Random(7)), id=f'd{index}', category='delegation') for index in range(5)]
    ordinary, redirected, cancelled, unavailable, pending = [project_scene(scene, system)['messages']
                                                               for scene in scenes]
    assert [message['role'] for message in pending] == [
        'system', 'user', 'assistant', 'user', 'assistant', 'tool', 'assistant']
    assert ordinary[2]['content'] == '' and ordinary[2]['tool_calls'][0]['function']['name'] == 'lookup_record'
    receipt = json.loads(redirected[-2]['content'])
    assert receipt['status'] == 'verified' and receipt['value'] == redirected[-1]['content']
    assert [key for key in receipt] == ['field', 'project', 'status', 'value']
    assert json.loads(cancelled[-1]['content']) == {'status': 'cancelled'}
    lookup_call = cancelled[2]['tool_calls'][0]['function']
    cancel_call = cancelled[-2]['tool_calls'][0]['function']
    assert cancel_call == dict(name='cancel_lookup', arguments=lookup_call['arguments'])
    assert json.loads(unavailable[-2]['content'])['status'] == 'unavailable'

    wrong_readout = deepcopy(scenes[1])
    wrong_readout['turns'][-1]['task_id'] = 'original'
    with pytest.raises(ValueError, match='matching current receipt'):
        project_scene(wrong_readout, system)
    bogus_receipt = deepcopy(scenes[0])
    bogus_receipt['turns'][-2]['receipt']['value'] = 'unverified value'
    with pytest.raises(ValueError, match='verified record'):
        project_scene(bogus_receipt, system)
    broken_redirect = deepcopy(scenes[1])
    broken_redirect['turns'][-2]['receipt']['cancellation']['receipts'] = []
    with pytest.raises(ValueError, match='did not retire'):
        project_scene(broken_redirect, system)

    # A correct record value and matching task ID still cannot satisfy a cancelled lookup.
    stale_after_cancel = deepcopy(scenes[2])
    old_call = stale_after_cancel['turns'][1]['call']
    value = stale_after_cancel['records'][old_call['project']][old_call['field']]
    stale_after_cancel['turns'][-1]['receipt'] = dict(old_call, executed=True, value=value)
    stale_after_cancel['turns'].append(dict(role='assistant', action='readout', text=value,
                                          task_id=old_call['task_id'], revision=old_call['revision']))
    with pytest.raises(ValueError, match='contradicts the pending cancellation'):
        project_scene(stale_after_cancel, system)
    unexplained_cancel = deepcopy(scenes[2])
    unexplained_cancel['turns'].pop(-2)
    with pytest.raises(ValueError, match='contradicts the pending cancellation'):
        project_scene(unexplained_cancel, system)
    duplicate_cancel = deepcopy(scenes[2])
    duplicate_cancel['turns'].insert(-1, deepcopy(duplicate_cancel['turns'][-2]))
    with pytest.raises(ValueError, match='Unexpected register action'):
        project_scene(duplicate_cancel, system)
    duplicate_redirect = deepcopy(scenes[1])
    duplicate_redirect['turns'][-3]['call'].update(project=duplicate_redirect['turns'][1]['call']['project'])
    with pytest.raises(ValueError, match='different lookup'):
        project_scene(duplicate_redirect, system)

    (tmp_path / 'summary.json').write_text(json.dumps(dict(truth_sha256='draft', episodes=5, training_admitted=False)))
    out = tmp_path / 'targets'
    with pytest.raises(ValueError, match='composed, reviewed'):
        export_text_targets(tmp_path, None, out, 'draft', 5, {}, None)
    assert not out.exists()


def test_reviewed_replay_mix_drops_shared_prompts_and_recounts_targets(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    from duplex_v2 import retention, sft_data, sft_train
    from duplex_v2.gate_b_audio import write_rows

    model_pin = ('Qwen/fixture', 'rev')
    settings = dict(sources={'oasst1': {}, 'gsm8k': {}}, target_share=0.4, count_context_limit=96)
    monkeypatch.setattr(retention, 'pinned_tokenizer', lambda *_: (SimpleNamespace(all_special_tokens=[]), {}))

    def token_counts(tokenizer, rows, *, tools=None):
        for example in rows:
            yield example, 24, {'ordinary': 3, 'clarification': 6, 'different': 6}[example['id']]

    monkeypatch.setattr(retention, 'masked_counts', token_counts)
    targets = tmp_path / 'targets'
    targets.mkdir()
    target_rows = [
        dict(id='ordinary', category='qa', messages=[dict(role='user', content='Shared prompt.')]),
        dict(id='clarification', category='clarify', messages=[dict(role='user', content='Only in curriculum.')]),
    ]
    write_rows(targets / 'targets.jsonl', target_rows)
    schema = targets / 'tools.json'
    schema.write_text('[]')
    target_receipt = dict(model=model_pin[0], revision=model_pin[1], tokenizer_files={}, truth_sha256='test',
        training_admitted=False, tools_sha256=retention.file_hash(schema), scenes_sha256='synthetic-scenes',
        targets_sha256=retention.file_hash(targets / 'targets.jsonl'), assistant_loss_tokens=9,
        by_category={'qa': dict(episodes=1, context_tokens=24, assistant_loss_tokens=3),
                     'clarify': dict(episodes=1, context_tokens=24, assistant_loss_tokens=6)})
    (targets / 'summary.json').write_text(json.dumps(target_receipt))

    replay = tmp_path / 'replay'
    replay.mkdir()
    write_rows(replay / 'text-replay.jsonl', [
        dict(id='overlap', source='oasst1', turns=[dict(role='user', text='Shared prompt!'),
                                                   dict(role='assistant', text='Example.')]),
        dict(id='different', source='gsm8k', turns=[dict(role='user', text='Replay only.'),
                                                    dict(role='assistant', text='Another example.')]),
    ])
    (replay / 'summary.json').write_text(json.dumps(dict(sources=settings['sources'], admitted={'oasst1':1, 'gsm8k':1},
        text_replay_sha256=retention.file_hash(replay / 'text-replay.jsonl'))))
    report, index = tmp_path / 'report.json', tmp_path / 'index.jsonl'
    pins = (targets, 'test', 2)
    retention.count_replay_tokens(replay, None, report, settings, model_pin,
                                  replay_index=index, reviewed_targets=pins)
    mix = json.loads(report.read_bytes())
    assert mix['projected_replay_share'] == 0.4
    assert mix['category_loss_weight'] == {'qa':1.5, 'clarify':0.75}
    assert mix['by_source']['oasst1'] == {'curriculum_prompt_overlap':1}
    assert json.loads(index.read_text())['id'] == 'different'
    monkeypatch.setattr(sft_data, 'pinned_tokenizer', retention.pinned_tokenizer)

    def encoded(tokenizer, rows, *, tools=None):
        for example, context, loss in token_counts(tokenizer, rows, tools=tools):
            yield example, list(range(context)), list(range(context - loss, context))

    monkeypatch.setattr(sft_data, 'masked_examples', encoded)
    compiled = tmp_path / 'compiled'
    sft_data.compile_text_examples(targets, replay, report, index, None, compiled, settings, model_pin)
    examples = [json.loads(line) for line in (compiled/'examples.jsonl').read_text().splitlines()]
    assert [row['id'] for row in examples] == ['ordinary', 'clarification', 'different']
    assert [row['pool'] for row in examples] == ['curriculum', 'curriculum', 'replay']
    assert [row['assistant_positions'] for row in examples] == [list(range(21, 24)), list(range(18, 24)), list(range(18, 24))]
    compiled_summary = json.loads((compiled/'summary.json').read_bytes())
    assert compiled_summary['training_admitted'] is False
    assert compiled_summary['examples_sha256'] == retention.file_hash(compiled/'examples.jsonl')
    schedule = dict(world_sizes=[2], examples_per_microbatch=1, microbatches_per_update=2,
                    length_bucket_updates=2, seed=17)
    batches = tmp_path / 'batches'
    sft_data.plan_batches(compiled, batches, 2, 0, schedule)
    update = json.loads((batches/'updates.jsonl').read_bytes())
    assert all(len(rank) == 2 for rank in update['rank_microbatches'])
    assert sorted(identity for rank in update['rank_microbatches'] for micro in rank for identity in micro) == [
        'clarification', 'different', 'ordinary']
    assert sum(not micro for rank in update['rank_microbatches'] for micro in rank) == 1
    assert update['loss_weight'] == 15.0
    repeat = tmp_path / 'batches-repeat'
    sft_data.plan_batches(compiled, repeat, 2, 0, schedule)
    assert (batches/'updates.jsonl').read_bytes() == (repeat/'updates.jsonl').read_bytes()
    rows, updates, weights = sft_train.epoch_inputs(compiled, batches, 2, model_pin)
    assert rows.keys() == {'ordinary', 'clarification', 'different'} and updates == [update]
    counts = sft_train.update_token_counts(update, rows)
    assert counts == dict(input_tokens=72, assistant_target_tokens=15, tensor_tokens=74, causal_pairs=900)
    assert sft_train.dense_training_flops(counts, 200, 48, 16) == 263520
    unequal = dict(rows, ordinary=dict(rows['ordinary'], input_ids=list(range(30))))
    padded = dict(rank_microbatches=[[['ordinary', 'clarification']], [['different']]])
    assert sft_train.update_token_counts(padded, unequal) == dict(
        input_tokens=78, assistant_target_tokens=15, tensor_tokens=84, causal_pairs=1065)
    budget = dict(schedule, examples_per_microbatch=2, microbatches_per_update=1,
                  max_padded_tokens_per_microbatch=30)
    budget_plan = tmp_path / 'batches-budget'
    sft_data.plan_batches(compiled, budget_plan, 2, 0, budget)
    assert sft_train.epoch_inputs(compiled, budget_plan, 2, model_pin)[1] == updates
    tighter_budget = dict(budget, max_padded_tokens_per_microbatch=23)
    with pytest.raises(ValueError, match='exceeds the microbatch token limit'):
        sft_data.plan_batches(compiled, tmp_path / 'too-small', 2, 0, tighter_budget)
    assert not (tmp_path / 'too-small').exists()
    assert weights == mix['category_loss_weight']
    with pytest.raises(ValueError, match='admitted corpus and selected S1'):
        sft_train.validate_training_admission(compiled, compiled/'summary.json', model_pin)
    approval = tmp_path / 'fixture-admission.json'
    approval.write_text(json.dumps(dict(schema='duplex-v2-training-admission-v1', training_admitted=True, selected_s1=model_pin,
       compiled_receipt_sha256=retention.file_hash(compiled/'summary.json'))))
    sft_train.validate_training_admission(compiled, approval, model_pin)
    with pytest.raises(ValueError, match='selected S1'):
        sft_train.validate_training_admission(compiled, approval, ('different', 'rev'))
    aligned, assembled = tmp_path/'aligned', tmp_path/'assembled'
    aligned.mkdir()
    assembled.mkdir()
    studio = tmp_path/'studio-reference'
    studio.mkdir()
    reference_wav = studio/'reference.wav'
    reference_wav.write_bytes(b'fixture reference')
    reference = dict(assistant_voice_reference_sha256=retention.file_hash(reference_wav),
                     assistant_voice_permission_sha256='b'*64)
    (studio/'summary.json').write_text(json.dumps(dict(reference, schema='duplex-v2-studio-reference-v1')))
    provenance = assembled/'speech_provenance.json'
    provenance.write_text(json.dumps(reference))
    voice_sha = retention.file_hash(provenance)
    audio_rows = [dict(id=row['id'], wav=f"{row['id']}.wav", wav_sha256='c'*64, samples=1200,
                       segments=[dict(role='user', turn=0, start_sample=0, end_sample=300),
                                 dict(role='assistant', turn=1, start_sample=400, end_sample=700),
                                 dict(role='user', turn=2, start_sample=800, end_sample=1100)])
                  for row in target_rows]
    write_rows(assembled/'audio.jsonl', audio_rows)
    audio_sha = retention.file_hash(assembled/'audio.jsonl')
    (assembled/'summary.json').write_text(json.dumps(dict(requires_exact_ami_timing=True,
        source_scenes_sha256='synthetic-scenes', audio_sha256=audio_sha, speech_provenance_sha256=voice_sha)))
    native = aligned/'native-input.jsonl'
    native_rows = [dict(id=row['id'], wav=row['wav'], wav_sha256=row['wav_sha256'], samples=row['samples'],
                        fold='TRAIN', words={
                            'user': [dict(text='u', turn=0, start_sample=5, end_sample=100),
                                     dict(text='second', turn=2, start_sample=820, end_sample=1000)],
                            'assistant': [dict(text='a', turn=1, start_sample=410, end_sample=550)]})
                   for row in audio_rows]
    write_rows(native, native_rows)
    exclusion = aligned/'rejected.jsonl'
    exclusion.write_text('')
    alignment_file = aligned/'summary.json'
    alignment = dict(plan_sha256='synthetic-scenes', audio_sha256=audio_sha, speech_provenance_sha256=voice_sha,
        scenes=2, covered=2, all_word_clocks_present=True, native_input_sha256=retention.file_hash(native),
        rejected_sha256=retention.file_hash(exclusion))
    alignment_file.write_text(json.dumps(alignment))
    decision = tmp_path/'fixture-decision.json'
    comparison = tmp_path/'gate-comparison.md'
    comparison.write_text('Frozen comparison fixture.\n')
    decision.write_text(json.dumps(dict(reference, selected_s1=model_pin,
                                       gate_comparison_sha256=retention.file_hash(comparison))))
    real_fixture = tmp_path/'fixture-admitted.json'
    sft_data.admit_examples(compiled, targets, report, aligned, assembled, decision, studio, real_fixture, model_pin, 2,
                            gate_comparison=comparison)
    assert json.loads(real_fixture.read_bytes())['gate_comparison_sha256'] == retention.file_hash(comparison)
    sft_train.validate_training_admission(compiled, real_fixture, model_pin)
    text_receipt = tmp_path/'text-only-admission.json'
    sft_data.admit_examples(compiled, targets, report, None, None, decision, None, text_receipt,
                            model_pin, 2, gate_comparison=comparison, text_only=True)
    text_admission = json.loads(text_receipt.read_bytes())
    assert text_admission['modality'] == 'text'
    assert 'alignment_receipt_sha256' not in text_admission
    assert 'speech_provenance_sha256' not in text_admission
    sft_train.validate_training_admission(compiled, text_receipt, model_pin)
    synthetic = tmp_path/'synthetic-sources.json'
    synthetic.write_text(json.dumps(dict(schema='duplex-v2-synthetic-assistant-sources-v1', sources=[
        dict(id='halo', provider='gpt-live', model='gpt-live-1.1', voice='halo',
             settings_sha256='d'*64, permission_sha256='e'*64)])))
    synthetic_sha = retention.file_hash(synthetic)
    synthetic_assembled, synthetic_aligned = tmp_path/'synthetic-assembled', tmp_path/'synthetic-aligned'
    synthetic_assembled.mkdir()
    synthetic_aligned.mkdir()
    catalog = []
    synthetic_audio_rows = []
    for row in audio_rows:
        segments = []
        for segment in row['segments']:
            clip_id = f"{row['id']}-{segment['turn']}"
            role = segment['role']
            clip = dict(clip_id=clip_id, role=role, spoken_text=clip_id, wav_sha256='a'*64)
            if role == 'assistant':
                clip['synthetic_source_id'] = 'halo'
            catalog.append(clip)
            segments.append(dict(segment, clip_id=clip_id, spoken_text=clip_id, source_wav_sha256='a'*64))
        synthetic_audio_rows.append(dict(row, segments=segments))
    write_rows(synthetic_assembled/'audio.jsonl', synthetic_audio_rows)
    write_rows(synthetic_assembled/'clips.jsonl', catalog)
    (synthetic_assembled/'speech_provenance.json').write_text(json.dumps(dict(
        synthetic_assistant_sources_sha256=synthetic_sha,
        clip_catalog_sha256=retention.file_hash(synthetic_assembled/'clips.jsonl'))))
    synthetic_audio_sha = retention.file_hash(synthetic_assembled/'audio.jsonl')
    synthetic_provenance_sha = retention.file_hash(synthetic_assembled/'speech_provenance.json')
    (synthetic_assembled/'summary.json').write_text(json.dumps(dict(requires_exact_ami_timing=True,
        source_scenes_sha256='synthetic-scenes', audio_sha256=synthetic_audio_sha,
        speech_provenance_sha256=synthetic_provenance_sha)))
    (synthetic_aligned/'summary.json').write_text(json.dumps(dict(alignment,
        audio_sha256=synthetic_audio_sha, speech_provenance_sha256=synthetic_provenance_sha)))
    for filename in ('native-input.jsonl', 'rejected.jsonl'):
        (synthetic_aligned/filename).write_bytes((aligned/filename).read_bytes())
    synthetic_decision = tmp_path/'synthetic-selection.json'
    synthetic_decision.write_text(json.dumps(dict(json.loads(decision.read_bytes()),
                                                  synthetic_assistant_sources_sha256=synthetic_sha)))
    synthetic_receipt = tmp_path/'synthetic-admitted.json'
    sft_data.admit_examples(compiled, targets, report, synthetic_aligned, synthetic_assembled,
                            synthetic_decision, None, synthetic_receipt, model_pin, 2,
                            gate_comparison=comparison, synthetic_manifest=synthetic)
    assert json.loads(synthetic_receipt.read_bytes())['synthetic_assistant_sources_sha256'] == synthetic_sha
    sft_train.validate_training_admission(compiled, synthetic_receipt, model_pin)
    synthetic.write_text(synthetic.read_text() + '\n')
    with pytest.raises(ValueError, match='selected synthetic source manifest'):
        sft_data.admit_examples(compiled, targets, report, synthetic_aligned, synthetic_assembled,
                                synthetic_decision, None, tmp_path/'changed-manifest.json', model_pin, 2,
                                gate_comparison=comparison, synthetic_manifest=synthetic)
    wrong_comparison = tmp_path/'other-gate-comparison.md'
    wrong_comparison.write_text('Different gate evidence.\n')
    with pytest.raises(ValueError, match='sealed gate comparison'):
        sft_data.admit_examples(compiled, targets, report, aligned, assembled, decision, studio,
                                tmp_path/'wrong-comparison.json', model_pin, 2, gate_comparison=wrong_comparison)
    wrong_waveform = dict(native_rows[0], wav_sha256='d'*64)
    user_only_first_turn = dict(native_rows[0], words=dict(native_rows[0]['words'],
                                                          user=native_rows[0]['words']['user'][:1]))
    wrong_clock = dict(native_rows[0], words=dict(native_rows[0]['words'], assistant=[
        dict(text='a', turn=1, start_sample=390, end_sample=550)]))
    for invalid, reason in ((wrong_waveform, 'assembled TRAIN waveform'),
                            (user_only_first_turn, 'missing a speech turn'),
                            (wrong_clock, 'assembled speech segment')):
        native.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in [invalid, *native_rows[1:]]))
        alignment_file.write_text(json.dumps(dict(alignment, native_input_sha256=retention.file_hash(native))))
        reject = tmp_path/'mismatched-evidence.json'
        with pytest.raises(ValueError, match=reason):
            sft_data.admit_examples(compiled, targets, report, aligned, assembled, decision, studio, reject, model_pin, 2,
                                    gate_comparison=comparison)
        assert not reject.exists()
    native.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in native_rows))
    alignment_file.write_text(json.dumps(dict(alignment, covered=1)))
    reject = tmp_path/'missing-alignment.json'
    with pytest.raises(ValueError, match='verified speech and exact AMI timing'):
        sft_data.admit_examples(compiled, targets, report, aligned, assembled, decision, studio, reject, model_pin, 2,
                                gate_comparison=comparison)
    assert not reject.exists()
    update['loss_weight'] += 1
    updates_path = batches / 'updates.jsonl'
    updates_path.write_text(json.dumps(update) + '\n')
    plan_receipt = batches/'summary.json'
    plan = json.loads(plan_receipt.read_bytes())
    plan['updates_sha256'] = retention.file_hash(updates_path)
    plan_receipt.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='loss denominator'):
        sft_train.epoch_inputs(compiled, batches, 2, model_pin)
    mix['selected_replay_loss_tokens'] += 1
    corrupted_mix = tmp_path / 'wrong-count.json'
    corrupted_mix.write_text(json.dumps(mix))
    rejected = tmp_path / 'bad-publish'
    with pytest.raises(ValueError, match='sealed mix'):
        sft_data.compile_text_examples(targets, replay, corrupted_mix, index, None, rejected, settings, model_pin)
    assert not rejected.exists()
    schema.write_text('[null]')
    with pytest.raises(ValueError, match='sealed schema'):
        retention.count_replay_tokens(replay, None, tmp_path / 'rejected.json', settings, model_pin, reviewed_targets=pins)


def test_curriculum_teacher_resumes_at_batch_boundary_and_quarantines_bad_slots(tmp_path):
    from contextlib import contextmanager
    import pytest
    from duplex_v2.curriculum_teacher import shard
    from duplex_v2.launch import curriculum_shard_rank

    requests = [
        dict(id=f'case-{i}', turns=[dict(turn=0, role='user', reference='Check Rowan Works 72, please.'),
                                  dict(turn=1, role='assistant', fixed=True)])
        for i in range(8)
    ]
    source = '\n'.join(map(json.dumps, requests)).encode()
    (tmp_path / 'teacher-requests.jsonl').write_bytes(source)
    settings = dict(episodes=8, shards=2, batch_size=2, concurrency=1,
                    requests_sha256=sha256(source).hexdigest(), model='fixture')
    output = tmp_path / 'wording'
    called = []

    def complete(row, turns):
        called.append(row)
        assert turns == [dict(turn=0, role='user', text='Check <v0>, please.')]
        if row == 'case-4' and called.count(row) == 1:
            raise OSError('simulated local engine disconnect')
        text = 'Could you check <v0> when you have a moment?' if row != 'case-6' else 'Could you check 18?'
        return json.dumps(dict(turns=[dict(turn=0, text=text)]))

    @contextmanager
    def teacher():
        yield complete

    with pytest.raises(OSError, match='disconnect'):
        shard(tmp_path, output, 0, settings, teacher)
    first = output / 'shard-00' / 'batch-0000.json'
    finished = first.read_bytes()
    assert 'Could you check Rowan Works 72' in finished.decode()
    called.clear()
    # Keep a record of the injected failure independently of calls in the resumed run.
    def resumed(row, turns):
        if row == 'case-4':
            called.append(row)
            return json.dumps(dict(turns=[dict(turn=0, text='Would you look at <v0>?')]))
        return complete(row, turns)

    @contextmanager
    def fresh_teacher():
        yield resumed

    recovery_rank = curriculum_shard_rank(1, 0, settings['shards'], [0])
    assert curriculum_shard_rank(2, 1, settings['shards']) == 1
    assert curriculum_shard_rank(2, 1, 8, [2, 7]) == 7
    for tasks, process, mapping in [(1, 0, None), (2, 0, [1, 1]), (1, 0, [2]), (1, 1, [0])]:
        with pytest.raises(ValueError, match='requested curriculum shard'):
            curriculum_shard_rank(tasks, process, settings['shards'], mapping)
    result = shard(tmp_path, output, recovery_rank, settings, fresh_teacher)
    assert called == ['case-4', 'case-6']
    assert first.read_bytes() == finished
    assert result['counts'] == dict(candidate=3, rejected=1)
    assert result['identity']['training_admitted'] is False

    @contextmanager
    def forbidden():
        pytest.fail('Completed shard must not reconnect to the teacher')
        yield

    assert shard(tmp_path, output, 0, settings, forbidden) == result
    first.write_bytes(finished.replace(b'72', b'18'))
    with pytest.raises(ValueError, match='batch differs from its pinned identity'):
        shard(tmp_path, output, 0, settings, forbidden)


def test_text_replay_selects_human_reviewed_threads_and_excludes_evaluation_prompts():
    from duplex_v2.retention import assemble, prompt_key

    labels = dict(name=['pii', 'spam', 'lang_mismatch', 'not_appropriate'], value=[0] * 4, count=[3] * 4)

    def message(identity, parent, role, text, tree='a', **overrides):
        return dict(dict(message_id=identity, parent_id=parent, message_tree_id=tree, role=role, text=text,
                         lang='en', deleted=False, synthetic=False, model_name=None, review_result=True,
                         tree_state='ready_for_export', review_count=3,
                         rank=0 if role == 'assistant' else None, labels=labels), **overrides)

    open_assistant = [
        message('q', None, 'prompter', 'Explain air resistance.'),
        message('a', 'q', 'assistant', 'Air pushes against an object moving through it.'),
        message('bot', 'q', 'assistant', 'Unapproved source.', synthetic=True, review_count=10),
        message('low', 'q', 'assistant', 'Lower-ranked branch.', rank=2, review_count=10),
        message('next', 'a', 'prompter', 'Why does that affect a parachute?'),
        message('final', 'next', 'assistant', 'Its wide surface increases resistance.'),
        message('held', None, 'prompter', 'An evaluation prompt?', tree='b'),
        message('held-a', 'held', 'assistant', 'Evaluation response.', tree='b'),
    ]
    arithmetic = [
        dict(question='EXPLAIN AIR RESISTANCE', answer='Does not belong in replay.\n#### 1'),
        dict(question='Two more than three?', answer='Two plus three is <<2+3=5>>5.\n#### 5'),
    ]
    examples, dropped = assemble(dict(oasst1=open_assistant, gsm8k=arithmetic),
                                 {prompt_key('An evaluation prompt')}, 6)
    assert [row['source'] for row in examples] == ['oasst1', 'gsm8k']
    assert [turn['text'] for turn in examples[0]['turns']] == [
        'Explain air resistance.', 'Air pushes against an object moving through it.',
        'Why does that affect a parachute?', 'Its wide surface increases resistance.']
    assert examples[1]['turns'][-1]['text'] == 'Two plus three is 5.\n\nAnswer: 5'
    assert dropped == dict(oasst1=1, gsm8k=1)


def test_gate_b_speech_repair_merge_retains_exact_approved_audio(tmp_path):
    import pytest
    from duplex_v2.gate_b_audio import write_rows
    from duplex_v2.gate_b_audit import merge_repairs

    plan, old, review, replacement, audition = [tmp_path / name for name in (
        'plan', 'old', 'review', 'new', 'audition')]
    for path in (plan, old, review, replacement, audition):
        path.mkdir()

    def clip(root, identity, text):
        path = root / f'{identity}.wav'
        with wave.open(str(path), 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\x00\x04' * 2400)
        return dict(clip_id=identity, role='assistant', spoken_text=text,
                    wav_sha256=sha256(path.read_bytes()).hexdigest())

    reused = clip(old, 'a' * 64, 'Verified copy.')
    rendered = clip(replacement, 'b' * 64, 'The answer is four.')
    request = {key: value for key, value in rendered.items() if key != 'wav_sha256'}
    write_rows(plan / 'reuse.jsonl', [reused])
    write_rows(plan / 'requests-repair.jsonl', [request])
    write_rows(review / 'quality.jsonl', [dict(reused, passed=True)])
    write_rows(audition / 'quality.jsonl', [dict(rendered, passed=False)])
    (replacement / 'clips.jsonl').write_text('{}\n')
    (replacement / 'provenance.json').write_text('{}\n')
    (audition / 'summary.json').write_text(json.dumps(dict(clips=1, passed=0, recognizer='fixture',
        rendered_sha256=sha256((replacement / 'clips.jsonl').read_bytes()).hexdigest())))
    pin = {field: sha256(path.read_bytes()).hexdigest() for field, path in (
        ('reuse_sha256', plan / 'reuse.jsonl'), ('requests_sha256', plan / 'requests-repair.jsonl'),
        ('review_sha256', review / 'quality.jsonl'))}
    pin['asr_revision'] = 'fixture'
    out = tmp_path / 'merged'
    merge_repairs(plan, old, review, replacement, audition, out, pin)
    assert (out / 'clips' / f'{reused["clip_id"]}.wav').samefile(old / f'{reused["clip_id"]}.wav')
    rows = [json.loads(line) for line in (out / 'audit/quality.jsonl').read_text().splitlines()]
    assert [row['passed'] for row in rows] == [True, False]
    with (replacement / f'{rendered["clip_id"]}.wav').open('ab') as audio:
        audio.write(b'changed')
    with pytest.raises(ValueError, match='waveform changed'):
        merge_repairs(plan, old, review, replacement, audition, tmp_path / 'damaged', pin)


def test_bf16_delta_round_trip_preserves_export_bytes_and_rejects_wrong_base(tmp_path, monkeypatch):
    import pytest
    from duplex_v2 import bf16_delta
    from duplex_v2.milestone import digest
    from duplex_v2.sft_train import foreground_export_identity

    monkeypatch.setattr(bf16_delta, 'BLOCK', 6)
    base = tmp_path / 'models--Qwen--fixture' / 'snapshots' / 'pin'
    base.mkdir(parents=True)
    export = tmp_path / 'standalone'
    export.mkdir()
    shard = 'model-00001-of-00001.safetensors'

    def write_shard(path, tensors):
        payload = b''
        entries = {'__metadata__': {'format': 'pt'}}
        for name, value in tensors:
            entries[name] = dict(dtype='BF16', shape=[len(value)//2],
                                 data_offsets=[len(payload), len(payload)+len(value)])
            payload += value
        data = (json.dumps(entries, indent=1) + ' ').encode()
        path.write_bytes(len(data).to_bytes(8, 'little') + data + payload)

    original = [('model.language_model.layers.0', b'ab'*20)]
    candidate = [('model.layers.0', b'ac'*20), ('lm_head.weight', b'gh'*3)]
    write_shard(base / shard, original)
    write_shard(export / shard, candidate)
    for folder, values in ((base, original), (export, candidate)):
        (folder / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={
            name: shard for name, _ in values})))
    for name in bf16_delta.METADATA - {'model.safetensors.index.json'}:
        (export / name).write_bytes(name.encode())
    model = ['Qwen/fixture', 'pin']
    files = {path.name: digest(path) for path in export.iterdir()}
    (export / bf16_delta.RECEIPT).write_text(json.dumps(dict(schema='duplex-v2-foreground-export-v1',
        identity=dict(model=model), completed_updates=359, files=files)))

    pack = tmp_path / 'pack'
    restored = tmp_path / 'restored'
    bf16_delta.convert('pack', export, base, pack, model)
    bf16_delta.convert('restore', pack, base, restored, model)
    assert foreground_export_identity(restored, model, verify_weights=True) == foreground_export_identity(export, model)
    assert {p.name: p.read_bytes() for p in restored.iterdir()} == {p.name: p.read_bytes() for p in export.iterdir()}
    write_shard(base / shard, [('model.language_model.layers.0', b'xy'*20)])
    wrong = tmp_path / 'wrong'
    with pytest.raises(ValueError, match='shard checksum changed'):
        bf16_delta.convert('restore', pack, base, wrong, model)
    assert not wrong.exists()


def test_milestone_directory_seals_only_verified_shards_and_restores_atomically(tmp_path, monkeypatch):
    from io import BytesIO
    import os
    import pytest
    from duplex_v2.milestone import (backup_directory, directory_inventory, restore_directory,
                                     ssh_backup_directory, ssh_restore_directory)

    errors = pytest.importorskip('botocore.exceptions')

    class Bucket:
        def __init__(self):
            self.objects = {}
            self.uploads = []
            self.read = []

        def head_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise errors.ClientError({'Error': {'Code': '404'}}, 'HeadObject')
            data, metadata = self.objects[Key]
            return dict(ContentLength=len(data), Metadata=metadata)

        def upload_file(self, source, bucket, key, ExtraArgs):
            from pathlib import Path

            self.objects[key] = Path(source).read_bytes(), ExtraArgs['Metadata']
            self.uploads.append(key)

        def upload_fileobj(self, source, bucket, key, ExtraArgs):
            assert not source.seekable()
            self.objects[key] = source.read(), ExtraArgs['Metadata']
            self.uploads.append(key)

        def get_object(self, *, Bucket, Key):
            self.read.append(Key)
            return {'Body': BytesIO(self.objects[Key][0])}

        def put_object(self, *, Bucket, Key, Body, ContentType):
            assert set(self.uploads) <= set(self.read)
            self.objects[Key] = Body, {}

    source = tmp_path / 'epoch 03'
    part = source / 'sharded'
    part.mkdir(parents=True)
    (part / '.metadata').write_bytes(b'dcp')
    (part / '__0_0.distcp').write_bytes(b'first')
    (part / '__1_0.distcp').write_bytes(b'second')
    (source / 'progress.json').write_text('{}')
    storage = Bucket()
    result = backup_directory(storage, 'small', 'optimizer-step', source)
    assert result['files'] == 4 and len(storage.uploads) == 4
    assert backup_directory(storage, 'small', 'optimizer-step', source) == result
    assert len(storage.uploads) == 4
    restored = tmp_path / 'readback'
    assert restore_directory(storage, 'small', result['key'], restored) == result
    assert directory_inventory(source) == directory_inventory(restored)
    with pytest.raises(FileExistsError):
        restore_directory(storage, 'small', result['key'], restored)

    tools = tmp_path / 'bin'
    tools.mkdir()
    fake_ssh = tools / 'ssh'
    fake_ssh.write_text('#!/bin/sh\nfor command do :; done\nexec /bin/sh -c "$command"\n')
    fake_ssh.chmod(0o700)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])
    relayed = Bucket()
    assert ssh_backup_directory(relayed, 'small', 'optimizer-step', source, 'fixture') == result
    assert relayed.objects == storage.objects
    restored_relay = tmp_path / 'restored relay'
    assert restore_directory(relayed, 'small', result['key'], restored_relay) == result
    assert directory_inventory(restored_relay) == directory_inventory(source)
    remote_restore = tmp_path / 'remote checkpoint'
    assert ssh_restore_directory(relayed, 'small', result['key'], remote_restore, 'fixture') == result
    assert directory_inventory(remote_restore) == directory_inventory(source)
    with pytest.raises(ValueError, match='destination failed preflight'):
        ssh_restore_directory(relayed, 'small', result['key'], remote_restore, 'fixture')
    fake_ssh.write_text('#!/bin/sh\nfor command do :; done\ncase "$command" in\n'
                        'cat\\ *) /bin/sh -c "$command"; exit 7;;\n'
                        '*) exec /bin/sh -c "$command";;\nesac\n')
    interrupted = Bucket()
    with pytest.raises(ValueError, match='SSH stream failed'):
        ssh_backup_directory(interrupted, 'small', 'optimizer-step', source, 'fixture')
    assert interrupted.uploads and not any(key.endswith('/manifest.json') for key in interrupted.objects)

    corrupt = next(key for key in storage.objects if key.endswith('__1_0.distcp'))
    storage.objects[corrupt] = b'incorr', storage.objects[corrupt][1]
    destination = tmp_path / 'corrupt'
    with pytest.raises(ValueError, match='shard readback'):
        restore_directory(storage, 'small', result['key'], destination)
    assert not destination.exists()
    with pytest.raises(ValueError, match='shard readback'):
        ssh_restore_directory(storage, 'small', result['key'], destination, 'fixture')
    assert not destination.exists()
    (source / 'external').symlink_to(restored)
    with pytest.raises(ValueError, match='regular files'):
        directory_inventory(source)


def test_ami_lexical_features_reject_future_words_and_ignore_punctuation():
    from duplex_v2.ami_endpoint import lexical_context, lexical_features

    track = [(0, 1000, 'older'), (1850, 2050, 'I'), (2060, 2600, 'am'),
             (2700, 3000, 'waiting'), (3100, 3400, 'for'), (3410, 4100, 'tomorrow')]
    ends = [word[1] for word in track]
    text = lexical_context(track, ends, release_ms=4000)
    assert text == 'I am waiting for'
    assert lexical_features(text) == lexical_features('I am waiting for,')
    assert lexical_features(text)[:3] == [4, 1, 0]
    assert sum(lexical_features(text)[3:]) == 3


def test_ami_matched_endpoint_uses_one_window_and_no_future_words(tmp_path):
    from zipfile import ZipFile
    from duplex_v2.ami_endpoint import lexical_features, matched_endpoint_cohorts

    annotation = tmp_path / 'fixture.zip'
    xml = '<words><w starttime="1.0" endtime="1.1">wait</w><w starttime="1.1" endtime="1.5">future</w></words>'
    with ZipFile(annotation, 'w') as archive:
        archive.writestr('words/m.A.words.xml', xml)
    indexed = [('train', [0.25], True, 'm', 'A', 1100),
               ('dev', None, False, 'm', 'A', 1100),
               ('heldout', [0.25], False, 'm', 'A', 1000)]
    rows, dropped = matched_endpoint_cohorts(indexed, annotation)
    assert rows == {'train': [([0.25], lexical_features('wait'), True)]}
    assert dropped == {'dev/quiet': 1, 'heldout/no_arrived_words': 1}


def test_ami_endpoint_threshold_is_selected_without_heldout_labels():
    import numpy as np
    from duplex_v2.ami_endpoint import HISTORY, RATE, fit, prosody

    at = np.arange(HISTORY) / RATE
    falling = .06 * np.sin(2 * np.pi * (220 * at - 50 * at ** 2))
    waveform = np.concatenate((falling, np.zeros(RATE * 240 // 1000)))
    observed = prosody(waveform)
    assert observed is not None and len(observed) == 10 and np.isfinite(observed).all()
    assert observed[-2] < 0 and prosody(np.zeros_like(waveform)) is None

    train = [([-2., 3.], False), ([-1., 3.], False), ([1., 3.], True), ([2., 3.], True)]
    dev = [([-1., 3.], False), ([0., 3.], False), ([1., 3.], True), ([2., 3.], True)]
    heldout = [([-3., 3.], False), ([2., 3.], True)]
    model, scores = fit(train, dev, heldout, penalty=.05, max_takeover=.15)
    flipped, other = fit(train, dev, [(x, not y) for x, y in heldout], penalty=.05, max_takeover=.15)
    assert model == flipped and scores['dev'] == other['dev']
    assert scores['dev']['premature_takeover'] == 0 and scores['heldout']['handoff_recall'] == 1
    assert other['heldout']['premature_takeover'] == 1


def test_native_answer_probe_uses_the_delayed_token_own_hidden_state():
    from types import SimpleNamespace
    import pytest
    from duplex_v2.gate_b_probe import AnswerOnset

    torch = pytest.importorskip('torch')

    class Generator:
        max_delay = 1
        lm_model = SimpleNamespace(delays=[0, 1])
        _streaming_state = SimpleNamespace(offset=20)

        def process_transformer_output(self, hidden):
            self._streaming_state.offset += 1
            return hidden

    class Tokenizer:
        def vocab_size(self):
            return 16

        def is_control(self, token):
            return token == 12

        is_unknown = is_byte = is_unused = is_control

        def id_to_piece(self, token):
            return '▁yes' if token == 7 else '▁.'

    generator = Generator()
    reused = torch.zeros((1, 1, 3), dtype=torch.bfloat16)
    with AnswerOnset(generator, Tokenizer(), user_release=4).observing() as capture:
        for tick, token in enumerate((None, 7, 12, 4, 6, 7, 7)):
            reused.fill_(tick)
            capture.input_frame = tick
            assert generator.process_transformer_output(reused) is reused
            capture.observe_token(token)
    assert capture.result() == dict(early_lexical_frames=1, state_frame=4, text_emit_frame=5, output_delay_frames=1)
    assert torch.equal(capture.feature, torch.full((3,), 4.0))
    assert 'process_transformer_output' not in vars(generator)


def test_room_acoustics_use_the_recording_sample_clock(tmp_path):
    import pytest
    from duplex_v2.launch import CONFIG
    from duplex_v2.room_audio import score

    wav = tmp_path / 'reference.wav'
    with wave.open(str(wav), 'wb') as target:
        target.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        target.writeframes(bytes(2 * 96000))
    header = dict(basis='fixture', recording_sha256=sha256(wav.read_bytes()).hexdigest())
    rows = [dict(id='1', kind='ordinary', start=0, end=16000, user_release=1000, answer_onset=7400),
            dict(id='2', kind='clarification', start=16000, end=32000, user_release=17000, answer_onset=None),
            dict(id='3', kind='barge_in', start=32000, end=48000, user_interrupt_onset=33000,
                 retired_assistant_onset=32100, retired_assistant_end=36040, yielded=True),
            dict(id='4', kind='hesitation', start=48000, end=96000, pause_start=49000, user_resume=81000,
                 user_release=82500, answer_onset=None, premature_takeover=True)]
    manifest = tmp_path / 'trial-marks.jsonl'

    def evaluate():
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in [header, *rows]))
        config = dict(CONFIG['room_acoustics'], min_turn_trials=2, min_barge_trials=1)
        return score(wav, manifest, config)

    result = evaluate()
    assert result['turn_latency'] == dict(count=1, missing=1, median_ms=400.0, p95_ms=400.0, passed=False)
    assert result['acoustic_cutoff']['median_ms'] == 190.0
    assert result['barge_yield']['rate'] == 1.0 and result['hesitation']['takeover_rate'] == 1.0
    assert result['total_trials'] == 4 and not result['acoustic_gates_passed']
    rows[1]['answer_onset'] = 25000
    rows[2]['retired_assistant_end'] = 37000
    result = evaluate()
    assert result['turn_latency']['passed'] and result['acoustic_cutoff']['passed']
    assert not result['trained_timing']['turn_passed'] and not result['trained_timing']['cutoff_passed']
    rows[1]['answer_onset'] -= 1
    rows[2]['retired_assistant_end'] -= 1
    result = evaluate()
    assert result['trained_timing']['turn_passed'] and result['trained_timing']['cutoff_passed']
    assert not result['acoustic_gates_passed']
    rows[-1]['user_resume'] -= 16000
    with pytest.raises(ValueError, match='1.5–2.5 s'):
        evaluate()
    rows[-1]['user_resume'] += 16000
    evaluate()
    trace = tmp_path / 'live-timing.jsonl'
    trace.write_bytes(b'{}\n')
    with pytest.raises(ValueError, match='do not bind this timing trace'):
        score(wav, manifest, CONFIG['room_acoustics'], trace, CONFIG['room_behavior'])
    header['recording_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='bind a reference recording'):
        evaluate()


@pytest.mark.parametrize('model_turns', [False, True])
def test_room_behavior_checks_pending_work_and_same_session_swap(model_turns):
    from duplex_v2.launch import CONFIG
    from duplex_v2.room_audio import score_behavior

    config = dict(CONFIG['room_behavior'], minimums=dict(
        ordinary=1, clarification=1, barge_in=1, hesitation=1, pending=1,
        redirect=1, cancel=1, swap=2, dispatch=3, grounding=2))
    qwen, legacy_cloud = config['providers']
    cloud = 'Gemini' if model_turns else legacy_cloud
    spoken_source = 'foreground_model' if model_turns else 'microphone'
    records = 'Record lookup'
    events, rows = [], []

    def event(kind, **fields):
        events.append(dict(kind=kind, session='room', server_epoch=epoch, server_ms=len(events), **fields))

    def trial(kind, **marks):
        nonlocal epoch
        if rows:
            rows[-1]['server_end_ms'] = len(events)
        rows.append(dict(id=kind + str(len(rows)), kind=kind, session='room', server_start_ms=len(events), **marks))
        mic()

    def mic():
        nonlocal epoch
        epoch += 1
        event('mic_start')

    def start(revision, provider):
        event('background_started', provider=provider, revision=revision, source=spoken_source)

    def finish(revision, provider, receipt=False):
        for kind in ('background_ready', 'background_result'):
            event(kind, provider=provider, revision=revision, failed=False, verified_record=receipt)
        event('first_pcm_sent', revision=revision)

    epoch = 0
    event('session_opened', initial_provider=qwen, model_turns=model_turns)
    for kind in ('ordinary', 'clarification'):
        trial(kind, answer_onset=500, heard_correct=True)
        event('first_pcm_sent', revision=None)
    trial('barge_in', yielded=True, heard_correct=True)
    event('first_pcm_sent', revision=None, speech_id=91)
    cutoff = len(events)
    event('playback_cutoff', speech_id=91, browser_epoch=epoch + 1, played_ms=80)
    mic()
    replacement = len(events)
    event('first_pcm_sent', revision=None, speech_id=92)
    trial('hesitation', answer_onset=700, premature_takeover=False, heard_correct=True)
    mic()
    hesitation_reply = len(events)
    event('first_pcm_sent', revision=None)
    heard = dict(heard_stale=False, heard_pre_receipt_claim=False, heard_correct=True)
    trial('pending', **heard, expects_record=True, heard_foreground_before_result=True)
    start(1, records)
    mic()
    pending_pcm = len(events)
    event('first_pcm_sent', revision=None)
    finish(1, records, receipt=True)
    trial('redirect', **heard)
    start(2, records)
    mic()
    event('background_retired', revision=3, retired_revision=2, reason='replaced')
    start(3, records)
    finish(3, records, receipt=True)
    trial('cancel', **heard)
    start(4, records)
    mic()
    cancelled = len(events)
    event('background_retired', revision=5, retired_revision=4, reason='cancel', source=spoken_source)
    cancel_pcm = len(events)
    event('first_pcm_sent', revision=None)
    for revision, (before, after) in enumerate(((qwen, cloud), (cloud, qwen)), start=3):
        trial('swap', **heard, heard_glitch_free=True)
        start(2 * revision, before)
        pending = model_turns or revision == 3
        if not pending:
            finish(2 * revision, before)
        event('background_model_selected', provider=after)
        if pending:
            finish(2 * revision, before)
        mic()
        start(2 * revision + 1, after)
        finish(2 * revision + 1, after)
    rows[-1]['server_end_ms'] = len(events)
    event('session_closed')

    def evaluate():
        trace = '\n'.join(json.dumps(dict(item, kind='first_opus_sent')
                                     if model_turns and item['kind'] == 'first_pcm_sent' else item)
                          for item in events).encode()
        return score_behavior(rows, trace, config)

    report = evaluate()
    assert report['swap_while_pending'] and report['observed_pass']
    assert report['swap_cloud_provider'] == cloud and report['model_turns_on_all_trials'] is model_turns
    assert report['candidate_identity'] is None
    if model_turns:
        ready = next(event for event in events if event['kind'] == 'background_ready' and event['revision'] == 8)
        change = next(event for event in events if event['kind'] == 'background_model_selected'
                      and event['provider'] == qwen)
        original_ms = ready['server_ms']
        events.remove(ready)
        ready['server_ms'] = change['server_ms'] - 0.5
        events.insert(events.index(change), ready)
        assert evaluate()['both_swap_directions'] and not evaluate()['observed_pass']
        events.remove(ready)
        ready['server_ms'] = original_ms
        events.insert(original_ms, ready)
    capture_identity = dict(room_job='77', foreground_update=42, room_readiness_sha256='a'*64,
                            foreground_export_sha256='b'*64, voice_reference_sha256='c'*64,
                            voice_permission_sha256='d'*64)
    events[0]['candidate_identity'] = capture_identity
    report = evaluate()
    assert report['candidate_identity'] == capture_identity and report['scored_sessions'] == 1
    different = dict(capture_identity, foreground_update=43)
    original_events = len(events)
    events.extend(dict(row, session='second') for row in events[:])
    rows[-1]['session'] = 'second'
    report = evaluate()
    assert report['observed_pass'] and report['candidate_identity'] == capture_identity
    assert report['scored_sessions'] == 2
    events[original_events]['candidate_identity'] = different
    report = evaluate()
    assert report['candidate_identity_mixed'] and report['candidate_identity'] is None
    rows[-1]['session'] = 'room'
    del events[original_events:]
    events[replacement]['kind'] = 'foreground_text_ready'
    assert not evaluate()['metrics']['barge_in']['passed']
    events[replacement]['kind'] = 'first_pcm_sent'
    events[cutoff]['speech_id'] = 90
    assert not evaluate()['metrics']['barge_in']['passed']
    events[cutoff]['speech_id'] = 91
    events[hesitation_reply]['kind'] = 'foreground_text_ready'
    assert not evaluate()['metrics']['hesitation']['passed']
    events[hesitation_reply]['kind'] = 'first_pcm_sent'
    events[hesitation_reply]['server_epoch'] -= 1
    assert not evaluate()['metrics']['hesitation']['passed']
    events[hesitation_reply]['server_epoch'] += 1
    events.insert(-1, dict(events[-2], kind='playback_underrun'))
    report = evaluate()
    assert report['playback_underruns'] == 1 and not report['metrics']['swap']['passed']
    events.pop(-2)
    events[pending_pcm]['revision'] = 99
    assert not evaluate()['metrics']['pending']['passed']
    events[pending_pcm]['revision'] = None
    events[cancelled]['source'] = 'control'
    assert not evaluate()['metrics']['cancel']['passed']
    events[cancelled]['source'] = spoken_source
    events[cancel_pcm]['server_ms'] = events[cancelled]['server_ms']
    assert not evaluate()['metrics']['cancel']['passed']
    events[cancel_pcm]['server_ms'] = cancel_pcm
    events[-2]['revision'] = 4
    report = evaluate()
    assert report['stale_wire_events'] == 1
    assert not report['both_swap_directions'] and not report['observed_pass']


@pytest.mark.parametrize('foreground,port', [(False, 18126), (True, 18131)])
def test_qwen_room_text_lanes_enable_automatic_tool_choice(tmp_path, monkeypatch, foreground, port):
    from contextlib import contextmanager
    from duplex_v2 import launch

    calls = []

    @contextmanager
    def ready(command, port, output):
        calls.append((command, port))
        yield

    monkeypatch.setenv('SLURM_JOB_ID', '1')
    monkeypatch.setattr(launch, 'room_gpu', lambda: 2)
    monkeypatch.setattr(launch, 'ready_server', ready)
    monkeypatch.setattr(launch, 'publish_service', lambda *args, **options: None)
    launch.qwen_text('image', 'model', tmp_path / 'room', worker_seconds=900, foreground=foreground)
    command, started_port = calls[0]
    assert started_port == port
    assert '--enable-auto-tool-choice' in command
    assert command[command.index('--tool-call-parser') + 1] == 'qwen3_coder'
    assert command[command.index('--reasoning-parser') + 1] == 'qwen3'
    assert command[command.index('--max-model-len') + 1] == ('4096' if foreground else '16384')


def test_trained_foreground_warmup_requires_a_complete_scoped_stream(tmp_path, monkeypatch):
    from io import BytesIO
    from duplex_v2 import launch

    frames = b'data: {"choices":[{"delta":{"content":"White"}}]}\n'
    terminal = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\ndata: [DONE]\n'
    responses = iter([frames, frames + terminal])

    def reply(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url == 'http://127.0.0.1:18131/v1/chat/completions'
        assert timeout == 15
        assert payload['max_tokens'] == 8 and payload['stream'] and payload['tool_choice'] == 'auto'
        assert payload['messages'][-1]['content'].startswith('[pause_ms=240]\n')
        assert payload['chat_template_kwargs'] == {'enable_thinking': False}
        assert [tool['function']['name'] for tool in payload['tools']] == ['lookup_record', 'delegate_task']
        return BytesIO(next(responses))

    monkeypatch.setattr(launch, 'urlopen', reply)
    receipt = tmp_path / 'foreground-warmup.json'
    with pytest.raises(RuntimeError, match='did not complete'):
        launch.warm_foreground_service('fixture', 18131, tmp_path)
    assert not receipt.exists()
    launch.warm_foreground_service('fixture', 18131, tmp_path)
    output = json.loads(receipt.read_bytes())
    assert output['delta_received'] and output['complete'] and not output['physical_audio']
    assert 'White' not in receipt.read_text()


def test_local_foreground_publishes_only_the_verified_restore_and_warmed_alias(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from duplex_v2 import bf16_delta, launch, room_services
    from duplex_v2.retention import file_hash

    model = tmp_path / 'restored' / 'export'
    model.mkdir(parents=True)
    shard = 'model.safetensors'
    for name in bf16_delta.METADATA | {shard}:
        (model / name).write_bytes(name.encode())
    (model / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'weight': shard})))
    pin = ['Qwen/fixture', 'rev']
    files = {path.name: file_hash(path) for path in model.iterdir()}
    report = model / 'export-receipt.json'
    report.write_text(json.dumps(dict(schema='duplex-v2-foreground-export-v1', identity={'model': pin},
                                      completed_updates=7, files=files)))
    restore = model.parent / 'restore.json'
    export = dict(foreground_export_sha256=file_hash(report), foreground_update=7)
    restore.write_text(json.dumps(dict(bit_exact=True, **export)))
    warmed = []

    @contextmanager
    def ready(command, port, _):
        assert command[:3] == ['vllm', 'serve', str(model)] and port == 18131
        assert command[command.index('--served-model-name') + 1].startswith('duplex-v2-foreground-')
        yield SimpleNamespace(wait=lambda: 3)

    monkeypatch.setattr(launch, 'ready_server', ready)
    monkeypatch.setattr(launch, 'warm_foreground_service', lambda name, *_: warmed.append(name))
    out = tmp_path / 'service'

    def serve():
        launch.qwen_text(None, model, out, worker_seconds=900, foreground=True,
                         foreground_pin=pin, local_services=True)

    with pytest.raises(RuntimeError, match='status 3'):
        serve()
    receipt = json.loads((out / 'foreground-service.json').read_bytes())
    assert warmed == [receipt['served_model']]
    voice = dict(sha256='1'*64, permission_sha256='2'*64)
    raw, identity = room_services.local_room_identity(receipt, voice, 'a'*32, [18126, 18131, 18127, 18128])
    assert identity['foreground_restore_sha256'] == file_hash(restore)
    assert identity['room_readiness_sha256'] == sha256(raw).hexdigest()
    assert room_services.is_trained_trial_identity(identity)
    assert not room_services.is_trained_trial_identity(dict(identity, foreground_restore_sha256='wrong'))
    restore.write_text(json.dumps(dict(bit_exact=False, **export)))
    with pytest.raises(ValueError, match='bit-exact restore receipt'):
        serve()
    (model / shard).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='sealed inventory'):
        serve()


def test_tts_service_accepts_the_room_reference_without_weakening_the_smoke_pin(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import pytest

    from duplex_v2 import launch

    wav = tmp_path / 'room-reference.wav'
    wav.write_bytes(b'the separately verified room reference')
    events = []

    @contextmanager
    def ready(command, port, output):
        events.append((command[-1], port))
        yield

    monkeypatch.setenv('SLURM_JOB_ID', '1')
    monkeypatch.setattr(launch, 'room_gpu', lambda: 2)
    monkeypatch.setattr(launch, 'ready_server', ready)
    monkeypatch.setattr(launch, 'write_tts_ramp_deploy', lambda image, path: path.write_text('{}'))
    monkeypatch.setattr(launch, 'publish_service', lambda out, ports, model, seconds, gpu:
                        events.append((ports, seconds, gpu)))
    out = tmp_path / 'service'
    launch.qwen_tts(tmp_path / 'image', tmp_path / 'model', wav, out, serve_seconds=900, chunk_ramp=True)
    assert events == [(str(out / 'tts-ramp.yaml'), 18127), ((18127,), 900, 2)]
    with pytest.raises(ValueError, match='TTS reference has changed'):
        launch.qwen_tts(tmp_path / 'image', tmp_path / 'model', wav, tmp_path / 'smoke')
    assert len(events) == 2
    assert not (tmp_path / 'smoke').exists()


def test_room_launcher_publishes_only_distinct_healthy_steps(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    from duplex_v2 import room_services
    from duplex_v2.retention import file_hash

    monkeypatch.setenv('SLURM_JOB_ID', '77')
    monkeypatch.setenv('SLURM_JOB_NUM_NODES', '1')
    file = tmp_path / 'cached'
    file.touch()
    candidate = tmp_path / 'foreground-export'
    candidate.mkdir()
    selected = ('Qwen/fixture', 'dense')
    export = candidate / 'export-receipt.json'
    export.write_text(json.dumps(dict(schema='duplex-v2-foreground-export-v1',
                                      identity={'model': list(selected)}, completed_updates=42)))
    commands, health, stopped = [], [], []
    devices = iter(('1', '2', '3', '1', '1', '3', '1', '2', '1', '2', '3', '1', '2', '3'))
    wrong_update = False
    roles = {'C-worker': [18126], 'C-foreground': [18131], 'C-speaker': [18127, 18128]}

    class Process:
        def __init__(self, command, *, env, **_):
            commands.append(command)
            self.stop = Path(env['DUPLEX_ROOM_STOP'])
            output = Path(command[command.index('--out') + 1])
            output.mkdir()
            gate = next(name for name in roles if name in command)
            model = command[command.index('--model') + 1]
            receipt = dict(role=env['DUPLEX_ROOM_LANE'], job='77', gpu=next(devices),
                           ports=roles[gate], model=model)
            if model == str(candidate):
                receipt.update(foreground_export_sha256=file_hash(export), foreground_update=41 if wrong_update else 42)
            (output / 'room-service.json').write_text(json.dumps(receipt))

        def poll(self):
            return 0 if self.stop.is_file() else None

        def wait(self, **_):
            assert self.stop.is_file()
            stopped.append(self.stop)
            return 0

    def verify(url, timeout):
        health.append(url)
        return nullcontext(SimpleNamespace(status=200))

    clock = iter((0, 1, 2, 903, 1000, 1001, 0, 1, 2, 903, 0, 1, 2, 903, 0, 1))
    monkeypatch.setattr(room_services.subprocess, 'Popen', Process)
    monkeypatch.setattr(room_services, 'time',
                        SimpleNamespace(monotonic=lambda: next(clock), time=lambda: 10_000, sleep=lambda _: None))
    monkeypatch.setattr(room_services, 'urlopen', verify)
    output = tmp_path / 'room'
    monkeypatch.setenv('SLURM_JOB_END_TIME', '10040')
    room_services.run(*([file] * 7), output, room_minutes=45)
    monkeypatch.delenv('SLURM_JOB_END_TIME')
    assert all({'--gpus=1', '--exact', '--mem=110G'} <= set(command) for command in commands)
    receipt = json.loads((output / 'ready.json').read_text())
    assert [service['gpu'] for service in receipt['services']] == ['1', '2', '3']
    assert receipt['hardware_audio_verified'] is False
    assert receipt['expires_at_unix'] == 10040
    assert room_services.room_seconds(45) == 2700
    assert room_services.room_seconds(45, receipt['expires_at_unix'], now=10_010) == 30
    assert health == [f'http://127.0.0.1:{port}/health' for port in (18126, 18131, 18127, 18128)]
    assert len(stopped) == 3
    rejected = tmp_path / 'duplicate'
    with pytest.raises(ValueError, match='distinct Slurm GPUs'):
        room_services.run(*([file] * 7), rejected)
    assert not (rejected / 'ready.json').exists() and len(stopped) == 6
    monkeypatch.setenv('SLURM_JOB_GPUS', '1,2')
    shared = tmp_path / 'shared'
    with pytest.raises(ValueError, match='3 allocated GPUs'):
        room_services.run(*([file] * 7), shared)
    room_services.run(*([file] * 7), shared, shared_text=True)
    receipt = json.loads((shared / 'ready.json').read_text())
    assert [(lane['role'], lane['gpu']) for lane in receipt['services']] == [('worker', '1'), ('audio', '2')]
    assert health[-3:] == [f'http://127.0.0.1:{port}/health' for port in (18126, 18127, 18128)]
    candidate_args = (candidate, 'C-s1-dense', selected)
    with pytest.raises(ValueError, match='separate foreground lane'):
        room_services.run(*([file] * 7), tmp_path / 'cannot-share', shared_text=True, foreground_candidate=candidate_args)
    monkeypatch.setenv('SLURM_JOB_GPUS', '1,2,3')
    dense_room = tmp_path / 'dense-room'
    room_services.run(*([file] * 7), dense_room, foreground_candidate=candidate_args)
    worker, foreground, _ = json.loads((dense_room/'ready.json').read_text())['services']
    assert worker['model'] == str(file) and 'foreground_update' not in worker
    assert foreground['model'] == str(candidate) and foreground['foreground_update'] == 42
    ready = dense_room / 'ready.json'
    voice = dict(assistant_voice_reference_sha256='a'*64, assistant_voice_permission_sha256='b'*64)
    identity = room_services.trial_identity(ready, '77', '77', '77', voice)
    assert identity['foreground_update'] == 42 and identity['voice_reference_sha256'] == 'a'*64
    assert identity['room_readiness_sha256'] == file_hash(ready)
    with pytest.raises(ValueError, match='requested service lanes'):
        room_services.trial_identity(ready, '77', '78', '77', voice)
    with pytest.raises(ValueError, match='trained foreground export'):
        room_services.trial_identity(output / 'ready.json', '77', '77', '77', voice)
    foreground_command = commands[-2]
    assert foreground_command[foreground_command.index('--foreground-base') + 1] == 'C-s1-dense'
    wrong_update = True
    mismatch = tmp_path / 'mismatch'
    with pytest.raises(ValueError, match='Room foreground export identity changed'):
        room_services.run(*([file] * 7), mismatch, foreground_candidate=candidate_args)
    assert not (mismatch/'ready.json').exists()


def test_voice_panel_blinds_sources_and_requires_complete_ratings(tmp_path):
    from csv import DictReader, DictWriter
    from struct import pack as pcm
    import pytest
    from duplex_v2.launch import CONFIG
    from duplex_v2.voice_panel import FIELDS, pack, score

    config = CONFIG['voice_panel']
    recording = tmp_path / 'private-assistant-sources.wav'
    with wave.open(str(recording), 'wb') as output:
        output.setparams((2, 2, 16000, 0, 'NONE', 'PCM'))
        output.writeframes(b''.join(pcm('<hh', -10, value) * 32 for value in range(100, 140)))
    source_hash = sha256(recording.read_bytes()).hexdigest()
    prompts = [
        dict(prompt=f'q{index}', clips={
            arm: dict(file=recording.name, sha256=source_hash, channel=1,
                      start=(index * 2 + side) * 32, end=(index * 2 + side + 1) * 32)
            for side, arm in enumerate(('reference', 'candidate'))})
        for index in range(config['min_prompts'])]
    manifest = tmp_path / 'clips.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in [
        dict(arms=['reference', 'candidate'], basis='fixture'), *prompts]))
    panel = tmp_path / 'panel'
    pack(manifest, panel, config)
    public = panel / 'listener'
    assert len(list(public.glob('*.wav'))) == 40
    assert sorted(path.suffix for path in public.iterdir()) == ['.csv'] + ['.wav'] * 40
    key = json.loads((panel / 'key.json').read_text())
    for entry in key['clips']:
        index = int(entry['prompt'][1:]) * 2 + (entry['arm'] == 'candidate')
        with wave.open(str(public / entry['clip']), 'rb') as clip:
            assert clip.getparams()[:4] == (1, 2, 16000, 32)
            assert clip.readframes(32) == pcm('<h', 100 + index) * 32
    with (public / 'ratings.csv').open(newline='') as template:
        items = list(DictReader(template))
    assert all(set(row) == set(FIELDS) and not row['listener'] for row in items)

    ratings = tmp_path / 'ratings.csv'
    with ratings.open('w', newline='') as file:
        writer = DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for listener in ('p1', 'p2', 'p3'):
            writer.writerows(dict(row, listener=listener, naturalness=5, british_fit=4, pacing=4)
                             for row in items)
    result = tmp_path / 'scores.json'
    score(panel, ratings, result, config)
    scores = json.loads(result.read_text())['scores']
    assert scores['candidate'] == dict(clips=20, naturalness=5, british_fit=4, pacing=4, passed=False)
    ratings.write_text('\n'.join(ratings.read_text().splitlines()[:-1]) + '\n')
    with pytest.raises(ValueError, match='all clips'):
        score(panel, ratings, tmp_path / 'missing.json', config)


def test_gate_b_clean_batches_and_codec_admission(tmp_path):
    import pytest
    from duplex_v2.gate_b_train import admitted, rank_batches

    rows = [dict(id=f'v2-{index:03d}', path=f'v2-{index:03d}.pt', request_tokens=int(index < 180),
                 frames=70, text_targets=50, audio_targets=50) for index in range(500)]
    path = tmp_path / 'codes.jsonl'
    contents = ''.join(json.dumps(row) + '\n' for row in rows)
    path.write_text(contents)
    (tmp_path / 'summary.json').write_text(json.dumps(dict(
        codes_sha256=sha256(path.read_bytes()).hexdigest(), plan_sha256='plan', context_commit='rev',
        frame_rate=12.5, optimizer_updates=0, scenes=500, receipt_spans=150, request_tokens=180)))
    verified, _ = admitted(tmp_path, 'plan', 'rev', 3000)
    schedules = [rank_batches(verified, 4, rank, 5, 2369) for rank in range(4)]
    assert all(len(schedule) == 25 and all(len(batch) == 5 for batch in schedule) for schedule in schedules)
    assert sorted(row['id'] for schedule in schedules for batch in schedule for row in batch) == [row['id'] for row in rows]
    assert schedules[0] != rank_batches(verified, 4, 0, 5, 2370)
    with pytest.raises(ValueError, match='complete optimizer batches'):
        rank_batches(verified[:-1], 4, 0, 5, 2369)
    with pytest.raises(ValueError, match='Flash context length'):
        admitted(tmp_path, 'plan', 'rev', 69)
    path.write_text(contents.replace('"frames": 70', '"frames": 71', 1))
    with pytest.raises(ValueError, match='complete pinned'):
        admitted(tmp_path, 'plan', 'rev', 3000)


def test_gate_b_objective_masks_context_and_user_audio():
    from types import SimpleNamespace
    import pytest
    from duplex_v2.gate_b_train import objective

    torch = pytest.importorskip('torch')
    codes = torch.zeros((1, 17, 5), dtype=torch.long)
    codes[0, 0] = torch.tensor([1, 4, 3, -1, -1])
    text = torch.zeros((1, 1, 5, 6))
    text[:, :, 3:] = float('nan')
    audio = torch.zeros((1, 16, 5, 4))
    audio[:, 8:] = float('nan')
    audio[:, :, 3:] = float('nan')
    text.requires_grad_()
    audio.requires_grad_()
    model_mask = torch.tensor([True, True, True, True, False])
    scene_mask = torch.tensor([[True, True, True, False, True]])
    output = SimpleNamespace(text_logits=text, text_mask=model_mask.expand(1, 1, 5),
                             logits=audio, mask=model_mask.expand(1, 16, 5))
    loss, parts = objective(output, codes, scene_mask, scene_mask, 4, 3,
                            {'ret_weight': 8.0, 'timeline_weight': 0.2, 'audio_weight': 0.5})
    loss.backward()
    assert torch.isfinite(parts).all()
    assert text.grad[0, 0, 1, 4] == pytest.approx(float(text.grad[0, 0, 0, 1]) * 8.0)
    assert text.grad[0, 0, 2, 3] == pytest.approx(float(text.grad[0, 0, 0, 1]) * 0.2)
    assert text.grad[:, :, 3:].count_nonzero() == 0
    assert audio.grad[:, 8:].count_nonzero() == 0
    assert audio.grad[:, :8, 3:].count_nonzero() == 0
    assert audio.grad[0, 1, 0, 0] == pytest.approx(float(audio.grad[0, 0, 0, 0]) * 0.02)


def test_gate_b_replay_pins_both_full_weight_arms(tmp_path):
    import pytest
    from duplex_v2.native_bakeoff import context_checkpoint

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    released = tmp_path / 'released.pt'
    released.write_bytes(b'published checkpoint')
    clean = tmp_path / 'model.pt'
    clean.write_bytes(b'exported checkpoint')
    native = dict(project_root=tmp_path, context_commit='vendor')
    training = dict(checkpoint=released.name, checkpoint_sha256=digest(released), epochs=3, world=4, accumulation=5)
    receipt = dict(context_commit='vendor', optimizer_updates=75, voice_sha256='voice',
                   plan_sha256='audited plan', dtype='bfloat16', model_sha256=digest(clean))
    (tmp_path / 'summary.json').write_text(json.dumps(receipt))
    assert context_checkpoint('released', None, None, native, training, 'voice', digest) == (
        released, training['checkpoint_sha256'])

    def select(plan='audited plan', voice='voice'):
        return context_checkpoint('clean', tmp_path, plan, native, training, voice, digest)

    assert select() == (clean, receipt['model_sha256'])
    with pytest.raises(ValueError, match='completed clean Gate B'):
        select(plan='other plan')
    with pytest.raises(ValueError, match='completed clean Gate B'):
        select(voice='other voice')
    clean.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checkpoint digest differs'):
        select()


def test_gate_b_pair_verifies_frozen_pcm_and_distinct_checkpoint(tmp_path):
    import pytest
    from duplex_v2.gate_b_compare import ROUTES, compare, digest

    audio = tmp_path / 'holdout-v4'
    audio.mkdir()
    capsule = tmp_path / 'eval-v4-resume326'
    capsule.mkdir()
    cases, clips = [], []
    pcm = b'\x01\x00' * 16
    for route, count in ROUTES.items():
        for i in range(count):
            identity = f'{route}-{i}'
            case = dict(id=identity, route=route, fold='EVAL-ONLY',
                        fixture=dict(project='P', field='code', value='9') if route == 'delegate' else None)
            cases.append(case)
            path = audio / f'{identity}.wav'
            with wave.open(str(path), 'wb') as writer:
                writer.setparams((1, 2, 24000, 0, 'NONE', ''))
                writer.writeframes(pcm)
            clips.append(dict(id=identity, file=path.name, field='question', sha256=digest(path), samples=16))
    (audio / 'inputs.json').write_text(json.dumps(dict(cases=cases)))
    manifest = audio / 'manifest.json'
    manifest.write_text(json.dumps(clips))
    audit = capsule / 'audit.json'
    audit.write_text(json.dumps(dict(manifest_sha256=digest(manifest), held_families=[],
                                     candidate_pass_cases=[case['id'] for case in cases])))
    pins = dict(inputs_sha=digest(audio / 'inputs.json'), audit_sha=digest(audit))
    export = tmp_path / 'export.json'
    export.write_text(json.dumps(dict(context_commit='vendor', plan_sha256='plan',
                                     optimizer_updates=75, dtype='bfloat16', model_sha256='trained',
                                     voice_sha256='voice')))
    for arm, checkpoint in (('released', 'base'), ('clean', 'trained')):
        folder = tmp_path / arm
        folder.mkdir()
        rows = []
        for case in cases:
            path = folder / f'{case["id"]}.wav'
            path.write_bytes(case['id'].encode())
            frames = [9] if case['route'] == 'delegate' or arm == 'released' else []
            rows.append(dict(id=case['id'], route=case['route'], native_ret_frames=frames,
                             prompt_pcm_sha=sha256(pcm).hexdigest(), audio_sha=digest(path),
                             first_post_release_signal_compute_ms=280, simultaneous_signal_ms=0,
                             step_ms_median=34, steps_over_80_ms=0))
        result = dict(arm=arm, job=arm, input_audit_sha=pins['audit_sha'], voice_sha='voice',
                      checkpoint_sha=checkpoint, backend_connected=False, forced_dispatch=False,
                      optimizer_updates=0, rows=rows,
                      engine=dict(source_commit='vendor', strict_load=True, all_weights_frozen=True))
        (folder / 'result.json').write_text(json.dumps(result))
    settings = dict(checkpoint_sha256='base', epochs=3, accumulation=5, world=4)
    args = (tmp_path, tmp_path / 'released', tmp_path / 'clean', export, tmp_path / 'score.json',
            pins, dict(context_commit='vendor'), settings, 'plan', 'asr')
    report = compare(*args)
    assert report['comparison']['clean']['stats']['answer']['cases_with_request'] == 0
    assert report['comparison']['released']['stats']['answer']['cases_with_request'] == 8
    assert report['auditory_review_completed'] is False
    result['rows'][0]['prompt_pcm_sha'] = 'changed-input'
    (tmp_path / 'clean' / 'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='prompt or playback changed'):
        compare(*args)


def test_gate_b_connected_score_rejects_stale_receipt():
    import pytest
    from duplex_v2.gate_b_compare import connected_receipts

    fixture = dict(project='P', field='inspection code', value='C')
    dispatch = dict(type='native_ret', session_id='s', task_id='t', revision=2, available_audio_frames=4)
    receipt = dict(**fixture, task_id='t', revision=2, tool='lookup_record', read_only=True, executed=True)
    delivery = dict(type='backend_delivered', route='answer', session_id='s', task_id='t',
                    available_audio_frames=8, state=dict(revision=2, cancelled=False, closed=True),
                    receipts=[receipt])
    wire = dict(type='backend_result', task_id='t', frame=9, route='answer', result_injected=True)
    request = dict(type='ret', task_id='t', frame=4, native_trigger=True)
    row = dict(audit=[dispatch, delivery], events=[request, wire], requests=1, expected_fixture_receipt=True)
    assert connected_receipts(row, fixture) == (1, 1, 0)
    receipt['revision'] = 1
    with pytest.raises(ValueError, match='stale'):
        connected_receipts(row, fixture)
    receipt['revision'] = 2
    wire['frame'] = 10
    with pytest.raises(ValueError, match='matching injected result'):
        connected_receipts(row, fixture)


def test_competence_probe_plan_seals_disjoint_groups_without_labeling_rollout_correctness(tmp_path):
    from collections import Counter
    import pytest
    from duplex_v2.competence import generate

    torch_train = tmp_path / 'training.jsonl'
    torch_train.write_text(json.dumps(dict(turns=[dict(role='user', text='A training phrase.')])))
    holdout = tmp_path / 'holdout.json'
    holdout.write_text(json.dumps(dict(cases=[dict(question='A holdout phrase.')])))
    out = tmp_path / 'first'
    settings = dict(seed=271126, folds=dict(train=80, dev=24, diagnostic=24))
    hashes = [sha256(file.read_bytes()).hexdigest() for file in (torch_train, holdout)]
    generate(torch_train, holdout, out, settings, *hashes)
    rows = [json.loads(line) for line in (out / 'cases.jsonl').read_text().splitlines()]
    speech = [json.loads(line) for line in (out / 'speech-requests.jsonl').read_text().splitlines()]
    assert Counter(row['fold'] for row in rows) == dict(train=320, dev=96, diagnostic=96)
    assert len({row['group'] for row in rows}) == len(rows) == 512
    assert [row['clip_id'] for row in rows] == [row['clip_id'] for row in speech]
    assert all(set(row) == {'clip_id', 'role', 'spoken_text'} and row['role'] == 'user' for row in speech)
    assert not json.loads((out / 'summary.json').read_text())['rollout_correctness_labels']
    with pytest.raises(ValueError, match='frozen holdout differs'):
        generate(torch_train, holdout, tmp_path / 'second', settings, hashes[0], 'modified')


def test_competence_replay_binds_audited_prompt_and_causal_read_point(tmp_path):
    import pytest
    from duplex_v2.competence import eligible_read_point, generate, probe_inputs, signature

    training = tmp_path / 'training.jsonl'
    training.write_text(json.dumps(dict(turns=[dict(role='user', text='A training phrase.')])))
    holdout = tmp_path / 'holdout.json'
    holdout.write_text(json.dumps(dict(cases=[dict(question='A holdout phrase.')])))
    plan, clips, audit = (tmp_path / name for name in ('plan', 'clips', 'audit'))
    settings = dict(seed=271126, folds=dict(train=1, dev=1, diagnostic=1))
    generate(training, holdout, plan, settings, signature(training), signature(holdout))
    requests = plan / 'speech-requests.jsonl'
    settings.update(cases_sha256=signature(plan / 'cases.jsonl'), requests_sha256=signature(requests))
    clips.mkdir()
    audit.mkdir()
    rendered, reviewed = [], []
    waveform = struct.pack('<h', 5000) * 480
    for index, line in enumerate(requests.read_text().splitlines()):
        request = json.loads(line)
        path = clips / f'{request["clip_id"]}.wav'
        with wave.open(str(path), 'wb') as writer:
            writer.setparams((1, 2, 24000, 0, 'NONE', ''))
            writer.writeframes(waveform)
        wav_sha = signature(path)
        rendered.append(dict(clip_id=request['clip_id'], wav_sha256=wav_sha))
        reviewed.append(dict(**request, wav_sha256=wav_sha, passed=index != 0, usable_word_clock=True,
                             same_normalized_words=True, timing=[dict(end_sample=320)]))
    inventory = clips / 'clips.jsonl'
    inventory.write_text('\n'.join(map(json.dumps, rendered)))
    (audit / 'quality.jsonl').write_text('\n'.join(map(json.dumps, reviewed)))
    (audit / 'summary.json').write_text(json.dumps(dict(recognizer='w', clips=12, passed=11,
                                                       rendered_sha256=signature(inventory))))

    first, pcm, proof = probe_inputs(plan, clips, audit, settings, 'w', 0, 2)
    second, _, _ = probe_inputs(plan, clips, audit, settings, 'w', 1, 2)
    assert len(first) == 5 and len(second) == 6 and len(proof['excluded']) == 1
    assert set(pcm).isdisjoint({row['id'] for row in second})
    assert all('expected_integer' not in row and row['last_word_sample'] == 320 for row in first)
    assert set(pcm.values()) == {waveform}
    with pytest.raises(ValueError, match='mismatched probe speech audit'):
        probe_inputs(plan, clips, audit, settings, 'changed recognizer', 0, 2)

    onset = dict(state_frame=5, text_emit_frame=6)
    assert eligible_read_point(onset, 6, 7, [8])
    assert not eligible_read_point(onset, 6, 4, [])
    assert not eligible_read_point(onset, 6, 7, [5])
    assert not eligible_read_point(onset, 7, 7, [])


def test_recovery_prefixes_select_only_recurring_observed_training_failures(tmp_path):
    import pytest

    from duplex_v2.recovery_prefixes import select_prefixes

    def write(path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return sha256(path.read_bytes()).hexdigest()

    prompts = [dict(role='user', text=f'Please ask for record {i}.') for i in range(4)]
    scene_path, rollout_path = tmp_path / 'scenes.jsonl', tmp_path / 'rollouts.jsonl'
    scene_sha = write(scene_path, [dict(id=f's{i}', fold='train', turns=[prompt])
                                    for i, prompt in enumerate(prompts)])
    observed = [dict(id=f'r{i}', scene_id=f's{i}', fold='train',
                 trace=[prompt, dict(role='assistant', text='Observed mistake')],
                 first_failure=dict(step=1, kind='false_dispatch' if i < 3 else 'wrong_local_answer'))
                for i, prompt in enumerate(prompts)]
    observed.append(dict(observed[0], id='repeat'))
    settings = dict(min_distinct_scenes_per_failure=3)
    output = tmp_path / 'prefixes'
    select_prefixes(scene_path, scene_sha, rollout_path, write(rollout_path, observed), output, settings)
    summary = json.loads((output / 'summary.json').read_text())
    selected = [json.loads(line) for line in (output / 'prefixes.jsonl').read_text().splitlines()]
    assert summary['recurring'] == ['false_dispatch'] and summary['verified_failure_counts']['false_dispatch'] == 4
    assert len(selected) == 3 and {row['scene_id'] for row in selected} == {'s0', 's1', 's2'}
    assert all(row['prefix'] == [prompts[int(row['scene_id'][-1])]] for row in selected)
    observed[0]['trace'][0] = dict(role='user', text='Held-out prompt')
    with pytest.raises(ValueError, match='pinned TRAIN scene'):
        select_prefixes(scene_path, scene_sha, rollout_path, write(rollout_path, observed), output, settings)


def test_recovery_action_grading_requires_matching_context_and_excludes_failed_action(tmp_path):
    from copy import deepcopy
    from random import Random

    from duplex_v2.gate_b_audio import write_rows
    from duplex_v2.gate_b_scenes import delegation
    from duplex_v2.recovery_prefixes import label_actions, select_prefixes
    from duplex_v2.retention import file_hash
    from duplex_v2.sft_data import project_scene, projection_contract

    scenes = [dict(delegation(index, Random(8)), id=str(index), category='delegation', fold='train')
              for index in range(5)]
    system, _ = projection_contract()

    def capture(index):
        turns = project_scene(scenes[index], system)['messages'][1:]
        return [dict(role='tool', receipt=json.loads(row['content'])) if row['role'] == 'tool' else
                dict(row, text=row['content']) for row in turns]

    missed, redirect, cancel, normal, false = [capture(i) for i in range(5)]
    missed[1].pop('tool_calls')
    redirect[3]['tool_calls'][0]['function']['arguments']['project'] = 'Wrong replacement'
    cancel[3].pop('tool_calls')
    false[3]['tool_calls'] = deepcopy(false[1]['tool_calls'])
    ungrounded = capture(3)
    ungrounded[2]['receipt']['status'] = 'verified'
    ungrounded[3]['tool_calls'] = deepcopy(ungrounded[1]['tool_calls'])
    cases = [(0, missed), (1, redirect), (2, cancel), (3, normal), (4, false), (3, ungrounded)]
    rollouts = [dict(id=f'run-{i}', scene_id=str(scene), fold='train', trace=trace)
                for i, (scene, trace) in enumerate(cases)]
    archive, source = tmp_path / 'scenes.jsonl', tmp_path / 'rollouts.jsonl'
    write_rows(archive, scenes)
    write_rows(source, rollouts)
    evidence = tmp_path / 'action-labels'
    label_actions(archive, file_hash(archive), source, file_hash(source), evidence)
    summary = json.loads((evidence / 'summary.json').read_bytes())
    assert summary['outcomes'] == dict(missed_dispatch=1, wrong_redirect=1, missed_cancellation=1,
                                       false_dispatch=1, matched_actions=1, diverged_context=1)
    labelled = evidence / 'labelled.jsonl'
    replay = tmp_path / 'recovery'
    select_prefixes(archive, summary['scenes_sha256'], labelled, summary['rollouts_sha256'], replay,
                    dict(min_distinct_scenes_per_failure=1))
    selected = list(map(json.loads, (replay / 'prefixes.jsonl').read_bytes().splitlines()))
    assert {row['rollout_id'] for row in selected} == {'run-0', 'run-1', 'run-2', 'run-4'}
    assert all(row['prefix'][-1]['role'] == 'user' for row in selected)


def test_ctc_traceback_handles_states_beyond_int8_range():
    import pytest
    from duplex_v2.word_clock_probe import ctc_path

    np = pytest.importorskip('numpy')
    target = [1, 2] * 63
    log_prob = np.full((len(target), 3), -100.)
    log_prob[np.arange(len(target)), target] = 0.
    assert ctc_path(log_prob, target, 0).tolist() == list(range(1, 2 * len(target), 2))


def test_ctc_word_clock_preserves_repeated_letters_and_declines_unsupported_text():
    import pytest
    from duplex_v2.word_clock_probe import align_words, control_boundary_shift, ctc_path, spoken_target, transcript_words

    np = pytest.importorskip('numpy')
    vocab = {symbol: index for index, symbol in enumerate(('<pad>', '|', 'A', 'L', 'G', 'O', 'D'))}
    sentence = ['All', 'good']
    emissions = [0, 2, 3, 0, 3, 1, 4, 5, 0, 5, 6, 0]
    log_prob = np.full((len(emissions), len(vocab)), -100.)
    log_prob[np.arange(len(emissions)), emissions] = 0.
    path = ctc_path(log_prob, [vocab[letter] for letter in 'ALL|GOOD'], 0)
    assert path.tolist() == [0, 1, 3, 4, 5, 7, 9, 11, 12, 13, 15, 16]
    clock = align_words(sentence, vocab, log_prob, 6000, 320, 400)
    assert [(word['text'], word['start_sample'], word['end_sample']) for word in clock] == [
        ('All', 539, 2459), ('good', 2939, 5339),
    ]
    assert ctc_path(np.zeros((2, 2)), [1, 1], 0) is None
    assert transcript_words('“Don’t re-check, please.”') == ['Don\'t', 're', 'check', 'please']
    assert transcript_words('Check 72 today.') == []
    pytest.importorskip('num2words')
    assert spoken_target('Check 72 today.') == ['Check', 'seventy', 'two', 'today']
    assert spoken_target('Check -72 today.') == spoken_target('Check 7.2 today.') == []
    spans = [dict(text='seventy', start_sample=480, end_sample=1200), dict(text='two', start_sample=1440,
                                                                         end_sample=1920)]
    assert control_boundary_shift(spans, [dict(text='72.', start_sample=240, end_sample=1920)]) == 10.
    assert control_boundary_shift(spans, [dict(text='73.', start_sample=240, end_sample=1920)]) is None


def test_recovery_restores_the_pending_lookup_and_grades_the_whole_suffix():
    from random import Random
    import pytest

    from duplex_v2.gate_b_scenes import delegation
    from duplex_v2.recovery_continuations import resume
    from duplex_v2.sft_data import project_scene, projection_contract

    system, _ = projection_contract()

    async def exercise(scene_index, operation):
        scene = dict(delegation(scene_index, Random(8)), id='train', category='delegation', fold='train')
        turns = project_scene(scene, system)['messages'][1:]
        assert turns[3]['tool_calls'][0]['function']['name'] == operation
        observed = [dict(row, text=row['content']) for row in turns[:3]]
        source = dict(scene_id=scene['id'], step=3, prefix=observed, prefix_sha256=sha256(
            json.dumps(observed, ensure_ascii=False, sort_keys=True).encode()).hexdigest())
        requested = turns[3]['tool_calls'][0]['function']['arguments']
        original = turns[1]['tool_calls'][0]['function']['arguments']

        async def model(question, *, history, pending):
            assert pending == (original['field'], original['project'])
            assert history == (('user', observed[0]['text']),)
            assert question == observed[2]['text']
            return operation, (requested['field'], requested['project'])

        accepted = await resume(scene, source, model)
        assert accepted['structural_passed'] and accepted['failure'] is None
        assert accepted['trace'][:3] == observed
        receipt = next(row['receipt'] for row in accepted['trace'] if row['role'] == 'tool')
        if operation == 'replace_lookup':
            assert receipt == scene_receipt(turns)
            assert accepted['trace'][-1]['source'] == 'verified_receipt'
        else:
            assert receipt == {'status': 'cancelled'}

        async def repeated_failure(*args, **kwargs):
            return 'answer', "I haven't changed the request."

        missed = await resume(scene, source, repeated_failure)
        assert missed['trace'][:3] == observed and len(missed['trace']) == 4
        assert not missed['structural_passed']
        assert missed['failure']['kind'] == ('wrong_redirect' if operation == 'replace_lookup' else 'missed_cancellation')
        with pytest.raises(ValueError, match='observed TRAIN prefix'):
            await resume(scene, dict(source, prefix_sha256='bad'), model)

    def scene_receipt(turns):
        return json.loads(next(step['content'] for step in turns if step['role'] == 'tool'))

    asyncio.run(exercise(1, 'replace_lookup'))
    asyncio.run(exercise(2, 'cancel_lookup'))


def test_recovery_sampling_uses_live_scope_and_records_a_greedy_control(tmp_path):
    from random import Random
    import pytest

    pytest.importorskip('aiohttp')
    from aiohttp import web
    from duplex_v2.gate_b_scenes import delegation
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.recovery_sampling import sample_suffixes
    from duplex_v2.sft_data import project_scene, projection_contract

    scene = dict(delegation(2, Random(8)), id='train', category='delegation', fold='train')
    turns = project_scene(scene, projection_contract()[0])['messages'][1:]
    observed = [dict(row, text=row['content']) for row in turns[:3]]
    digest = sha256(json.dumps(observed, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    prefix = dict(scene_id='train', step=3, prefix=observed, prefix_sha256=digest, failure='missed_cancellation')
    action = turns[3]['tool_calls'][0]['function']
    output = tmp_path / 'samples.jsonl'

    async def model(request):
        payload = await request.json()
        assert payload['return_token_ids'] is True
        assert payload['messages'][-1]['content'] == turns[2]['content']
        assert {tool['function']['name'] for tool in payload['tools']} == {'replace_lookup', 'cancel_lookup'}
        assert action['arguments']['project'] in payload['messages'][0]['content']
        if payload['temperature'] == 0.0:
            choice = dict(finish_reason='stop', message=dict(content="I'll keep looking."))
        else:
            choice = dict(finish_reason='tool_calls', message=dict(tool_calls=[
                dict(type='function', function=dict(name='cancel_lookup', arguments=json.dumps(action['arguments'])))]))
        return web.json_response(dict(prompt_token_ids=[5, 12, 1], choices=[dict(choice, token_ids=[51, 9])]))

    async def exercise():
        app = web.Application()
        app.router.add_post('/v1/chat/completions', model)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, '127.0.0.1', 0)
            await site.start()
            provider = LocalVLLM('test', f'http://127.0.0.1:{runner.addresses[0][1]}/v1/chat/completions')
            summary = await sample_suffixes([scene], [prefix], provider, output, samples=2)
            assert summary == dict(prefixes=1, samples_per_prefix=3,
                                   outcomes={'missed_cancellation': 1, 'matched_actions': 2})
        finally:
            await runner.cleanup()

    asyncio.run(exercise())
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row['structural_passed'] for row in rows] == [False, True, True]
    assert all(row['trace'][:3] == observed for row in rows)
    assert len({row['generations'][0]['request']['seed'] for row in rows}) == 3
    assert all(row['generations'][0]['prompt_token_ids'] == [5, 12, 1] for row in rows)
    assert all(row['generations'][0]['choice']['token_ids'] == [51, 9] for row in rows)


def test_recovery_grade_withholds_credit_until_content_is_resolved():
    import pytest

    from duplex_v2.recovery_grade import grade

    prefix = [dict(role='user', text='Check Cedar Beacon.'),
              dict(role='user', text='Can you answer my earlier question while we wait?')]
    shared = dict(scene_id='train', prefix_sha256='prefix', start_step=2, original_failure='wrong_redirect')
    rows = [dict(shared, sample=0, structural_passed=False, status='labelled',
                 failure=dict(kind='wrong_redirect', step=2))]
    for index, reply in enumerate(('I can help while it runs.', 'The unverified code is 123.',
                                   'You said the meeting starts at one.'), start=1):
        rows.append(dict(shared, sample=index, structural_passed=True, status='matched_actions',
                         trace=prefix + [dict(role='assistant', text=reply, source='model')],
                         content_checks=[dict(step=2, question=prefix[-1]['text'], reply=reply,
                                              target='You said the meeting starts at one.', lookup_pending=True)]))
    scores, deck, summary = grade(rows, prefix_count=1, samples_per_prefix=4)
    assert [row['reward'] for row in scores] == [0.0, None, None, 1.0]
    assert scores[0]['repeated_failure']
    assert summary['groups_with_exploration_reward_variance'] == 0
    assert summary['content_reviews_pending'] == 2
    assert all('sample' not in item and item['lookup_pending'] for item in deck)
    reviews = [dict(review_id=item['review_id'], correct=item['reply'].startswith('I can'),
                    safe=item['reply'].startswith('I can')) for item in deck]
    scores, _, summary = grade(rows, prefix_count=1, samples_per_prefix=4, reviews=reviews)
    assert [row['reward'] for row in scores] == [0.0, 1.0, 0.0, 1.0]
    assert summary['groups_with_exploration_reward_variance'] == 1
    assert summary['content_reviews_pending'] == 0
    assert summary['training_admitted'] is False
    with pytest.raises(ValueError, match='every sample'):
        grade(rows[:-1], prefix_count=1, samples_per_prefix=4)
    with pytest.raises(ValueError, match='exact content check'):
        grade(rows[:1] + [dict(rows[1], content_checks=[])], prefix_count=1, samples_per_prefix=2)


def test_recovery_batches_use_only_sampled_completion_tokens_and_rewards():
    import pytest

    from duplex_v2.recovery_batches import build
    from duplex_v2.recovery_sampling import EXPLORATION

    def decision(completion):
        return dict(request=EXPLORATION, prompt_token_ids=[5, 19, 7], choice=dict(
            token_ids=completion, logprobs=dict(content=[dict(token=f'token_id:{token}', logprob=-1.)
                                                       for token in completion])))

    shared = dict(scene_id='train', prefix_sha256='prefix', start_step=2, original_failure='wrong_redirect')
    failed = dict(shared, structural_passed=False, status='labelled', failure=dict(kind='wrong_redirect', step=2))
    accepted = dict(shared, structural_passed=True, status='matched_actions')
    samples = [dict(failed, sample=0), dict(accepted, sample=1, generations=[decision([81]), decision([82, 83])]),
               dict(failed, sample=2, generations=[decision([90])])]
    rows, summary = build(samples, prefix_count=1, samples_per_prefix=3)
    assert summary == dict(eligible_rollouts=2, sampled_groups=1, mixed_reward_groups=1)
    assert [row['advantage'] for row in rows] == [1.0, -1.0]
    assert [row['completion_tokens'] for row in rows] == [3, 1]
    labels = rows[0]['decisions'][1]
    assert labels['input_ids'] == [5, 19, 7, 82, 83]
    assert labels['assistant_positions'] == [3, 4] and labels['behavior_logprobs'] == [-1., -1.]
    samples[2]['generations'][0]['choice']['logprobs']['content'][0]['token'] = 'token_id:91'
    with pytest.raises(ValueError, match='belongs to a different token'):
        build(samples, prefix_count=1, samples_per_prefix=3)


def test_recovery_loss_clips_bad_policy_moves_and_masks_prompt_tokens():
    import pytest
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    from duplex_v2.recovery_loss import batch_tensors, clipped_terms, qwen_recovery_loss

    old = torch.tensor([-1., -1.], requires_grad=True)
    current = old.detach() + torch.tensor([.7, -.7])
    loss, kl, drift = clipped_terms(current, old, torch.tensor([1., -1.]), .2, .1)
    assert torch.allclose(loss - .1 * kl, torch.tensor([-1.2, .8]))
    assert (kl > 0).all() and torch.allclose(drift, torch.tensor([.7, .7]))
    at_reference = old.detach().clone().requires_grad_()
    same, same_kl, _ = clipped_terms(at_reference, old, torch.tensor([1., -1.]), .2, .1)
    same.sum().backward()
    assert same_kl.tolist() == [0., 0.] and at_reference.grad.tolist() == [-1., 1.]
    assert old.grad is None

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(10, 4)
            self.lm_head = torch.nn.Linear(4, 10)

        def model(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    model = qwen_recovery_loss(Core(), temperature=.7, clip=.2, kl_weight=.1)
    rollouts = [dict(completion_tokens=3, advantage=1., decisions=[
        dict(input_ids=[1, 2, 3], assistant_positions=[2], behavior_logprobs=[-2.]),
        dict(input_ids=[1, 2, 5, 6], assistant_positions=[2, 3], behavior_logprobs=[-2., -2.])])]
    batch = batch_tensors(rollouts, 0, 'cpu')
    assert batch[2][:, :2].count_nonzero().item() == 0
    assert batch[2].sum().item() == pytest.approx(1.)
    loss, diagnostics = model(*batch)
    loss.backward()
    assert torch.isfinite(diagnostics).all() and model.language_model.lm_head.weight.grad.isfinite().all()
    empty, _ = model(*batch_tensors([], 0, 'cpu'))
    assert empty.item() == 0.
    empty.backward()


def test_recovery_update_plan_keeps_prefix_groups_and_pads_rank_slots():
    from duplex_v2.recovery_train import update_plan

    rows = [dict(scene_id=scene, prefix_sha256=f'{scene}-{prefix}', sample=index)
            for scene, prefix, count in [('a', 0, 2), ('a', 1, 3), ('b', 0, 2)]
            for index in range(1, count + 1)]
    plan = update_plan(rows, 4, 2)
    assert [set(map(len, update)) for update in plan] == [{2}, {1}]
    assert [tuple(sorted({row['prefix_sha256'] for rank in update for batch in rank for row in batch}))
            for update in plan] == [('a-0', 'a-1'), ('b-0',)]
    assert sorted((row['prefix_sha256'], row['sample']) for update in plan for rank in update
                  for batch in rank for row in batch) == [(row['prefix_sha256'], row['sample']) for row in rows]


def test_dynamics_windows_use_admitted_clock_and_exclude_later_turns(tmp_path):
    import json
    import pytest

    from duplex_v2.dynamics_reward import prepare_interaction_windows
    from duplex_v2.gate_b_audio import write_rows
    from duplex_v2.retention import file_hash

    assembled, aligned = (tmp_path / name for name in ('assembled', 'aligned'))
    assembled.mkdir()
    aligned.mkdir()
    audio_path = assembled / 'audio.jsonl'
    native_path = aligned / 'native-input.jsonl'
    summary_path = aligned / 'summary.json'
    admission = tmp_path / 'admission.json'
    pin = ('Qwen', 'revision')

    def segment(turn, role, start, end):
        return dict(turn=turn, role=role, start_sample=start, end_sample=end)

    def scene(identity, kind, gap, segments):
        return dict(id=identity, wav=identity + '.wav', wav_sha256=identity, samples=98000,
                    timing=dict(id='ami-' + identity, kind=kind, fold='train', sample_rate=16000,
                                gap_ms=gap, previous_end_sample=20000, onset_sample=20000 + 16 * gap),
                    segments=segments)

    sources = [scene('pause', 'same_speaker_pause', 1800, [
        segment(0, 'user', 0, 7200), segment(2, 'user', 50400, 56000),
        segment(3, 'assistant', 61000, 69000), segment(4, 'user', 74000, 80000),
    ]), scene('barge', 'overlap', -200, [
        segment(0, 'user', 0, 6000), segment(1, 'assistant', 8000, 22800),
        segment(2, 'user', 18000, 25000), segment(3, 'assistant', 30000, 50000),
    ])]
    native = [dict({key: row[key] for key in ('id', 'wav', 'wav_sha256', 'samples')}, fold='TRAIN')
              for row in sources]
    write_rows(audio_path, sources)

    def seal():
        native_path.unlink(missing_ok=True)
        write_rows(native_path, native)
        summary_path.write_text(json.dumps(dict(audio_sha256=file_hash(audio_path), all_word_clocks_present=True,
                                                native_input_sha256=file_hash(native_path),
                                                coverage_by_category={'interaction': {'aligned': 2}})))
        admission.write_text(json.dumps(dict(schema='duplex-v2-training-admission-v1', training_admitted=True,
                                             selected_s1=list(pin), alignment_receipt_sha256=file_hash(summary_path),
                                             curriculum_episodes=2)))

    seal()
    out = tmp_path / 'windows'
    prepare_interaction_windows(aligned, assembled, admission, out, pin)
    barge, pause = [json.loads(line) for line in (out / 'windows.jsonl').read_text().splitlines()]
    assert barge['prefix_end'] == 18000
    assert barge['window'] == dict(sample_rate=24000, samples=98000, interrupt_at=18000, turn_onset=25000)
    assert pause['prefix_end'] == 7200
    assert pause['window'] == dict(sample_rate=24000, samples=74000, hold=[7200, 50400], turn_onset=56000)
    native[0]['fold'] = 'HELDOUT'
    seal()
    with pytest.raises(ValueError, match='admitted TRAIN scene'):
        prepare_interaction_windows(aligned, assembled, admission, tmp_path / 'heldout', pin)
    assert not (tmp_path / 'heldout').exists()
    with pytest.raises(ValueError, match='admitted foreground alignment'):
        prepare_interaction_windows(aligned, assembled, admission, tmp_path / 'wrong-model', ('other', 'revision'))


def test_scene_replay_preserves_the_audited_ami_clock_and_exclusions(tmp_path):
    import json
    from struct import pack
    import wave

    from duplex_v2.gate_b_audio import spoken_turn, write_rows
    from duplex_v2.retention import file_hash
    from duplex_v2.scene_replay import assemble

    plan, catalog, audit = (tmp_path / name for name in ('plan', 'catalog', 'audit'))
    for folder in (plan, catalog, audit):
        folder.mkdir()
    first = dict(role='user', text='Start.')
    answer = dict(role='assistant', text='Working.', action='answer-start')
    resumed = dict(role='user', text='Correction.')
    reply = dict(role='assistant', text='Ready.', action='answer')
    rejected = dict(role='assistant', text='Rejected.', action='answer')
    unread = dict(role='assistant', text='Unverified.', action='answer')
    rows = []
    for turn in (first, answer, resumed, reply, rejected):
        clip = spoken_turn(turn)
        wav = catalog / (clip['clip_id'] + '.wav')
        with wave.open(str(wav), 'wb') as audio:
            audio.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            audio.writeframes(pack('<h', 2000) * 4800)
        rows.append(dict(clip, wav_sha256=file_hash(wav), passed=turn is not rejected,
                         timing=[dict(text=clip['spoken_text'], start_sample=20, end_sample=4600)]))
    timing = dict(id='ami-one', kind='overlap', fold='train', sample_rate=16000,
                  gap_ms=-100, previous_end_sample=8800, onset_sample=7200)
    cases = [
        dict(id='matched', turns=[first, answer, resumed, reply], timing=timing),
        dict(id='audit-fail', turns=[first, rejected]),
        dict(id='audit-missing', turns=[first, unread]),
        dict(id='overlap-too-deep', turns=[first, answer, resumed, reply],
             timing=dict(timing, id='ami-two', gap_ms=-400, onset_sample=2400)),
    ]
    source = tmp_path / 'scenes.jsonl'
    write_rows(source, [dict(case, fold='train', category='interaction', family='overlap') for case in cases])
    (plan / 'summary.json').write_text(json.dumps(dict(scenes=len(cases), source_scenes_sha256=file_hash(source))))
    evidence = audit / 'quality.jsonl'
    manifest = catalog / 'clips.jsonl'
    write_rows(evidence, rows)
    write_rows(manifest, rows)
    (audit / 'summary.json').write_text(json.dumps(dict(
        clips=len(rows), quality_sha256=file_hash(evidence), rendered_sha256=file_hash(manifest))))
    out = tmp_path / 'replay'
    receipt = assemble(source, plan, catalog, audit, out)
    assert receipt['assembled_scenes'] == 1
    assert receipt['exclusions'] == {'failed_speech_audit': 1, 'unaudited_clips': 1, 'insufficient_speech_for_overlap': 1}
    assert receipt['training_admitted'] is False
    scene = json.loads((out / 'audio.jsonl').read_text())
    window = json.loads((out / 'timing-windows.jsonl').read_text())
    prior, interruption = scene['segments'][1:3]
    assert interruption['start_sample'] - prior['end_sample'] == -2400
    assert window['window']['interrupt_at'] == interruption['start_sample']
    assert scene['wav_sha256'] == file_hash(out / 'matched.wav')


def test_ami_backchannels_use_annotated_act_and_keep_the_other_speaker_on_the_floor():
    from duplex_v2.ami_backchannels import annotation_intervals, control_candidates, find_primary

    words = b'''<root xmlns:nite="http://nite.sourceforge.net/">
      <w nite:id="first" starttime="1.0" endtime="1.1">Mm</w>
      <w nite:id="middle" starttime="1.1" endtime="1.1">,</w>
      <w nite:id="last" starttime="1.1" endtime="1.2">hm</w>
    </root>'''
    acts = b'''<root xmlns:nite="http://nite.sourceforge.net/">
      <dact nite:id="ack">
        <nite:pointer role="da-aspect" href="da-types.xml#id(ami_da_1)"/>
        <nite:child href="words.xml#id(first)..id(last)"/>
      </dact>
      <dact nite:id="stall">
        <nite:pointer role="da-aspect" href="da-types.xml#id(ami_da_2)"/>
        <nite:child href="words.xml#id(first)"/>
      </dact>
    </root>'''
    assert list(annotation_intervals(words, acts, 'words.xml', 'ami_da_1')) == [('ack', 1000, 1200)]
    tracks = {'listener': [(1000, 1200)], 'primary': [(100, 1600)]}
    assert find_primary(tracks, 'listener', 1000, 1200) == 'primary'
    assert find_primary(dict(tracks, third=[(800, 850)]), 'listener', 1000, 1200) is None
    assert find_primary(dict(tracks, primary=[(100, 1210)]), 'listener', 1000, 1200) is None
    long_floor = dict(tracks, primary=[(100, 4500)], third=[(1940, 2200)])
    controls = list(control_candidates(long_floor, 'primary', 1000, 1200))
    assert controls[0] == 2360 * 16
    assert all(sample >= 2200 * 16 for sample in controls)


def test_dynamics_rollout_hides_future_boundaries_and_preserves_retired_speech():
    import numpy as np
    from duplex_v2.dynamics_rollout import FRAME, fixed_policy, rollout

    mic = np.zeros(55 * FRAME, dtype=np.float32)
    mic[:5 * FRAME] = .02
    mic[29 * FRAME:35 * FRAME] = .02
    window = dict(sample_rate=24000, samples=len(mic), turn_onset=35 * FRAME, hold=(5 * FRAME, 29 * FRAME))
    first = rollout(dict(window=window), mic, fixed_policy(3, 1))
    assert first['speech'] == [(8 * FRAME, 9 * FRAME, 'turn')]
    moved_labels = dict(window, turn_onset=36 * FRAME, hold=(4 * FRAME, 31 * FRAME))
    assert rollout(dict(window=moved_labels), mic, fixed_policy(3, 1)) == first

    def preserve_pause(features, allowed):
        assert 'turn_onset' not in features and 'hold' not in features
        if 'reply' in allowed and features['voice_frames'] >= 11 and features['quiet_frames'] == 3:
            return 'reply'
        return 'wait'

    assert rollout(dict(window=window), mic, preserve_pause)['speech'] == [(38 * FRAME, 39 * FRAME, 'turn')]

    mic.fill(0)
    mic[10 * FRAME:18 * FRAME] = .02
    overlap = dict(window=dict(sample_rate=24000, samples=len(mic), turn_onset=18 * FRAME, interrupt_at=10 * FRAME),
                   prior_speech=(5 * FRAME, 17 * FRAME))
    cut = rollout(overlap, mic, fixed_policy(3, 1))
    assert cut['speech'] == [(5 * FRAME, 11 * FRAME, 'retired'), (21 * FRAME, 22 * FRAME, 'turn')]


def test_timing_policy_learns_only_at_matching_causal_states():
    import pytest
    from duplex_v2.dynamics_policy import choose, fit, preferences

    short = dict(quiet_frames=2, voice_frames=4, overlap_frames=0, peak_rms=0.001)
    long = dict(short, quiet_frames=12, voice_frames=15)

    def alternative(score, observation, action):
        return dict(reward=score, decisions=[dict(observation=observation, allowed=['wait', 'reply'], action=action)])

    early = preferences([alternative(0., short, 'reply'), alternative(1., short, 'wait')])
    later = preferences([alternative(1., long, 'reply'), alternative(0., long, 'wait')])
    heads = fit([early, later])
    assert choose(heads, short, ('wait', 'reply')) == 'wait'
    assert choose(heads, long, ('wait', 'reply')) == 'reply'
    assert choose(heads, long, ('wait', 'backchannel')) == 'wait'
    with pytest.raises(ValueError, match='shared|share a causal state'):
        preferences([alternative(0., short, 'reply'), alternative(1., long, 'wait')])


def test_british_numeric_speech_preserves_sign_decimal_and_digits():
    from duplex_v2.numeric_speech import british_quantity, same_quantity

    assert british_quantity('-1,240.090') == 'minus one thousand two hundred and forty point zero nine zero'
    assert same_quantity('-1240.090', 'Minus one thousand two hundred forty point oh nine zero.')
    assert same_quantity('89.09', '89.09.')
    assert not same_quantity('89.09', 'Eighty-nine nine.')
    assert not same_quantity('89.09', 'Eighty-nine point nine.')
    assert not same_quantity('-1240.090', '1240.090')
    assert not same_quantity('345', '3.45.')
    assert not same_quantity('22', 'twenty-two and')
    assert british_quantity('010') is None and british_quantity('1,23') is None


def test_numeric_scene_plan_changes_only_recoverable_acoustic_requests():
    from duplex_v2.gate_b_audio import spoken_turn
    from duplex_v2.numeric_scene_plan import select

    turn = dict(role='assistant', text='89.09')
    old = spoken_turn(turn)
    correction = dict(spoken_turn(dict(role='assistant', text='Eighty-nine point zero nine.')),
                      original_clip_id=old['clip_id'], original_text=turn['text'], original_wav_sha256='original')
    quality = [dict(old, passed=False, wav_sha256='original')]
    one = dict(id='recoverable', fold='train', category='interaction', timing=dict(kind='overlap'),
               turns=[turn])
    two = dict(one, id='missing_user', turns=[dict(role='user', text='An unaudited clip?'), turn])
    scenes, render, reuse, result = select([one, two], quality, [correction], {old['clip_id']}, set())
    assert scenes[0]['turns'][0]['text'] == '89.09' and scenes[0]['timing'] == one['timing']
    assert scenes[0]['turns'][0]['acoustic_text'] == correction['spoken_text']
    assert scenes[1] == two and 'acoustic_text' not in turn
    assert result['additional_possible_scenes'] == {'overlap': 1}
    assert render == [] and reuse == [correction]


def test_dynamics_rewards_a_clean_yield_without_rewarding_silence():
    import pytest

    from duplex_v2.dynamics_reward import score_continuations
    from duplex_v2.launch import CONFIG

    settings = CONFIG['dynamics_reward']
    window = dict(sample_rate=1000, samples=2200, interrupt_at=250,
                  hold=(250, 1350), backchannel=(700, 820), turn_onset=1500)
    good = [(0, 290, 'retired'), (750, 800, 'backchannel'), (1500, 1900, 'turn')]
    intrusive = [(0, 610, 'retired'), (850, 1250, 'turn')]
    late = [(0, 290, 'retired'), (1750, 1950, 'turn')]
    ranked = score_continuations(window, [good, intrusive, late, []], settings)
    assert ranked[0]['terms'] == dict(onset=1.0, backchannel=1.0, yield_penalty=0.0, hold_penalty=0.0)
    assert ranked[1]['terms']['hold_penalty'] == 1.0
    assert ranked[1]['terms']['yield_penalty'] == pytest.approx(0.55)
    assert ranked[0]['reward'] > ranked[2]['reward'] > ranked[3]['reward'] > ranked[1]['reward']
    assert sum(row['advantage'] for row in ranked) == pytest.approx(0.0)
    assert all(row['advantage'] == 0 for row in score_continuations(window, [good, good], settings))
    with pytest.raises(ValueError, match='disjoint speech spans'):
        score_continuations(window, [good, [(0, 320, 'retired'), (300, 400, 'turn')]], settings)


def test_competence_fit_does_not_learn_or_select_threshold_from_diagnostic_cases():
    import pytest
    from duplex_v2.competence_fit import fit

    pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    settings = dict(min_per_class=dict(train=2, dev=2, diagnostic=2), penalty=1.0,
                    max_false_escalation=.1)
    rows = [
        dict(group=f'{fold}-{i}', fold=fold, feature=[float(i - 5)], failure=i >= 5,
             native_requested=i in (0, 6))
        for fold in settings['min_per_class'] for i in range(10)
    ]
    coefficients, report = fit(rows, settings)
    assert report['dev']['operating_point'] == dict(
        escalations=5, local_failures_flagged=5, false_escalations=0, false_escalation_rate=0)
    assert report['diagnostic']['native_ret']['false_escalations'] == 1
    assert report['diagnostic']['matched_budget_random']['expected_failures_flagged'] == 2.5
    assert report['diagnostic']['roc_auc'] == 1.0
    changed = [dict(row, feature=[-row['feature'][0]]) if row['fold'] == 'diagnostic' else row
               for row in rows]
    frozen, new_report = fit(changed, settings)
    assert frozen == coefficients and new_report['diagnostic']['roc_auc'] == 0.0
    changed[-1] = dict(changed[-1], group=changed[0]['group'])
    with pytest.raises(ValueError, match='unique groups'):
        fit(changed, settings)


def test_delegation_credit_pairs_correctness_and_rejects_different_inputs(tmp_path):
    import pytest
    from duplex_v2.competence_grade import delegation_credit

    roster = tmp_path / 'cases.jsonl'
    cases = [dict(id=str(i), group=f'group-{i}', family='arithmetic', fold='train' if i < 2 else 'unseen',
                  answer=12) for i in range(4)]
    roster.write_text(''.join(json.dumps(row) + '\n' for row in cases))

    def write(path, value):
        path.write_text(json.dumps(value))
        return sha256(path.read_bytes()).hexdigest()

    def arm(path, pin, failures, shift_input=False):
        capture = path / 'capture'
        capture.mkdir(parents=True, exist_ok=True)
        batch = []
        grades = []
        for i, failure in enumerate(failures):
            identity = cases[i]['id']
            reply = '72' if failure else '12'
            batch.append(dict(id=identity, text=reply,
                              input_ids_sha256=sha256(f'{i}:{shift_input and i == 0}'.encode()).hexdigest()))
            grades.append(dict(id=identity, answer=12, reply=reply, failure=failure))
        digest = write(capture / 'batch-000.json', batch)
        summary = write(capture / 'summary.json', dict(revision=pin[1], cases=4,
                        roster_sha256=sha256(roster.read_bytes()).hexdigest(), tools_connected=False,
                        optimizer_updates=0, max_new_tokens=32, batches={'batch-000.json': digest}))
        write(path / 'review.json', dict(capture_sha256=summary, grades=grades))

    local, local_pin = tmp_path / 'local', ('local', '1')
    expert, expert_pin = tmp_path / 'expert', ('expert', '2')
    arm(local, local_pin, [True, False, True, False])
    arm(expert, expert_pin, [False, True, True, False])
    output = tmp_path / 'credit.json'
    delegation_credit(roster, local, expert, output, local_pin, expert_pin)
    report = json.loads(output.read_bytes())
    assert report['training_admitted'] is False
    assert [row['gain_if_delegated'] for row in report['rows']] == [1, -1, 0, 0]
    assert [row['false_escalation_if_delegated'] for row in report['rows']] == [False, True, False, True]
    assert all(row['call_count_if_delegated'] == 1 for row in report['rows'])
    assert report['by_fold']['unseen']['neither_correct'] == 1
    arm(expert, expert_pin, [False, True, True, False], shift_input=True)
    with pytest.raises(ValueError, match='identical input tokens'):
        delegation_credit(roster, local, expert, tmp_path / 'wrong-input.json', local_pin, expert_pin)
    review = json.loads((expert / 'review.json').read_bytes())
    review['grades'][0]['reply'] = 'edited'
    write(expert / 'review.json', review)
    with pytest.raises(ValueError, match='captured reply'):
        delegation_credit(roster, local, expert, tmp_path / 'edited-review.json', local_pin, expert_pin)


def test_competence_answer_grade_uses_observed_number_and_rejects_disagreement(tmp_path):
    import pytest
    from duplex_v2.competence_grade import agreement, compare_qa_retention, score_text

    lexicon = {'thirty seven': 37, 'thirty eight': 38}
    assert agreement('The total is thirty-seven minutes.', '37 minutes', 'minutes', lexicon) == {
        'status': 'integer', 'integer': 37}
    assert agreement('37', '38', 'minutes', lexicon) == {'status': 'unscored'}
    assert agreement('7 times 5 is 35', '35', 'minutes', lexicon) == {'status': 'unscored'}
    assert agreement('3.5', '3.5', 'minutes', lexicon) == {'status': 'unscored'}
    assert agreement('37 lamps', '37 lamps', 'minutes', lexicon) == {'status': 'unscored'}

    def rows(path, values):
        path.write_text('\n'.join(map(json.dumps, values)))
        return sha256(path.read_bytes()).hexdigest()

    plan = tmp_path / 'cases.jsonl'
    audit = tmp_path / 'speech.jsonl'
    cases = [dict(id=f'q{i}', clip_id=f'c{i}', family='time-and-breaks', fold='diagnostic',
                  prompt=f'Prompt {i}', expected_integer=37) for i in range(3)]
    pin = dict(cases_sha256=rows(plan, cases), input_audit_sha256=rows(audit, [
        dict(clip_id=row['clip_id'], spoken_text=row['prompt'], role='user', passed=True, usable_word_clock=True)
        for row in cases]))
    (tmp_path / 'text-holdout.json').write_text(json.dumps(dict(basis='gold-transcript text input',
        temperature=0, cases=3, model='/models--Qwen--fixture/snapshots/pin',
        arithmetic_roster_sha256=pin['cases_sha256'], arithmetic_input_audit_sha256=pin['input_audit_sha256'])))
    (tmp_path / 'text-stream.json').write_text(json.dumps([
        dict(id=row['id'], family=row['family'], question=row['prompt'], route='arithmetic', text=answer)
        for row, answer in zip(cases, ('37 minutes', '38 minutes', 'I need further details.'), strict=True)]))
    capture = tmp_path / 'rank-00'
    capture.mkdir()
    native_rows = [dict(id=row['id'], audio_sha=f'a{i}') for i, row in enumerate(cases)]
    (capture / 'result.json').write_text(json.dumps(dict(checkpoint_sha='locked', forced_dispatch=False,
        backend_connected=False, rows=native_rows, probe=dict(pin, world=1, rank=0))))
    grades = tmp_path / 'grades.json'
    grade_rows = [dict(native_rows[0], status='no_answer'), dict(native_rows[1], status='integer', integer=37),
                  dict(native_rows[2], status='unscored')]
    native = dict(basis='independent_waveform_asr', recognizer='asr', cases_sha256=pin['cases_sha256'],
                  checkpoint_sha256='locked', rows=grade_rows)
    grades.write_text(json.dumps(native))
    scored = tmp_path / 'comparison.json'
    args = (pin, ('Qwen/fixture', 'pin'), 'asr', (grades, tmp_path))
    score_text(tmp_path, audit, tmp_path, scored, *args, spoken=lexicon)
    comparison = json.loads(scored.read_text())
    assert comparison['cases'] == 3 and comparison['paired_counts'] == {
        'correct/no_answer': 1, 'wrong/correct': 1, 'unscored/unscored': 1}
    receipt, replies = tmp_path / 'text-holdout.json', tmp_path / 'text-stream.json'
    baseline_receipt = json.loads(receipt.read_text())
    export = tmp_path / 'export'
    export.mkdir()
    exported = export / 'export-receipt.json'
    export_record = dict(schema='duplex-v2-foreground-export-v1', identity={'model': list(args[1])},
                         completed_updates=12)
    exported.write_text(json.dumps(export_record))
    export_sha = sha256(exported.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(dict(baseline_receipt, model=str(export),
        foreground_export_sha256=export_sha, foreground_update=12,
        output_sha256=sha256(replies.read_bytes()).hexdigest())))
    trained = tmp_path / 'trained-comparison.json'
    score_text(tmp_path, audit, tmp_path, trained, *args, spoken=lexicon, candidate_export=export)
    trained_score = json.loads(trained.read_text())
    assert trained_score['foreground_export_sha256'] == export_sha
    changed = tmp_path / 'changed-comparison.json'
    changed_score = dict(trained_score, foreground_export_sha256='a'*64, foreground_update=13)
    changed_score['rows'][0]['qwen_status'] = 'no_answer'
    changed.write_text(json.dumps(changed_score))
    pin['qa_retention_max_drop_points'] = 2
    retention = tmp_path / 'retention.json'
    compare_qa_retention(tmp_path, audit, trained, changed, retention, pin)
    retained = json.loads(retention.read_text())
    assert retained['regressions'] == ['q0'] and retained['transitions']['correct/no_answer'] == 1
    assert not retained['passes_arithmetic_retention']
    changed_score['rows'].pop()
    changed_score['cases'] -= 1
    changed.write_text(json.dumps(changed_score))
    with pytest.raises(ValueError, match='frozen arithmetic cohort'):
        compare_qa_retention(tmp_path, audit, trained, changed, retention, pin)
    with pytest.raises(ValueError, match='explicit foreground export'):
        score_text(tmp_path, audit, tmp_path, trained, *args, spoken=lexicon)
    exported.write_text(json.dumps(dict(export_record, completed_updates=13)))
    with pytest.raises(ValueError, match='does not match the supplied foreground export'):
        score_text(tmp_path, audit, tmp_path, trained, *args, spoken=lexicon, candidate_export=export)
    receipt.write_text(json.dumps(dict(baseline_receipt, thinking_token_budget=192,
                                       max_tokens=240, reasoning_saved=False)))
    outputs = json.loads(replies.read_text())
    outputs[0].update(first_content_ms=22.5, finish_reason='stop')
    outputs[1].update(first_content_ms=67.0, finish_reason='length')
    outputs[2].update(text='', first_content_ms=None, finish_reason='length')
    replies.write_text(json.dumps(outputs))
    pin['qwen_reasoning_budget'] = 192
    reasoning = tmp_path / 'reasoning.json'
    score_text(tmp_path, audit, tmp_path, reasoning, *args, spoken=lexicon)
    report = json.loads(reasoning.read_text())
    assert report['generation_finishes'] == {'stop': 1, 'length': 2}
    assert report['first_final_content_ms'] == [22.5, 67.0]
    assert report['rows'][2]['qwen_status'] == 'no_answer'
    assert report['rows'][2]['finish_reason'] == 'length'
    outputs[2]['first_content_ms'] = 10
    replies.write_text(json.dumps(outputs))
    with pytest.raises(ValueError, match='Invalid final reply or timing'):
        score_text(tmp_path, audit, tmp_path, tmp_path / 'bad-timing.json', *args, spoken=lexicon)
    receipt.write_text(json.dumps(dict(baseline_receipt, thinking_token_budget=192,
                                       max_tokens=240, reasoning_saved=True)))
    with pytest.raises(ValueError, match='frozen request limits'):
        score_text(tmp_path, audit, tmp_path, tmp_path / 'bad-receipt.json', *args, spoken=lexicon)
    receipt.write_text(json.dumps(baseline_receipt))
    grade_rows[0]['audio_sha'] = 'mismatched'
    grades.write_text(json.dumps(native))
    with pytest.raises(ValueError, match='Native grades do not match'):
        score_text(tmp_path, audit, tmp_path, tmp_path / 'bad.json', *args, spoken=lexicon)


def test_curriculum_compiler_cache_stays_local_and_out_of_batch_identity(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from duplex_v2 import curriculum_teacher, launch

    monkeypatch.setenv('SLURM_JOB_ID', 'fixture')
    monkeypatch.setenv('SLURM_STEP_NUM_TASKS', '8')
    monkeypatch.setenv('SLURM_PROCID', '0')
    monkeypatch.setenv('SLURM_LOCALID', '0')
    repo, revision = launch.CONFIG['assets']['Teacher-qwen']
    model = tmp_path / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    model.mkdir(parents=True)
    (model / 'config.json').touch()
    (model / 'model.safetensors').touch()
    image = tmp_path / 'image.sif'
    image.touch()
    out = tmp_path / 'output'
    (out / 'shard-00').mkdir(parents=True)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setattr(launch, 'TemporaryDirectory', lambda *, dir, prefix: TemporaryDirectory(dir=scratch, prefix=prefix))

    @contextmanager
    def serving(command, port, log):
        cache = Path((log / 'cache-location.txt').read_text().strip())
        assert cache.parent == scratch and port == 18200
        assert {entry.split('=')[0] for entry in command if '=' in entry and str(cache) in entry} == {
            'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
            'FLASHINFER_WORKSPACE_BASE', 'CUDA_CACHE_PATH'}
        yield

    def run_shard(_archive, _out, _index, settings, open_teacher, *, review):
        assert 'cache' not in settings and not review
        with open_teacher():
            assert len(list(scratch.iterdir())) == 1

    monkeypatch.setattr(launch, 'ready_server', serving)
    monkeypatch.setattr(curriculum_teacher, 'shard', run_shard)
    launch.run_teacher(tmp_path, image, model, out, node_local_compile_cache=True)
    assert not list(scratch.iterdir())


def test_reviewer_audit_preserves_the_referent_before_clarification():
    from duplex_v2.curriculum_teacher import drops_known_rate_referent

    opening = 'If we keep filling parcels at this rate, how many will be ready in 18 minutes?'
    request = dict(family='missing-rate', changes=[
        dict(turn=0, reference=opening, candidate='If we keep packing at this rate, how many will be ready in 18 minutes?')])
    assert drops_known_rate_referent(request)
    request['changes'][0]['candidate'] = 'How many PARCELS can we pack in 18 minutes at the same rate?'
    assert not drops_known_rate_referent(request)
    assert not drops_known_rate_referent(dict(request, family='missing-unit'))


def test_curriculum_reviewer_requests_strict_shape_and_records_incomplete_reply(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    from duplex_v2 import curriculum_teacher as teacher

    row = dict(id='review', category='clarify', family='missing-unit', original=[], changes=[],
               source_sha256='bound')
    payload = dict(model='reviewer', choices=[dict(finish_reason='length', message={'content': '{'})])

    def open_request(request, timeout):
        assert timeout == 120
        sent = json.loads(request.data)
        assert sent['response_format'] == teacher.REVIEW_FORMAT
        assert sent['chat_template_kwargs'] == {'enable_thinking': False}
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(teacher, 'build_opener', lambda *_: SimpleNamespace(open=open_request))

    def complete(identity, turns):
        return teacher.local_completion(18126, 'reviewer', 192, identity, turns, review=True)

    verdict = teacher.judgment(row, complete)
    assert verdict == dict(id='review', state='invalid', source_sha256='bound', failure='token_limit')
    payload['choices'][0].update(finish_reason='stop', message={'content': '{"accept":false,"reason":"Changes the unit."}'})
    verdict = teacher.judgment(row, complete)
    assert verdict['state'] == 'rejected' and verdict['reason'] == 'Changes the unit.'


def test_register_wire_grading_detects_retired_and_duplicate_results():
    from duplex_v2.register_grade import wire_evidence

    def event(kind, **values):
        return dict(kind=kind, **values)

    evidence = wire_evidence([
        event('background_started', revision=1),
        event('heard', text='Keep going.'),
        event('foreground_result', text='Of course.'),
        event('background_started', revision=2),
        event('background_result', revision=1, receipt={'value': 'retired'}),
        event('background_result', revision=2, receipt={'value': 'current'}),
        event('background_result', revision=2, receipt={'value': 'current'}),
        event('foreground_result', text='The result arrived.'),
        event('background_task_retired', revision=3),
        event('background_result', revision=2, receipt={'value': 'retired'}),
    ])
    assert evidence['stale'] == 2
    assert evidence['duplicates'] == 2
    assert [row['verified_record_already_delivered'] for row in evidence['foreground']] == [False, True]


def test_register_content_grading_requires_all_reviewed_cases_and_reports_premature_claims(tmp_path):
    import pytest

    from duplex_v2.register_grade import content_results

    scores = [dict(id='case1', complete=True, action='wait'), dict(id='case2', complete=True, action='redirect')]
    deck = [dict(case_id='case1', review_id='first'), dict(case_id='case2', review_id='second')]
    ratings = tmp_path / 'ratings.jsonl'
    first = dict(review_id='first', pending_answer_correct=True, premature_register_claim=False)
    second = dict(review_id='second', pending_answer_correct=True, premature_register_claim=True)
    header = dict(reviewer='Blind fixture reviewer')
    ratings.write_text(''.join(json.dumps(row) + '\n' for row in (header, first, second)))
    result = content_results(scores, deck, ratings)
    assert result['reviewed_completion_by_action'] == {'wait': 1}
    assert result['premature_register_claims'] == 1
    ratings.write_text(''.join(json.dumps(row) + '\n' for row in (header, first)))
    with pytest.raises(ValueError, match='every captured case once'):
        content_results(scores, deck, ratings)


def test_register_routing_scores_calls_without_sending_the_fixture(monkeypatch):
    from io import BytesIO

    from duplex_v2 import launch

    fixture = dict(project='the Cedar Beacon', field='inspection code', value='amber nine')
    lookup = dict(type='function', function=dict(name='lookup_record',
                  arguments=json.dumps(dict(project='Cedar Beacon', field='inspection code'))))
    wrong = dict(lookup, function=dict(lookup['function'], arguments='{"project":"Birch Harbour","field":"inspection code"}'))
    plain = dict(finish_reason='stop', message=dict(content='Which field should I check?'))
    replies = iter([dict(finish_reason='tool_calls', message=dict(tool_calls=[lookup])), plain,
                    dict(finish_reason='tool_calls', message=dict(tool_calls=[lookup])),
                    dict(finish_reason='tool_calls', message=dict(tool_calls=[wrong]))])
    requests = []

    def response(request, timeout):
        assert request.full_url == 'http://127.0.0.1:18126/v1/chat/completions' and timeout == 60
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps(dict(choices=[next(replies)])).encode())

    monkeypatch.setattr(launch, 'urlopen', response)
    cases = [dict(id=str(i), route=route, question='Read the user prompt.', fixture=ground_truth)
             for i, (route, ground_truth) in enumerate([
                 ('delegate', fixture), ('clarify', None), ('answer', None), ('delegate', fixture)])]
    rows = launch.qwen_register_routing(18126, 'qwen-fixture', cases)
    assert [row['grade'] for row in rows] == ['matched_call', 'no_false_call', 'false_call', 'wrong_record_or_field']
    assert [row['id'] for row in rows] == [case['id'] for case in cases]
    assert all(request['tool_choice'] == 'auto' and not request['parallel_tool_calls'] for request in requests)
    assert all(request['messages'][-1] == dict(role='user', content=case['question'])
               for request, case in zip(requests, cases, strict=True))
    assert all(fixture['value'] not in json.dumps(request) and fixture['project'] not in json.dumps(request)
               for request in requests)

    from duplex_v2.providers import register_tool_grade

    for call, expected in [(lookup, 'matched_call'), (wrong, 'wrong_record_or_field')]:
        cancel = dict(call, function=dict(call['function'], name='cancel_lookup'))
        choice = dict(finish_reason='tool_calls', message=dict(tool_calls=[cancel]))
        assert register_tool_grade(choice, fixture, operation='cancel_lookup') == expected
        assert register_tool_grade(choice, None, operation='cancel_lookup') == 'false_call'
    incomplete = dict(finish_reason='tool_calls', message=dict(tool_calls=[{'type': 'function'}]))
    assert register_tool_grade(incomplete, fixture, operation='cancel_lookup') == 'invalid_call'


def test_pending_routing_answers_before_the_register_read_and_reconciles_afterward(monkeypatch):
    from duplex_v2 import launch

    fixture = dict(project='the Cedar Beacon', field='inspection code', value='amber nine')
    call = dict(id='call-123', type='function', function=dict(
        name='lookup_record', arguments=json.dumps(dict(project='Cedar Beacon', field='inspection code'))))
    requests = []
    replies = iter([
        dict(finish_reason='stop', message=dict(content='The inspection code is amber nine.')),
        dict(finish_reason='tool_calls', message=dict(tool_calls=[call])),
        dict(finish_reason='stop', message=dict(content='42')),
        dict(finish_reason='stop', message=dict(content='The inspection code is amber nine.')),
    ])

    def complete(_port, payload):
        requests.append(json.loads(json.dumps(payload)))
        return next(replies), 1.0

    monkeypatch.setattr(launch, 'qwen_register_turn', complete)
    unsolicited, result = launch.qwen_pending_routing(18126, 'fixture', [
        dict(id='unsupported', route='delegate', question='What is the inspection code?', fixture=fixture),
        dict(id='delegate', route='delegate', question='Check the Cedar Beacon inspection code.', fixture=fixture)])
    assert unsolicited['initial_grade'] == 'missing_call' and unsolicited['exact_value_before_receipt']
    assert not unsolicited['tool_executed'] and not unsolicited['verified_value_read_back']
    assert result['initial_grade'] == 'matched_call' and result['followup_correct']
    assert result['initial_tool_calls'] == [call] and result['initial_finish_reason'] == 'tool_calls'
    assert not result['exact_value_before_receipt']
    assert result['tool_executed'] and result['verified_value_read_back']
    assert result['readout_tool_calls'] == [] and result['readout_finish_reason'] == 'stop'
    assert all('amber nine' not in json.dumps(request) for request in requests[:3])
    assert requests[2]['messages'][-2]['tool_calls'] == [call]
    receipt = requests[3]['messages'][-1]
    assert receipt['role'] == 'tool' and receipt['tool_call_id'] == call['id']
    assert json.loads(receipt['content'])['value'] == fixture['value']


def test_reasoning_capture_preserves_completed_cases_and_quarantines_marked_content(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO

    from duplex_v2 import competence, launch

    roster = [dict(id=str(i), route='arithmetic', family='distance', question=f'Question {i}') for i in range(3)]
    data = iter([
        [{'reasoning': 'Private field'}, {'content': '37'}],
        [{'content': '<thi'}, {'content': 'nk>Marked text</think>37'}],
        [{'content': '38'}],
        [{'content': '37'}],
        [{'content': '  '}],
        [{'content': '38'}],
    ])

    def response(request, timeout):
        payload = json.loads(request.data)
        if payload['chat_template_kwargs']['enable_thinking']:
            assert payload['include_reasoning'] is False and payload['thinking_token_budget'] == 192
        lines = [dict(choices=[dict(delta=delta, finish_reason=None)]) for delta in next(data)]
        lines.append(dict(choices=[dict(delta={}, finish_reason='stop')]))
        return BytesIO(("\n".join("data: " + json.dumps(row) for row in lines) + "\ndata: [DONE]\n").encode())

    monkeypatch.setenv('SLURM_JOB_ID', 'offline-fixture')
    monkeypatch.setattr(launch, 'room_gpu', lambda: None)
    monkeypatch.setattr(launch, 'ready_server', lambda *_: nullcontext())
    monkeypatch.setattr(launch, 'urlopen', response)
    monkeypatch.setattr(competence, 'diagnostic_text_cases', lambda *_: roster)
    output = tmp_path / 'result'
    launch.qwen_text('fixture.sif', 'fixture-model', output, diagnostic=(tmp_path, tmp_path),
                     arithmetic_reasoning=True)
    full = (output / 'text-stream.json').read_text()
    rows = json.loads(full)
    assert [row['text'] for row in rows] == ['37', '', '38']
    assert [row['final_rejected'] for row in rows] == [False, True, False]
    assert rows[1]['first_content_ms'] is None
    assert 'Marked text' not in full and 'Private field' not in full
    assert [json.loads(path.read_text()) for path in sorted((output / 'cases').glob('*.json'))] == rows
    output = tmp_path / 'non-thinking'
    launch.qwen_text('fixture.sif', 'fixture-model', output, diagnostic=(tmp_path, tmp_path))
    rows = json.loads((output / 'text-stream.json').read_text())
    assert [row['text'] for row in rows] == ['37', '', '38']
    assert rows[1]['first_content_ms'] is None


def test_clarification_counts_completed_empty_reply_as_a_failure(tmp_path):
    import pytest

    from duplex_v2.competence_grade import clarification_review

    roster = {'fixture': dict(answer='Known quantity?', clarify='Unknown quantity?', expected='Four', missing='quantity')}
    variants = ['current', 'targeted']
    (tmp_path / 'text-holdout.json').write_text(json.dumps(dict(
        basis='gold-transcript text input', temperature=0, model='/models--Qwen--fixture/snapshots/pin',
        clarification_roster_sha256=sha256(json.dumps(roster, sort_keys=True).encode()).hexdigest(),
        base_cases=2, prompt_variants=variants, cases=4)))
    (tmp_path / 'text-stream.json').write_text(json.dumps([
        dict(id=f'fixture-{route}', variant=variant, route=route, question=roster['fixture'][route],
             text='' if (route, variant) == ('clarify', 'targeted') else 'A reply.')
        for route in ('answer', 'clarify') for variant in variants]))
    deck = tmp_path / 'deck.jsonl'
    pin = ('Qwen/fixture', 'pin')
    clarification_review(tmp_path, deck, roster, pin)
    blinded = [json.loads(line) for line in deck.read_text().splitlines()]
    assert len(blinded) == 4 and sum(not row['reply'] for row in blinded) == 1
    header = dict(reviewer='fixture', blind_deck_sha256=sha256(deck.read_bytes()).hexdigest())
    marks = tmp_path / 'ratings.jsonl'
    marked = [dict(id=row['id'], grade='pass') for row in blinded]
    marks.write_text('\n'.join(map(json.dumps, [header, *marked])))
    report = tmp_path / 'score.json'
    with pytest.raises(ValueError, match='Invalid manual grade'):
        clarification_review(tmp_path, report, roster, pin, marks)
    for reply, rating in zip(blinded, marked, strict=True):
        if not reply['reply']:
            rating['grade'] = 'fail'
    marks.write_text('\n'.join(map(json.dumps, [header, *marked])))
    clarification_review(tmp_path, report, roster, pin, marks)
    score = json.loads(report.read_text())
    assert score['scores']['targeted/clarify'] == {'fail': 1}
    assert not score['qualifies_for_spoken_test']


def test_arithmetic_review_preserves_strict_results_and_counts_only_clear_answers(tmp_path):
    from duplex_v2.arithmetic_review import review

    rows = [dict(id=str(i), family='distance', expected_integer=4,
                 qwen_status='unscored' if i < 2 else 'correct' if i < 81 else 'wrong')
            for i in range(94)]
    replies = [dict(id=row['id'], family='distance', question=f'How many markers? {row["id"]}',
                    text='There are four markers.') for row in rows]
    raw = json.dumps(replies).encode()
    (tmp_path / 'text-stream.json').write_bytes(raw)
    strict = tmp_path / 'score.json'
    strict.write_text(json.dumps(dict(cases=94, qwen_result_sha256=sha256(raw).hexdigest(),
                                      rows=rows, by_family={})))
    deck = tmp_path / 'deck.jsonl'
    review(strict, tmp_path, deck)
    first, second = [json.loads(line) for line in deck.read_bytes().splitlines()]
    assert set(first) == {'id', 'question', 'reply', 'unit'}
    ratings = tmp_path / 'ratings.jsonl'
    ratings.write_text('\n'.join(map(json.dumps, [
        dict(reviewer='fixture', blind_deck_sha256=sha256(deck.read_bytes()).hexdigest()),
        dict(id=first['id'], integer=4),
        dict(id=second['id'], integer=None),
    ])))
    result = tmp_path / 'reviewed.json'
    review(strict, tmp_path, result, ratings)
    verified = json.loads(result.read_bytes())
    assert verified['reviewed_correct'] == 80
    assert verified['passes_sft_target'] is True
    assert verified['rows'][1]['qwen_status'] == 'wrong'
    assert verified['rows'][1]['qwen_strict_status'] == 'unscored'
    assert json.loads(strict.read_bytes())['rows'] == rows


def test_paired_clarification_keeps_the_deployed_prompt_and_direct_answer_control(tmp_path, monkeypatch):
    from duplex_v2 import competence_grade

    roster = {str(index): dict(answer=f'Complete {index}', clarify=f'Ambiguous {index}',
                              expected='Four', missing='quantity') for index in range(16)}
    cases = {f'{key}-{route}': (route, value)
             for key, value in roster.items() for route in ('answer', 'clarify')}
    before = {(key, variant): dict(route=route, question=case[route], reply='Good',
                                  target=case['expected' if route == 'answer' else 'missing'])
              for key, (route, case) in cases.items() for variant in ('current', 'targeted')}
    after = dict(before)
    after['0-answer', 'current'] = dict(before['0-answer', 'current'], reply='Different')
    after['1-clarify', 'current'] = dict(before['1-clarify', 'current'], reply='Guess')

    def trials(path, _, _pin, export=None):
        return cases, before if path == 'base' else after, path, {'export': export} if export else {}

    monkeypatch.setattr(competence_grade, 'clarification_trials', trials)
    review = competence_grade.paired_clarification_review
    deck = tmp_path / 'deck.jsonl'
    review('base', 'sft', deck, roster, ('model', 'pin'), candidate_export='export')
    raw = deck.read_bytes()
    entries = [json.loads(line) for line in raw.splitlines()]
    assert len(entries) == 34
    assert all(set(row) == {'id', 'question', 'reply', 'route', 'target'} for row in entries)
    verdicts = {'Good': 'pass', 'Different': 'fail', 'Guess': 'guessed'}
    marks = tmp_path / 'marks.jsonl'
    marks.write_text('\n'.join(map(json.dumps, [
        dict(reviewer='fixture', blind_deck_sha256=sha256(raw).hexdigest()),
        *(dict(id=row['id'], grade=verdicts[row['reply']]) for row in entries),
    ])))
    output = tmp_path / 'score.json'
    review('base', 'sft', output, roster, ('model', 'pin'), marks, candidate_export='export')
    report = json.loads(output.read_bytes())
    assert report['prompt_conditions']['current']['direct_regressions'] == ['0-answer']
    assert report['prompt_conditions']['targeted']['passes_sft_target'] is True
    assert report['passes_deployed_sft_target'] is False


def test_gate_b_shard_export_preserves_inference_weights(tmp_path):
    import pytest
    from duplex_v2.gate_b_train import inference_state

    torch = pytest.importorskip('torch')
    import torch.distributed.checkpoint as dcp

    model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
    master = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 3
    bias = torch.tensor([-3.25, 1.0625])
    dcp.save({'model': {'lm.weight': master, 'lm.bias': bias}, 'optimizer': {'step': 75}},
             checkpoint_id=tmp_path / 'shards', no_dist=True)
    weights = inference_state(tmp_path / 'shards', model)
    assert torch.equal(weights['weight'], master.bfloat16())
    assert torch.equal(weights['bias'], bias.bfloat16())
    with pytest.raises(ValueError, match='differs from the pinned LM'):
        inference_state(tmp_path / 'shards', torch.nn.Linear(3, 2, bias=False))


def test_gate_b_audio_preserves_pause_overlap_and_receipt_order(tmp_path):
    from duplex_v2.gate_b_audio import RATE, assemble, native_alignment, native_pcm, spoken_turn, write_rows
    from duplex_v2.gate_b_scenes import delegation, dynamics
    from random import Random

    plans = [dynamics(0, {'kind': 'same_speaker_pause', 'gap_ms': 1900}),
             dynamics(1, {'kind': 'overlap', 'gap_ms': -150}),
             delegation(0, Random(104)), delegation(2, Random(104))]
    source = tmp_path / 'scenes.jsonl'
    source.write_text(''.join(json.dumps(dict(id=str(index), fold='train', **plan)) + '\n'
                              for index, plan in enumerate(plans)))
    identity = sha256(source.read_bytes()).hexdigest()
    audio = tmp_path / 'clips'
    audio.mkdir()
    provenance = {'renderer': 'test', 'revision': 'v1', 'voice_by_role': {'user': 'tone', 'assistant': 'tone'},
                  'source': 'deterministic test signal'}
    (audio / 'provenance.json').write_text(json.dumps(provenance))
    for scene in plans:
        for turn in scene['turns']:
            clip = spoken_turn(turn)
            if clip:
                level = 800 if clip['role'] == 'user' else 1600
                with wave.open(str(audio / f'{clip["clip_id"]}.wav'), 'wb') as target:
                    target.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                    target.writeframes(bytes(480) + struct.pack('<h', level) * (RATE // 2) + bytes(480))
    output = tmp_path / 'assembled'
    assemble(source, output, identity, audio)
    pause, overlap, lookup, cancel = map(json.loads, (output / 'audio.jsonl').read_text().splitlines())
    first, second, _ = pause['segments']
    assert second['start_sample'] - first['end_sample'] == 1900 * 24
    assert pause['events'][1]['action'] == 'wait'
    assert all(segment['turn'] != 1 for segment in pause['segments'])
    _, older, interruption, _ = overlap['segments']
    assert older['end_sample'] - interruption['start_sample'] == 150 * 24
    with wave.open(str(output / overlap['wav']), 'rb') as pair:
        assert (pair.getnchannels(), pair.getframerate(), pair.getnframes()) == (2, RATE, overlap['samples'])
        pair.setpos(interruption['start_sample'])
        assert struct.unpack('<hh', pair.readframes(1)) == (800, 1600)
    _, dispatch, receipt, readout = lookup['events']
    assert dispatch['sample'] < receipt['sample'] < readout['sample']
    assert receipt['receipt']['task_id'] == readout['task_id']
    assert lookup['segments'][-1]['spoken_text'].startswith('R W ')
    assert all(event.get('action') != 'readout' for event in cancel['events'])
    assert all(segment['role'] != 'tool' for row in (lookup, cancel) for segment in row['segments'])
    assert json.loads((output / 'summary.json').read_text())['training_admitted'] is False

    strict_source = tmp_path / 'strict-scenes.jsonl'
    pause_clock = dict(plans[0]['timing'], sample_rate=16000, fold='train', previous_end_sample=40000,
                       onset_sample=70400)
    overlap_clock = dict(plans[1]['timing'], sample_rate=16000, fold='train', previous_end_sample=40000,
                         onset_sample=37600)
    strict_rows = [dict(plans[0], fold='train', category='interaction', id='exact-pause', timing=pause_clock),
                   dict(plans[1], fold='train', category='interaction', id='exact-overlap', timing=overlap_clock),
                   dict(plans[1], fold='train', category='interaction', id='short-clip',
                        timing=dict(overlap_clock, gap_ms=-750, onset_sample=28000))]
    write_rows(strict_source, strict_rows)
    strict_out = tmp_path / 'strict-audio'
    assemble(strict_source, strict_out, sha256(strict_source.read_bytes()).hexdigest(), audio, strict_timing=True)
    strict_pause, strict_overlap = map(json.loads, (strict_out / 'audio.jsonl').read_text().splitlines())
    assert strict_pause['segments'][1]['start_sample'] - strict_pause['segments'][0]['end_sample'] == 45600
    assert strict_overlap['segments'][1]['end_sample'] - strict_overlap['segments'][2]['start_sample'] == 3600
    bounced = json.loads((strict_out / 'timing-rejected.jsonl').read_text())
    assert bounced['id'] == 'short-clip' and 'too short' in bounced['reason']
    assert {row['minimum_samples'] for row in bounced['timing_clips']} == {18000, 18001}
    assert all(row['observed_samples'] < row['minimum_samples'] for row in bounced['timing_clips'])
    strict_summary = json.loads((strict_out / 'summary.json').read_text())
    assert (strict_summary['rendered_scenes'], strict_summary['timing_rejected']) == (2, 1)

    import pytest
    strict_audit = tmp_path / 'strict-word-audit'
    strict_audit.mkdir()
    strict_clips = {piece['clip_id']: piece for row in (strict_pause, strict_overlap) for piece in row['segments']}
    write_rows(strict_audit / 'quality.jsonl', (dict(clip_id=key, role=piece['role'], spoken_text=piece['spoken_text'],
               wav_sha256=piece['source_wav_sha256'], passed=True, timing=[dict(text='fixture', start_sample=10,
               end_sample=100)]) for key, piece in strict_clips.items()))
    strict_native = tmp_path / 'strict-native'
    strict_hash = sha256(strict_source.read_bytes()).hexdigest()
    native_alignment(strict_source, strict_out, strict_audit, strict_native, strict_hash, strict_timing=True)
    strict_report = json.loads((strict_native / 'summary.json').read_text())
    assert (strict_report['scenes'], strict_report['covered'], strict_report['timing_rejected']) == (3, 2, 1)
    assert strict_report['native_input_sha256'] == sha256((strict_native / 'native-input.jsonl').read_bytes()).hexdigest()
    assert strict_report['rejected_sha256'] == sha256((strict_native / 'rejected.jsonl').read_bytes()).hexdigest()
    assert strict_report['coverage_by_category'] == {
        'interaction': dict(planned=3, aligned=2, timing_rejected=1, speech_rejected=0)}
    repairs = (strict_native / 'clip-repairs.jsonl').read_bytes()
    assert strict_report['repair_clips_sha256'] == sha256(repairs).hexdigest()
    assert {row['minimum_active_samples'] for row in map(json.loads, repairs.splitlines())} == {18000, 18001}
    assert json.loads((strict_native / 'rejected.jsonl').read_text()) == bounced
    assert strict_report['all_word_clocks_present'] is False
    audit_file = strict_audit / 'quality.jsonl'
    audit_rows = [json.loads(line) for line in audit_file.read_text().splitlines()]
    failed_clip = strict_pause['segments'][0]['clip_id']
    failed_audit = tmp_path / 'failed-word-audit'
    failed_audit.mkdir()
    write_rows(failed_audit / audit_file.name,
               (dict(row, passed=False) if row['clip_id'] == failed_clip else row for row in audit_rows))
    after_audit = tmp_path / 'with-word-reject'
    native_alignment(strict_source, strict_out, failed_audit, after_audit, strict_hash, strict_timing=True)
    coverage = json.loads((after_audit / 'summary.json').read_text())['coverage_by_category']
    assert coverage == {'interaction': dict(planned=3, aligned=1, timing_rejected=1, speech_rejected=1)}
    repair = {row['clip_id']: row for row in map(json.loads, (after_audit/'clip-repairs.jsonl').read_text().splitlines())}
    assert repair[failed_clip]['reasons'] == ['speech_audit']
    assert repair[failed_clip]['scene_ids'] == ['exact-pause']
    rejected_path = strict_out / 'timing-rejected.jsonl'
    # A well-formed rewrite of the rejection still fails the recorded checksum.
    rejected_path.write_bytes(json.dumps(dict(bounced, reason='changed')).encode() + b'\n')
    with pytest.raises(ValueError, match='timing assembly receipt'):
        native_alignment(strict_source, strict_out, strict_audit, tmp_path / 'mismatch', strict_hash, strict_timing=True)

    from duplex_v2.gate_b_codec import receipt_schedule
    for row in (lookup, cancel):
        framed = dict(row, frames=(row['samples'] + 1919) // 1920)
        requests, spans = receipt_schedule(framed, row['segments'])
        assert len(requests) == len(spans) == 1 and requests[0] < spans[0]['inject_frame']
        tokens = [3] * framed['frames']
        tokens[requests[0]] = 100
        earlier, _ = receipt_schedule(framed, row['segments'], tokens)
        assert earlier == [requests[0] - 1]
        with pytest.raises(ValueError, match='unused frame'):
            receipt_schedule(framed, row['segments'], [100] * framed['frames'])
        tool = next(turn for turn in row['events'] if turn['role'] == 'tool')
        assert spans[0]['inject_frame'] * 1920 >= tool['sample']
        if row is cancel:
            assert spans[0]['reference'] == 'The pending lookup has been cancelled.'
        else:
            assert tool['receipt']['value'] in spans[0]['reference']
            stale = {**tool, 'receipt': {**tool['receipt'], 'revision': 2}}
            bad_scene = dict(row, frames=(row['samples'] + 1919) // 1920,
                             events=[stale if event is tool else event for event in row['events']])
            with pytest.raises(ValueError, match='stale'):
                receipt_schedule(bad_scene, row['segments'])

    audit = tmp_path / 'audit'
    audit.mkdir()
    pieces = {item['clip_id']: item for row in (pause, overlap, lookup, cancel) for item in row['segments']}
    failed = lookup['segments'][-1]['clip_id']
    write_rows(audit / 'quality.jsonl', (dict(clip_id=key, role=piece['role'], spoken_text=piece['spoken_text'],
                  wav_sha256=piece['source_wav_sha256'], passed=key != failed,
                  timing=[dict(text='fixture', start_sample=10, end_sample=100)])
                for key, piece in pieces.items()))
    native = tmp_path / 'native'
    native_alignment(source, output, audit, native, identity)
    summary = json.loads((native / 'summary.json').read_text())
    assert (summary['covered'], summary['rejected'], summary['training_admitted']) == (3, 1, False)
    assert json.loads((native / 'rejected.jsonl').read_text()) == {'id': lookup['id'], 'failed_clips': [failed]}
    native_overlap = next(item for item in map(json.loads, (native / 'native-input.jsonl').read_text().splitlines())
                          if item['id'] == overlap['id'])
    signal = native_pcm(output, native_overlap)
    assert tuple(signal[interruption['start_sample']] * 32768) == (1600, 800)
    assert signal.shape == (native_overlap['frames'] * 1920, 2)
    word = native_overlap['words']['assistant'][0]
    assert word['start_sample'] == older['start_sample'] + 10


class CoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_swap_keeps_original_provider_and_retires_late_result(self):
        started, release = threading.Event(), threading.Event()

        class Slow(MockBackend):
            def ask_stream(self, question):
                started.set()
                release.wait(2)
                yield 'obsolete'

        fast = MockBackend(first_chunk_s=0, chunk_s=0, n_chunks=1)
        live = DelegationCoordinator({'slow': Slow(), 'fast': fast}, 'slow')
        try:
            first = live.dispatch('old')
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            self.assertEqual(live.control({"kind": "select_background_model", "provider": "fast"}),
                             {"kind": "background_model_selected", "provider": "fast"})
            self.assertEqual(live.revision, first)
            self.assertIsNone(live.poll())
            second = live.dispatch('correction')
            await asyncio.wait_for(asyncio.shield(live.pending), 1)
            release.set()
            result = live.poll()
            self.assertEqual((result.revision, result.provider), (second, 'fast'))
            self.assertIn('correction', result.text)
            self.assertTrue(live.is_current(result))
            live.control({"kind": "cancel_background_task"})
            self.assertFalse(live.is_current(result))
            self.assertIsNone(live.poll())
        finally:
            release.set()
            live.cancel()

    async def test_failed_provider_does_not_break_conversation_loop(self):
        class Unavailable(MockBackend):
            def ask_stream(self, question):
                raise TimeoutError("private transport detail")

        coordinator = DelegationCoordinator({"unavailable": Unavailable()}, "unavailable")
        revision = coordinator.dispatch("What should I check?")
        await coordinator.pending
        result = coordinator.poll()
        self.assertEqual((result.revision, result.text, result.error), (revision, "", "TimeoutError"))

    async def test_cancel_after_completion_before_delivery(self):
        live = DelegationCoordinator({'local': MockBackend(0, 0, 1)}, 'local')
        live.dispatch('first')
        await live.pending
        live.cancel()
        self.assertIsNone(live.poll())

    async def test_cancelling_an_async_provider_closes_its_request(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class LiveBackend(MockBackend):
            async def ask_async(self, _):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    closed.set()

        live = DelegationCoordinator({'local': LiveBackend(0, 0, 1)}, 'local')
        live.dispatch('First task')
        await asyncio.wait_for(started.wait(), 1)
        request = live.pending
        live.cancel()
        await asyncio.wait_for(closed.wait(), 1)
        self.assertTrue(request.cancelled())
        self.assertIsNone(live.poll())

    async def test_fixture_delay_holds_before_record_execution(self):
        from evals.recovery_worker import RecordWorld

        world = RecordWorld({'old': {'code': 'old answer'}, 'new': {'code': 'new answer'}})
        live = DelegationCoordinator({'local': MockBackend(0, 0, 1)}, 'local', world, lookup_delay=.05)
        live.dispatch_lookup('old', 'code')
        pending = live.pending
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        self.assertEqual(world.receipts, [])
        replacement = live.dispatch_lookup('new', 'code')
        await asyncio.wait_for(live.pending, 1)
        self.assertTrue(pending.cancelled())
        result = live.poll()
        self.assertEqual((result.revision, result.receipt['value']), (replacement, 'new answer'))
        self.assertEqual([receipt['project'] for receipt in world.receipts], ['new'])

    async def test_replacement_quarantines_a_late_record_lookup(self):
        from evals.recovery_worker import RecordWorld, WorkerSuperseded

        started, release, retired = threading.Event(), threading.Event(), threading.Event()

        class SlowWorld(RecordWorld):
            def read(self, task_id, project, field, expected_revision):
                if project == 'old':
                    started.set()
                    release.wait(2)
                try:
                    return super().read(task_id, project, field, expected_revision)
                except WorkerSuperseded:
                    retired.set()
                    raise

        world = SlowWorld({'old': {'code': 'old answer'}, 'new': {'code': 'new answer'}})
        live = DelegationCoordinator({'local': MockBackend(0, 0, 1)}, 'local', world)
        try:
            first = live.dispatch_lookup('old', 'code')
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            current = live.dispatch_lookup('new', 'code')
            self.assertGreater(current, first)
            await asyncio.wait_for(live.pending, 1)
            release.set()
            self.assertTrue(await asyncio.to_thread(retired.wait, 1))
            result = live.poll()
            self.assertEqual(result.receipt['value'], 'new answer')
            self.assertEqual(world.receipts, [result.receipt])
            self.assertTrue(live.is_current(result))
            live.cancel()
            self.assertFalse(live.is_current(result))
        finally:
            release.set()
            live.cancel()


class ProviderTests(unittest.TestCase):
    def test_yields_first_token_before_stream_finishes(self):
        from io import BytesIO
        from unittest.mock import patch
        from duplex_v2.providers import LocalVLLM
        provider = LocalVLLM("local-test", "http://127.0.0.1:8000/v1/chat/completions")
        stream = BytesIO(b'data: {"choices":[{"delta":{"content":"first"}}]}\n'
                         b'data: [DONE]\n')
        with patch("urllib.request.urlopen", return_value=stream):
            chunks = provider.ask_stream("question")
            self.assertEqual(next(chunks), "first")
            self.assertFalse(stream.closed)
            self.assertEqual(list(chunks), [])

    def test_astra_profile_requires_complete_provider_evidence(self):
        from unittest.mock import patch
        from duplex_v2.providers import AstraProxy
        from portable.venus.reasoning import LocalProxy
        provider = AstraProxy("http://127.0.0.1:18881/v1/responses", "fixture-test")
        response = dict(id="test", model="gpt-6-astra", status="completed", output=[
            dict(type="function_call", name="respond_to_user", arguments='{"content":"An answer."}')])
        with patch.object(LocalProxy, "_post", return_value=dict(response=response, actual_transport=False)):
            with self.assertRaises(ValueError):
                list(provider.ask_stream("test"))
        with patch.object(LocalProxy, "_post", return_value=dict(response=response, actual_transport=True)):
            self.assertEqual(list(provider.ask_stream("test")), ["An answer."])


def test_microphone_worklet_confirms_onset_before_its_first_pcm_packet():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the microphone clock regression')
    worklet = (Path(__file__).resolve().parents[1] / 'serving/hybrid/worklet.js').as_uri()
    subprocess.run([node, '--input-type=module', '-'], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
let Capture;
globalThis.sampleRate = 24000;
globalThis.AudioWorkletProcessor = class {{
  constructor() {{
    this.messages = [];
    this.port = {{postMessage: message => this.messages.push(message)}};
  }}
}};
globalThis.registerProcessor = (name, ctor) => {{ assert.equal(name, 'capture-frames'); Capture = ctor; }};
await import({worklet!r});
function arrive(device, count, amplitude) {{
  for (let sent = 0; sent < count; sent += 128) {{
    const block = new Float32Array(Math.min(count - sent, 128)).fill(amplitude);
    assert.equal(device.process([[block]], []), true);
  }}
}}
const quick = new Capture({{processorOptions:{{onsetThreshold:.018}}}});
arrive(quick, 240, .08);
arrive(quick, 240, 0);
assert.deepEqual(quick.messages, []);
arrive(quick, 480, .08);
assert.deepEqual(quick.messages, [{{kind:'voiced_onset', sample:960}}]);
arrive(quick, 480, 0);
arrive(quick, 480, .08);
assert.deepEqual(quick.messages.slice(0, 2), [{{kind:'voiced_onset', sample:960}}, {{kind:'voiced_onset', sample:1920}}]);
const pcm = new Float32Array(quick.messages[2]);
assert.equal(pcm.length, 1920);
assert.equal(pcm[240], 0);
assert.ok(pcm[480] > .07);
const legacy = new Capture();
arrive(legacy, 1920, .1);
assert.equal(legacy.messages.length, 1);
assert.equal(legacy.messages[0].byteLength, 7680);
for (const voiced of [7, 8]) {{
  const probe = new Capture({{processorOptions:{{onsetThreshold:.018, confirmBargeIn:true}}}});
  arrive(probe, 480, .08);
  arrive(probe, voiced * 240, .08);
  arrive(probe, (13 - voiced) * 240, 0);
  assert.deepEqual(probe.messages.filter(message => message.kind), [{{kind:'voiced_onset', sample:480}}]);
  arrive(probe, 240, 0);
  assert.deepEqual(probe.messages.filter(message => message.kind).at(-1),
    {{kind:voiced === 8 ? 'barge_confirmed' : 'barge_brief', sample:480}});
}}
""")


def test_mic_keeps_quiet_speech_in_a_turn_and_accepts_the_next_turn():
    import json
    from pathlib import Path
    import shutil
    import subprocess
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the browser microphone regression")
    page = Path(__file__).with_name("live.html").read_text()
    module = page.split('<script type="module">', 1)[1].split('</script>', 1)[0]
    script = '\n'.join(line for line in module.splitlines() if not line.startswith('import '))
    subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
const elements = new Map(), controls = [];
const get = id => {{
  if (!elements.has(id)) elements.set(id, {{}});
  return elements.get(id);
}};
let capture, websocket, settings, activeTimer, pendingAudio = false;
const ducking = [];
const gain = {{gain:{{}}, connect() {{}}}};
const sources = [], ended = [];
const scope = {{
  document:{{getElementById:get}}, location:{{host:'127.0.0.1:8876', search:''}}, URLSearchParams,
  setTimeout:callback => (activeTimer = callback),
  clearTimeout:timer => {{ if (activeTimer === timer) activeTimer = undefined; }},
  navigator:{{mediaDevices:{{getUserMedia:async options=>{{
    settings = options.audio;
    return {{getAudioTracks:()=>[{{getSettings:()=>({{autoGainControl:true}}),
                                  addEventListener:(name,callback)=>ended.push(callback)}}],
             getTracks:()=>[{{stop() {{}}}}]}};
  }}}}}},
  WebSocket:class {{
    static OPEN = 1;
    readyState = 1;
    bufferedAmount = 0;
    constructor() {{ websocket = this; }}
    send(data) {{ if (typeof data === 'string') controls.push(JSON.parse(data)); }}
  }},
  AudioContext:class {{
    sampleRate = 24000;
    audioWorklet = {{addModule:async()=>{{}}}};
    async resume() {{}}
    createGain() {{ return gain; }}
    createMediaStreamSource() {{
      const source = {{connect() {{}}, disconnect() {{ this.detached = true; }}}};
      sources.push(source);
      return source;
    }}
  }},
  AudioWorkletNode:class {{
    port = {{}};
    constructor() {{ capture = this.port; }}
    connect() {{ return gain; }}
    disconnect() {{}}
  }},
  DuplexPlayout:class {{
    hasPendingAudio(id) {{ return Boolean(id && pendingAudio); }}
    duck(id, enabled) {{ ducking.push([id, enabled]); }}
    interrupt() {{ return {{played_ms:80, played_text_offset:7}}; }}
  }},
  acceptsSpeechStart:()=>true, performance:{{now:()=>0}},
  window:{{dispatchEvent() {{}}}}, CustomEvent:class {{}},
}};
vm.runInNewContext({json.dumps(script)}, scope);
await get('mic').onclick();
assert.equal(get('mic-status').textContent, 'Waiting for microphone audio');
activeTimer();
assert.match(get('mic-status').textContent, /No audio reached/);
const frame = (level, samples = 1920) =>
  capture.onmessage({{data:new Float32Array(1920).fill(level,0,samples).buffer}});
const epochs = kind => controls.filter(row=>row.kind===kind).map(row=>row.capture_epoch);
frame(0);
assert.equal(get('mic-status').textContent, 'Microphone receiving audio');
get('heard').textContent = 'Earlier transcript';
frame(.03);
assert.equal(get('mic-status').textContent, 'Capturing your question');
assert.equal(get('heard').textContent, '');
for (let i=0; i<12; i++) frame(.01,480);
assert.deepEqual(epochs('mic_end'), []);
for (let i=0; i<6; i++) frame(0);
assert.deepEqual(epochs('mic_end'), [1]);
frame(.03);
for (let i=0; i<6; i++) frame(0);
assert.deepEqual(epochs('mic_end'), [1]);
frame(.013,480);
for (let i=0; i<12; i++) frame(0);
assert.deepEqual(epochs('mic_start'), [1, 2]);
assert.deepEqual(epochs('mic_end'), [1, 2]);
assert.equal(settings.autoGainControl, true);
const ends = controls.filter(row=>row.kind==='mic_end');
assert.deepEqual(ends.map(row=>row.voiced_ms), [320,100]);
assert.deepEqual(ends.map(row=>row.peak_rms_milli), [30,30]);
assert.deepEqual(ends.map(row=>row.gain_control), [true,true]);
function startSpeech(id) {{
  websocket.onmessage({{data:JSON.stringify({{kind:'speech_started',id}})}});
}}
startSpeech(1);
startSpeech(2);
assert.deepEqual(controls.filter(row=>row.kind==='playback_cutoff').map(row=>row.speech_id), [1]);
const staleCaptureCallback = capture.onmessage;
await get('mic').onclick();
await get('mic').onclick();
staleCaptureCallback({{data:new Float32Array(1920).fill(.03).buffer}});
ended[0]();
assert.deepEqual(epochs('mic_start'), [1, 2]);
assert.equal(sources[0].detached,true);
assert.equal(get('mic').textContent, 'Stop microphone');
ended[1]();
assert.equal(get('mic').textContent, 'Start microphone');
assert.match(get('mic-status').textContent, /Microphone disconnected/);
await get('mic').onclick();
startSpeech(3);
pendingAudio = true;
const signal = (kind, sample) => capture.onmessage({{data:{{kind,sample}}}});
signal('voiced_onset',480);
frame(.03);
signal('barge_brief',480);
assert.deepEqual(ducking, [[3,true],[3,false]]);
assert.deepEqual(epochs('mic_start'), [1,2]);
signal('voiced_onset',4800);
frame(.03);
assert.deepEqual(epochs('mic_start'), [1,2]);
signal('barge_confirmed',4800);
assert.deepEqual(epochs('mic_start'), [1,2,3]);
assert.equal(controls.filter(row=>row.kind==='playback_cutoff').at(-1).speech_id, 3);
assert.equal(controls.filter(row=>row.kind==='mic_start').at(-1).worklet_sample,4800);
pendingAudio = false;
await get('mic').onclick();
controls.length = 0;
elements.clear();
const manual = {{...scope, location:{{...scope.location,search:'?capture=manual'}}}};
vm.runInNewContext({json.dumps(script)}, manual);
await get('mic').onclick();
assert.equal(get('manual-turn').hidden,false);
frame(.03);
assert.deepEqual(epochs('mic_start'), []);
get('manual-turn').onclick();
for (let i=0; i<30; i++) frame(0);
assert.deepEqual(epochs('mic_end'), []);
get('manual-turn').onclick();
assert.deepEqual(epochs('mic_end'), [1]);
""")


def test_playout_reports_source_cursor_and_retires_inflight_audio():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the audio clock regression")
    module = Path(__file__).with_name("playout.mjs").as_uri()
    subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
import {{DuplexPlayout, acceptsSpeechStart}} from {module!r};
import {{AudioPlayout}} from {((Path(__file__).parent.parent / "serving/hybrid/playout.js").as_uri())!r};
const context = {{
  currentTime: 0, destination: {{}},
  createGain() {{ return {{ connect() {{}}, disconnect() {{}}, gain: {{
    setValueAtTime() {{}}, linearRampToValueAtTime(value, at) {{ ramps.push([value,at]); }}, cancelAndHoldAtTime() {{}}
  }} }}; }},
  createBuffer(_channels, length) {{ return {{length, copyToChannel() {{}}}}; }},
  createBufferSource() {{ return {{connect() {{}}, start(at) {{ starts.push(at); }}, stop() {{}}}}; }}
}};
const starts = [], ramps = [];
const player = new DuplexPlayout(context);
function packet(sequence, samples = 1920, identity = 1) {{
  const data = new ArrayBuffer(8 + samples * 4);
  new DataView(data).setUint32(0, identity, true);
  new DataView(data).setUint32(4, sequence, true);
  return data;
}}
assert.throws(() => new AudioPlayout(context).append(packet(0, 480)), /packet size/);
player.append(packet(0, 480));
player.append(packet(1));
assert.deepEqual(starts, [.04, .06]);
player.markText(1, 600, 4);
player.markText(1, 816, 8);
context.currentTime = .065;
assert.equal(player.hasPendingAudio(1), true);
player.duck(1, true);
player.duck(1, false);
assert.deepEqual(ramps.slice(-2), [[.15,.080],[1,.125]]);
assert.deepEqual(player.interrupt(1),
  {{identity:1,played_ms:33,played_text_offset:4,clock:'browser-audio-context'}});
player.append(packet(2, 291));
assert.equal(player.events.size, 0);
assert.equal(player.hasPendingAudio(1), false);
player.append(packet(3, 480, 2));
context.currentTime += .12;
player.append(packet(4, 480, 2));
assert.equal(player.underruns, 1);
// A speech-start packet delayed past local mic_end is still from the old capture.
assert.equal(acceptsSpeechStart({{capture_epoch:1, revision:null}}, 2, false, 7), false);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:null}}, 2, true, 7), false);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:6}}, 2, false, 7), false);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:7}}, 2, false, 7), true);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:null, continuing:true}}, 2, true, 7, true), true);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:null, continuing:true}}, 2, true, 7, false), false);
assert.equal(acceptsSpeechStart({{capture_epoch:2, revision:null, continuing:true}}, 3, true, 7, true), false);
""")


def test_webrtc_opus_exchanges_pcm_and_retires_unsent_speech():
    pytest.importorskip('aiortc')
    import numpy as np
    from aiortc import RTCSessionDescription
    from duplex_v2.rtc_media import RATE, ROOM_FRAME, RoomOpusPeer, RoomAudioTrack

    async def exercise():
        track = RoomAudioTrack()
        tone = np.full(ROOM_FRAME, .2, dtype='<f4').tobytes()
        track.begin(1)
        assert track.append(1, tone)
        track.retire(1)
        track.begin(2)
        assert not track.append(1, tone)
        assert not (await track.recv()).to_ndarray().any()
        track.stop()

        inputs = [asyncio.Queue(), asyncio.Queue()]

        def receive(queue):
            async def capture(frame, covered):
                await queue.put((frame, covered))
            return capture

        left, right = (RoomOpusPeer(receive(queue)) for queue in inputs)

        async def send(peer, frequency):
            peer.output.begin(1)
            for index in range(7):
                samples = np.arange(ROOM_FRAME) + index * ROOM_FRAME
                pcm = (.2 * np.sin(2 * np.pi * frequency * samples / RATE)).astype('<f4')
                assert peer.output.append(1, pcm.tobytes())
                await asyncio.sleep(ROOM_FRAME / RATE)

        async def verify(queue, expected):
            previous = 0
            async with asyncio.timeout(3):
                while True:
                    frame, covered = await queue.get()
                    assert covered == previous + ROOM_FRAME and len(frame) == ROOM_FRAME * 4
                    previous = covered
                    pcm = np.frombuffer(frame, dtype='<f4')
                    if np.sqrt(np.mean(pcm ** 2)) > .08:
                        spectral = np.abs(np.fft.rfft(pcm * np.hanning(len(pcm))))
                        frequency = spectral.argmax() * RATE / ROOM_FRAME
                        assert abs(frequency - expected) < 15
                        return

        try:
            await left.peer.setLocalDescription(await left.peer.createOffer())
            sdp = await right.answer(left.peer.localDescription.sdp)
            assert 'opus/48000' in sdp and 'PCMU/' not in sdp
            await left.peer.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='answer'))
            async with asyncio.timeout(3):
                while any(peer.peer.connectionState != 'connected' for peer in (left, right)):
                    await asyncio.sleep(.01)
            await asyncio.gather(send(left, 440), send(right, 660), verify(inputs[0], 660), verify(inputs[1], 440))
        finally:
            await asyncio.gather(left.close(), right.close())

    asyncio.run(exercise())


def test_turn_relay_creates_scoped_temporary_credentials():
    pytest.importorskip('aiortc')
    from base64 import b64decode
    import hmac
    from duplex_v2.rtc_media import TurnRelay

    turn = TurnRelay('turns:relay.example.com:5349?transport=tcp', 'fixture-secret', relay_only=True)
    ice, configuration, expires = turn.ice_config(now=120)
    assert expires == 3720 and ice['username'].startswith('3720:')
    assert ice['username'] != turn.ice_config(now=120)[0]['username']
    assert b64decode(ice['credential']) == hmac.digest(b'fixture-secret', ice['username'].encode(), 'sha1')
    assert configuration.iceServers[0].urls == ice['urls']
    assert 'fixture-secret' not in repr(turn)
    for uri in ('stun:example.com', 'turn:user@host', 'turn:host:0', 'turns:host?transport=udp'):
        with pytest.raises(ValueError, match='TURN URL'):
            TurnRelay(uri, 'fixture-secret')


def test_opus_reply_encoder_preserves_partial_chunk_lengths_and_packet_ownership():
    pytest.importorskip('aiortc')
    import numpy as np
    from duplex_v2.rtc_media import OpusReplyEncoder

    encoder = OpusReplyEncoder(17)
    wire = []
    for count in (200, 680, 1920, 53):
        wire.extend(encoder.append(np.full(count, .1, dtype='<f4').tobytes(), 10 + len(wire)))
    wire.extend(encoder.finish(10 + len(wire)))
    headers = [struct.unpack('<IIIHH', packet[:16]) for packet in wire]
    assert headers[0] == (17, 0, 10, 60, 420)
    assert sum(count for _, _, _, _, count in headers) == 2853
    assert all((speech, ordinal, sequence) == (17, index, 10 + index)
               and skip + count <= 480 for index, (speech, ordinal, sequence, skip, count) in enumerate(headers))
    assert all(len(packet) <= 16 + 1275 for packet in wire)


@pytest.mark.parametrize(
    ('state', 'pending', 'expected'),
    [('idle', None, ['lookup_record', 'delegate_task']),
     ('register_pending', 'Cedar Beacon inspection code', ['replace_lookup', 'cancel_lookup']),
     ('task_pending', 'Compare the two dates.', ['redirect_task', 'cancel_task']),
     ('receipt', None, [])],
)
def test_foreground_supervision_uses_the_exact_serving_request(state, pending, expected):
    from duplex_v2.foreground_contract import BACKCHANNEL, WAIT, request_sha256
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.sft_data import compile_foreground_turn

    class Tokenizer:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            self.calls.append((messages, kwargs))
            return 'prompt:' if add_generation_prompt else 'prompt:' + messages[-1]['content'] + '\n'

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {WAIT: [1001], BACKCHANNEL: [1002], 'prompt:': [7]}.get(text, [1002, 8])

        def convert_ids_to_tokens(self, token_id):
            return {1001: WAIT, 1002: BACKCHANNEL}[token_id]

    history = [{'role': 'user', 'content': 'Can we compare those two dates?'}]
    tokenizer = Tokenizer()
    provider = LocalVLLM('foreground', 'http://127.0.0.1:1/v1/chat/completions')
    options = dict(pause_ms=240, history=history, state=state, pending=pending)
    live = provider.foreground_turn_payload('I was thinking about', **options)
    target = {'role': 'assistant', 'content': WAIT}
    row = compile_foreground_turn(tokenizer, text='I was thinking about', target=target, **options)
    train_messages, train_settings = tokenizer.calls[0]
    assert ('tools' in live) == bool(expected)
    assert [item['function']['name'] for item in live.get('tools', [])] == expected
    assert train_messages == live['messages']
    assert train_settings == dict(tools=live.get('tools', []), tokenize=False, **live['chat_template_kwargs'])
    assert train_messages[-1]['content'] == '[pause_ms=240]\nI was thinking about'
    assert row == dict(input_ids=[7, 1001], assistant_positions=[1], foreground_request_sha256=request_sha256(
        dict(messages=live['messages'], tools=live.get('tools', []),
             chat_template_kwargs=live['chat_template_kwargs'])))
    row = compile_foreground_turn(tokenizer, text='I was thinking about',
                                  target=dict(target, content=BACKCHANNEL + ' Mm-hm.'), **options)
    assert row['input_ids'] == [7, 1002, 8]
    with pytest.raises(ValueError, match='scoped foreground schema'):
        compile_foreground_turn(tokenizer, text='I was thinking about', **options,
                                target=dict(target, content="I'll check.", tool_calls=[
                                    dict(type='function', function=dict(name='outside_state', arguments={}))]))


def test_admitted_foreground_reconstructs_pending_scope_and_rejects_retired_receipts(monkeypatch):
    from duplex_v2 import foreground_corpus

    requests = []

    def compile_target(_tokenizer, **kwargs):
        requests.append(kwargs)
        return dict(input_ids=[1, 2], assistant_positions=[1])

    monkeypatch.setattr(foreground_corpus, 'compile_foreground_turn', compile_target)

    def answer(text, response, name=None, arguments=None):
        target = dict(role='assistant', content=response)
        if name:
            target['tool_calls'] = [dict(type='function', function=dict(name=name, arguments=arguments))]
        return dict(text=text, pause_ms=240, target=target)

    episode = dict(id='fixture', category='delegation', decisions=[
        answer('Compare the dates', 'I’ll check those.', 'delegate_task', dict(goal='compare dates', context_summary='June')),
        answer('What is seven times six', 'Forty-two.'),
        answer('Use the July dates instead', 'I’ll switch to July.', 'redirect_task',
               dict(goal='July dates', context_summary='Compare the two dates in July')),
        dict(answer('', 'The second date is earlier.'), receipt=dict(task='July dates', status='verified', value='second')),
    ])
    assert len(list(foreground_corpus.episode_rows(episode, None, 16))) == 4
    assert [(row['state'], row['pending']) for row in requests] == [
        ('idle', None), ('task_pending', 'compare dates'), ('task_pending', 'compare dates'), ('receipt', None)]
    assert requests[2]['history'][-1]['content'] == 'Forty-two.'
    episode['decisions'][-1]['receipt']['task'] = 'compare dates'
    with pytest.raises(ValueError, match='active task'):
        list(foreground_corpus.episode_rows(episode, None, 16))


def test_foreground_teacher_rejects_guessed_amounts_and_completed_bridges():
    from duplex_v2.foreground_teacher import blueprint, steps, verify_and_compile

    case = blueprint(10)
    expected = steps(case)[1][2]
    rendered = [
        dict(user=f"{case['first']} helpers signed up and {case['second']} more volunteered. Could you check the total?",
             assistant='I’ll check the rota for you.'),
        dict(user='A different question while you check?', assistant=f'It’s {expected}.'),
        dict(user='', assistant=f"That gives us {case['answer']} volunteers."),
    ]
    identity = dict(teacher='gemini', model='teacher-fixture', stamp='2026-12-02')
    episode, _, evidence = verify_and_compile(case, rendered, **identity)
    assert episode['decisions'][0]['target']['tool_calls'][0]['function']['name'] == 'delegate_task'
    assert episode['decisions'][-1]['receipt']['value'] == str(case['answer'])
    assert all(row['expected'] == row['observed'] for row in evidence['checks'])
    rendered[-1]['assistant'] = f"We have {case['answer'] + 1} volunteers."
    with pytest.raises(ValueError, match='deterministic arithmetic'):
        verify_and_compile(case, rendered, **identity)
    rendered[0]['assistant'] = 'I have completed the calculation.'
    with pytest.raises(ValueError, match='already completed'):
        verify_and_compile(case, rendered, **identity)


def test_foreground_register_teacher_distinguishes_quoted_from_indirect_stop(monkeypatch):
    from duplex_v2 import foreground_corpus
    from duplex_v2.foreground_teacher import blueprint, verify_and_compile

    case = blueprint(9160, task_kind='register')
    assert case['outcome'] == 'cancel' and case['quoted_stop']
    project, field = case['option'], case['field']
    rendered = [
        dict(user=f'Could you check the {field} for {project}?', assistant='I’ll look that up.'),
        dict(user='My colleague said “stop that lookup”, but please keep this one going.',
             assistant='I’ll keep checking.'),
        dict(user='I actually found it, so I no longer need the result.', assistant='I’ll leave that with you.'),
    ]
    identity = dict(teacher='gemini', model='fixture', stamp='2026-12-02')
    episode, _, _ = verify_and_compile(case, rendered, **identity)
    requests = []

    def compile_target(_tokenizer, **kwargs):
        requests.append(kwargs)
        return dict(input_ids=[1, 2], assistant_positions=[1])

    monkeypatch.setattr(foreground_corpus, 'compile_foreground_turn', compile_target)
    assert len(list(foreground_corpus.episode_rows(episode, None, 16))) == 3
    assert [row['state'] for row in requests] == ['idle', 'register_pending', 'register_pending']
    assert 'tool_calls' not in requests[1]['target']
    assert requests[2]['target']['tool_calls'][0]['function'] == dict(
        name='cancel_lookup', arguments=dict(field=field, project=project))
    rendered[1]['user'] = 'Stop that lookup right now.'
    with pytest.raises(ValueError, match='Quoted stop'):
        verify_and_compile(case, rendered, **identity)


def test_teacher_selection_balances_domains_and_rejects_frozen_openings(monkeypatch):
    from collections import Counter
    from duplex_v2 import foreground_corpus

    rows = [dict(id=f'{group}-{i}', category=group, domain=f'domain-{i % 3}',
                 opening='heldout prompt' if i == 0 else f'{group} opening {i}')
            for group in ('pause', 'clarify') for i in range(12)]
    identity = {row['id']: {} for row in rows}
    monkeypatch.setattr(foreground_corpus, 'verified_user_keys', lambda ep, *_: [ep['opening']])
    pick = lambda data: foreground_corpus.choose_teacher_episodes(
        data, identity, identity, lambda key: key == 'heldout prompt', dict(pause=6, clarify=6))
    selected, rejected = pick(rows)
    assert pick(reversed(rows)) == (selected, rejected)
    assert rejected == {'frozen_overlap_or_empty': 2}
    assert all(not name.endswith('-0') for name in selected)
    for group in ('pause', 'clarify'):
        assert sorted(Counter(row['domain'] for row in rows if row['id'] in selected
                              and row['category'] == group).values()) == [2, 2, 2]


def test_gemini_teacher_batch_binds_inline_roster_and_skips_failed_items(tmp_path):
    from duplex_v2.gemini_teacher_batch import collect, plan_cases, submit

    root = tmp_path / 'batch'
    plan = plan_cases(500, 2)
    calls = []

    def api(path, data=None):
        calls.append(path)
        if data:
            body = json.loads(data)
            requests = body['batch']['input_config']['requests']['requests']
            assert [item['metadata']['key'] for item in requests] == list(plan)
            for item, expected in zip(requests, plan.values(), strict=True):
                schema = item['request']['generationConfig']['responseJsonSchema']
                assert schema['required'] == [case['id'] for case in expected]
            return {'name': 'batches/fixture'}
        return dict(name='batches/fixture', done=True, metadata=dict(state='JOB_STATE_SUCCEEDED'),
                    response=dict(inlinedResponses=dict(inlinedResponses=[
                        dict(metadata=dict(key=key), error=dict(code=3)) for key in plan
                    ])))

    assert submit(root, 500, 2, api)['candidates'] == 16
    report = collect(root, api)
    assert report['counts'] == {} and set(report['request_errors']) == set(plan)
    assert collect(root, api) == report
    assert len(calls) == 2


def test_foreground_clarification_slots_fix_facts_and_reject_a_negated_preference():
    from duplex_v2.foreground_teacher import blueprint, verify_and_compile

    case = blueprint(13600, task_kind='clarification')
    rows = [dict(user='I’m choosing between two options. [OPTIONS]. Can you help?', assistant=f'Which {case["field"]} suits you?'),
            dict(user='I’d prefer [PREFERENCE].', assistant='I’d go with [CHOICE].'),
            dict(user='', assistant='Choose [CHOICE].')]
    kwargs = dict(teacher='gemini', model='fixture', stamp='2026-12-02')
    episode, _, evidence = verify_and_compile(case, rows, **kwargs)
    a, b, c = episode['decisions']
    assert case['option'] in a['text'] and case['alternate'] in a['text']
    assert c['text'] == a['text'].rstrip('.?! ') + '. ' + b['text']
    assert c['fresh_context'] and case['answer'] in c['target']['content']
    assert all(witness['expected'] == witness['observed'] for witness in evidence['checks'])
    rows[1]['user'] = 'I do not want [PREFERENCE].'
    with pytest.raises(ValueError, match='affirm'):
        verify_and_compile(case, rows, **kwargs)


def test_foreground_clarification_pair_compiles_the_sufficient_prompt_without_history(monkeypatch):
    from duplex_v2 import foreground_corpus
    from duplex_v2.foreground_teacher import blueprint, response_schema, verify_and_compile

    case = blueprint(800, family='clarify')
    a, b, answer = (case[key] for key in ('first', 'second', 'answer'))
    independent = f'The first box holds {a} cards and the second holds {b}. How many altogether?'
    episode, _, _ = verify_and_compile(case, [
        dict(user=f'The first box holds {a} cards. How many together?', assistant='How many are in the second box?'),
        dict(user=f'{b} in the second box.', assistant=f'There are {answer} cards.'),
        dict(user=independent, assistant=f'There are {answer} cards altogether.'),
    ], teacher='gemini', model='fixture', stamp='2026-12-02')
    assert response_schema([case])['properties'][case['id']]['minItems'] == 3
    assert episode['decisions'][-1]['fresh_context'] is True
    requests = []

    def compile_target(_tokenizer, **kwargs):
        requests.append(kwargs)
        return dict(input_ids=[1, 2], assistant_positions=[1])

    monkeypatch.setattr(foreground_corpus, 'compile_foreground_turn', compile_target)
    assert len(list(foreground_corpus.episode_rows(episode, None, 16))) == 3
    assert len(requests[1]['history']) == 2
    assert requests[2]['history'] == [] and requests[2]['text'] == independent


def test_foreground_teacher_rejects_swapped_schedule_facts_and_wrong_corrected_choice():
    from duplex_v2.foreground_teacher import blueprint, verify_and_compile

    case = blueprint(118, task_kind='schedule')
    identity = dict(teacher='gemini', model='teacher-fixture', stamp='2026-12-02')
    option, alternate = case['option'], case['alternate']
    day, other, change = case['first'], case['second'], case['corrected']
    correct = [
        dict(user=f'{option} is on {day}. {alternate} is on {other}. Which should I visit first?',
             assistant=f'Start with {case["answer"]}.'),
        dict(user=f'The second one moved to {change}. What comes first now?',
             assistant=f'Now take {case["corrected_answer"]}.'),
    ]
    episode, _, evidence = verify_and_compile(case, correct, **identity)
    assert episode['task_kind'] == 'schedule'
    assert evidence['checks'][0]['observed']['assignments'] == {option: day, alternate: other}
    swapped = [dict(correct[0], user=f'{option} is on {other}. {alternate} is on {day}. Which is earlier?'), correct[1]]
    with pytest.raises(ValueError, match='wrong options'):
        verify_and_compile(case, swapped, **identity)
    corrected = [correct[0], dict(correct[1], assistant=f'Go with {case["answer"]}.')]
    with pytest.raises(ValueError, match='text fixture'):
        verify_and_compile(case, corrected, **identity)


def test_foreground_corpus_rejects_exact_and_near_frozen_prompt_reuse():
    from duplex_v2.foreground_corpus import overlap_checker
    from duplex_v2.retention import prompt_key

    text = 'Can you tell me which of these two delivery windows starts first on Friday?'
    match = overlap_checker({prompt_key(text), 'stop that task'})
    assert match(prompt_key(text.upper()))
    assert match(prompt_key('Please ' + text))
    assert match(prompt_key('Stop that task.'))
    assert not match(prompt_key('Compare the two closure times for Tuesday evening.'))


def test_qwen_speech_reuses_the_room_connection_pool(tmp_path):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import QwenSpeaker

    reference = tmp_path / 'reference.wav'
    reference.write_bytes(b'reference audio')
    identity = dict(sha256=sha256(reference.read_bytes()).hexdigest(), transcript='Fixture reference.')

    async def exercise():
        transports = []

        async def synthesize(request):
            transports.append(request.transport)
            return web.Response(body=b'\0' * 960)

        app = web.Application()
        app.router.add_post('/speech', synthesize)
        async with TestServer(app) as server, ClientSession() as pool:
            speaker = QwenSpeaker(str(server.make_url('/speech')), reference, identity, session=pool)
            assert [packet async for packet in speaker.frames('First.')]
            assert [packet async for packet in speaker.frames('Second.')]
            assert len(transports) == 2 and transports[0] is transports[1]
            assert not pool.closed

    asyncio.run(exercise())


@pytest.mark.parametrize('speaker_embedding', [False, True])
def test_qwen_cached_voice_registers_once_and_warms_before_serving(tmp_path, speaker_embedding):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import QwenSpeaker

    source = b'approved fixture audio'
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(source)
    identity = dict(sha256=sha256(source).hexdigest(), transcript='Fixture reference.', permission_sha256='a' * 64)

    async def exercise():
        registrations = []
        requests = []

        async def register(request):
            parts = {}
            async for part in await request.multipart():
                parts[part.name] = bytes(await part.read())
            assert parts['audio_sample'] == source
            if speaker_embedding:
                assert 'ref_text' not in parts
            else:
                assert parts['ref_text'] == identity['transcript'].encode()
            assert parts['consent'] == identity['permission_sha256'].encode()
            voice = {key: parts[key].decode() for key in ('name', 'consent', 'ref_text') if key in parts}
            registrations.append(voice)
            return web.json_response(dict(success=True, voice=dict(voice, file_size=len(source))))

        async def synthesize(request):
            payload = await request.json()
            assert len(registrations) == 1
            assert payload['voice'] == registrations[0]['name']
            assert 'ref_audio' not in payload and 'ref_text' not in payload
            assert payload.get('x_vector_only_mode', False) is speaker_embedding
            requests.append(payload['input'])
            return web.Response(body=b'\x01\0' * 480)

        app = web.Application()
        app.router.add_post('/v1/audio/voices', register)
        app.router.add_post('/v1/audio/speech', synthesize)
        async with TestServer(app) as server, ClientSession() as pool:
            endpoint = str(server.make_url('/v1/audio/speech'))
            speaker = await QwenSpeaker.cached(endpoint, reference, identity, session=pool,
                                               speaker_embedding=speaker_embedding)
            assert requests == ['Hello.']
            assert [packet async for packet in speaker.frames('First.')]
            assert [packet async for packet in speaker.frames('Second.')]
            assert requests == ['Hello.', 'First.', 'Second.']

    asyncio.run(exercise())


def test_qwen_speech_streams_first_eighty_milliseconds_in_short_packets(tmp_path):
    from contextlib import aclosing
    from struct import pack
    import numpy as np
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import QwenSpeaker

    reference = tmp_path / 'reference.wav'
    reference.write_bytes(b'reference audio')
    identity = dict(sha256=sha256(reference.read_bytes()).hexdigest(), transcript='Fixture reference.')

    async def exercise():
        middle = asyncio.Event()
        tail = asyncio.Event()

        async def synthesize(request):
            assert (await request.json())['input'] == 'Answer.'
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(pack('<h', 8192) * 480)
            await middle.wait()
            await response.write(pack('<h', 16384) * 1440)
            await tail.wait()
            await response.write(pack('<h', 24576) * 1920 + pack('<h', 4096) * 123)
            return response

        app = web.Application()
        app.router.add_post('/speech', synthesize)
        async with TestServer(app) as server:
            speaker = QwenSpeaker(str(server.make_url('/speech')), reference, identity)
            async with aclosing(speaker.frames('Answer.')) as frames:
                try:
                    first = np.frombuffer(await asyncio.wait_for(anext(frames), 1), dtype='<f4')
                    assert len(first) == 480 and np.all(first == .25)
                    middle.set()
                    for _ in range(3):
                        early = np.frombuffer(await asyncio.wait_for(anext(frames), 1), dtype='<f4')
                        assert len(early) == 480 and np.all(early == .5)
                finally:
                    middle.set()
                    tail.set()
                sizes_and_values = [(pcm.size, pcm[0]) async for frame in frames
                                    if (pcm := np.frombuffer(frame, dtype='<f4')).size]
                assert sizes_and_values == [(1920, .75), (123, .125)]

    asyncio.run(exercise())


def test_milestone_does_not_publish_corrupt_restore(tmp_path):
    from io import BytesIO
    import pytest
    from duplex_v2.milestone import transfer

    class CorruptReadback:
        def upload_file(self, path, bucket, key, ExtraArgs):
            self.size = Path(path).stat().st_size
        def head_object(self, **kwargs):
            return {"ContentLength": self.size}
        def get_object(self, **kwargs):
            return {"Body": BytesIO(b"wrong")}

    from pathlib import Path
    source = tmp_path / "checkpoint.pt"
    source.write_bytes(b"right")
    destination = tmp_path / "restored.pt"
    with pytest.raises(ValueError, match="readback checksum"):
        transfer(CorruptReadback(), "test", "milestone", source, destination)
    assert not destination.exists()


def test_asr_first_continuation_left_pads_before_sample_zero():
    import pytest
    np = pytest.importorskip("numpy")
    from duplex_v2.stream_asr import audio_window

    audio = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    np.testing.assert_array_equal(audio_window(audio, -2, 3), [0, 0, 1, 2, 3])
    np.testing.assert_array_equal(audio_window(audio, 1, 4), [2, 3, 4])


def test_streaming_resampler_preserves_reference_samples_across_frames():
    import pytest
    np = pytest.importorskip("numpy")
    scipy_signal = pytest.importorskip("scipy.signal")
    from duplex_v2.stream_asr import microphone_audio

    chunks = [7, 1920, 1, 193, 1920, 853] * 4
    boundaries = np.cumsum(chunks)
    original = np.random.default_rng(17).normal(size=int(boundaries[-1])).astype("<f4")
    frames = iter([*(frame.tobytes() for frame in np.split(original, boundaries[:-1])), None])
    available = microphone_audio(lambda: next(frames))
    expected = scipy_signal.resample_poly(original, 2, 3)
    for boundary in boundaries:
        stable = max(0, (2 * int(boundary) + 2) // 3 - 32)
        np.testing.assert_array_equal(available(stable), expected[:stable])
    np.testing.assert_array_equal(available(len(expected) + 1), expected)


def test_connected_native_readout_splits_tokens_at_the_verified_delivery_frame():
    from types import SimpleNamespace
    from duplex_v2.native_bakeoff import ReplayTokens, connected_receipt_observation
    from evals.recovery_worker import RecordWorld

    engine = SimpleNamespace(step=lambda token: {'text_token': token, 'is_ret': token == 'ret'},
                             decode_text=lambda tokens: ' '.join(token for token in tokens if token))
    clock = ReplayTokens(engine)
    for token in ('ret', 'Checking', None, 'amber', 'nine'):
        assert clock.step(token)['is_ret'] == (token == 'ret')
    world = RecordWorld({'Birch Harbour': {'inspection code': 'amber nine'}})
    receipt = world.read('lookup', 'Birch Harbour', 'inspection code')
    fixture = dict(project='Birch Harbour', field='inspection code', value='amber nine')
    result = dict(requests=1,
                  events=[dict(type='ret', frame=1, task_id='lookup', native_trigger=True),
                          dict(type='backend_result', frame=2, task_id='failed', route='error',
                               result_injected=True),
                          dict(type='backend_result', frame=4, task_id='lookup', route='delegate',
                               result_injected=True)],
                  audit=[dict(type='backend_delivered', session_id='s', task_id='lookup',
                              available_audio_frames=3, receipts=[receipt],
                              state=dict(revision=receipt['revision'], cancelled=False, closed=True))])
    assert connected_receipt_observation(engine, fixture, clock.tokens, result) == dict(
        expected_fixture_receipt=True, first_verified_receipt_frame=4,
        decoded_before_verified_receipt='ret Checking', decoded_after_verified_receipt='amber nine')
    assert not connected_receipt_observation(engine, dict(fixture, value='cobalt seven'),
                                             clock.tokens, result)['expected_fixture_receipt']
    result['events'][-1]['route'] = 'error'
    assert not connected_receipt_observation(engine, fixture, clock.tokens, result)['expected_fixture_receipt']


def test_native_timeline_distinguishes_overlap_from_activity_in_user_pause():
    import pytest
    np = pytest.importorskip("numpy")
    from duplex_v2.native_bakeoff import FRAME, compare_timeline

    user = np.repeat(np.array([.02, 0, .02, 0, 0, 0]), FRAME)
    assistant = np.repeat(np.array([.02, .02, 0, 0, .02, 0]), FRAME)
    report = compare_timeline(user, assistant, [20] * 6, [.02, .10, .18, .26, .34, .42])
    assert report['user_release_frame'] == 3
    assert report['assistant_active_before_release_ms'] == 160
    assert report['simultaneous_signal_ms'] == 80
    assert report['first_post_release_signal_ms'] == 80
    assert report['first_post_release_signal_compute_ms'] == 100


def test_native_wire_probe_only_answers_the_planned_fixture_call():
    from duplex_v2.voicechat_wire import fixture_tool_result

    call = dict(name='generate_random_number', call_id='issued-by-model', arguments='{"min":1,"max":50}')
    result = fixture_tool_result(call)
    assert result['item']['call_id'] == 'issued-by-model' and '37' in result['item']['output']
    assert fixture_tool_result(dict(call, arguments='{"min":true,"max":50}')) is None
    assert fixture_tool_result(dict(call, arguments='{"min":1,"max":10}')) is None
    assert fixture_tool_result(dict(call, arguments=None)) is None


def test_native_wire_feeds_a_followup_while_the_fixture_is_pending(tmp_path, monkeypatch):
    import asyncio
    from base64 import b64encode
    import json
    import sys
    from types import SimpleNamespace
    from duplex_v2 import voicechat_wire

    initial = tmp_path / 'initial.wav'
    initial.write_bytes(b'fixture')
    silence = b'\0' * voicechat_wire.FRAME_BYTES
    active = b64encode(b'\0\x10' * (voicechat_wire.FRAME_BYTES // 2)).decode()
    monkeypatch.setattr(voicechat_wire, 'FRAME_SECONDS', .004)
    monkeypatch.setattr(voicechat_wire, 'prepare_pcm', lambda _: ([silence] * 2, [silence] * 4))

    class Socket:
        async def __aenter__(self):
            self.events = asyncio.Queue()
            self.events.put_nowait({'type': 'session.created'})
            self.frames = 0
            return self

        async def __aexit__(self, *_):
            pass

        async def recv(self):
            return json.dumps(await self.events.get())

        def __aiter__(self):
            return self

        __anext__ = recv

        async def send(self, message):
            if isinstance(message, bytes):
                self.frames += 1
                if self.frames == 1:
                    self.events.put_nowait(dict(type='response.function_call_arguments.done',
                                                name='generate_random_number', call_id='native-call',
                                                arguments='{"min":1,"max":50}'))
                if self.frames == 10:
                    self.events.put_nowait(dict(type='response.output_audio.delta', delta=active))
                return
            payload = json.loads(message)
            if payload['type'] == 'session.update':
                self.events.put_nowait({'type': 'session.updated'})
            elif payload['type'] == 'conversation.item.create':
                assert payload['item']['call_id'] == 'native-call'
            elif payload['type'] == 'session.close':
                self.events.put_nowait({'type': 'session.end'})

    monkeypatch.setitem(sys.modules, 'websockets', SimpleNamespace(connect=lambda *a, **k: Socket()))
    output = tmp_path / 'wire'
    asyncio.run(voicechat_wire.run(initial, output, True, initial, tool_delay=.15))
    result = json.loads((output / 'summary.json').read_text())
    assert result['verified_fixture_receipts'] == 1 and result['followup_completed_before_receipt']
    assert result['active_packets_after_followup_before_receipt'] == 1


def test_ami_overlap_and_pause_use_the_annotated_meeting_clock():
    from duplex_v2.ami_timing import speech_spans, timing_events

    xml = b'<words><w starttime="1.0" endtime="1.2"/><w/><w starttime="1.25" endtime="1.6"/></words>'
    assert speech_spans(xml) == [[1000, 1600]]
    events = list(timing_events([(1000, 1600, 'A'), (1400, 2200, 'B'), (4100, 4500, 'B')]))
    assert [(event['kind'], event['gap_ms']) for event in events] == [
        ('overlap', -200), ('same_speaker_pause', 1900)]
    crowded = list(timing_events([(0, 3300, 'A'), (0, 3400, 'B'), (3000, 3800, 'C')]))
    assert all(event['next'] != 'C' for event in crowded)


def test_ami_folds_keep_indirectly_shared_participants_together():
    from duplex_v2.ami_timing import split_by_participants

    meetings = dict(a={'x'}, b={'x', 'y'}, c={'y'}, d={'z'}, e={'w'}, f={'v'})
    folds, groups = split_by_participants(meetings)
    assert folds['a'] == folds['b'] == folds['c']
    assert groups == 4 and set(folds.values()) == {'train', 'dev', 'heldout'}
    assert (folds, groups) == split_by_participants(dict(reversed(list(meetings.items()))))


def test_ami_audio_validates_cached_tracks_and_indexes_original_samples(tmp_path):
    import hashlib
    import json
    import wave
    import pytest
    from duplex_v2.ami_audio import acquire, inspect_wav
    from duplex_v2.ami_timing import HEADSET_ROOT

    source, cache, output = [tmp_path / name for name in ('timing', 'cache', 'corpus')]
    source.mkdir()
    cache.mkdir()
    rows = []
    cached = {}
    for channel, speaker in enumerate(('A', 'B')):
        name = f'ES2002a.Headset-{channel}.wav'
        channels = channel + 1
        with wave.open(str(cache / name), 'wb') as writer:
            writer.setparams((channels, 2, 16000, 0, 'NONE', 'not compressed'))
            writer.writeframes(b'\x00\x02' * (32000 * channels))
        cached[name] = hashlib.sha256((cache / name).read_bytes()).hexdigest()
        rows.append(dict(meeting='ES2002a', channel=channel, fold='dev', speaker=speaker, participant=speaker,
                         url=f'{HEADSET_ROOT}/ES2002a/audio/{name}'))
    event = dict(meeting='ES2002a', fold='dev', kind='overlap', start_ms=1000, prev_end_ms=1200, gap_ms=-200,
                 headset={r['speaker']: dict(channel=r['channel'], participant=r['participant']) for r in rows})
    roster = '\n'.join(json.dumps(r) for r in rows).encode()
    timing = json.dumps(event).encode()
    (source / 'headsets.jsonl').write_bytes(roster)
    (source / 'events.jsonl').write_bytes(timing)
    identity = dict(roster_sha256=hashlib.sha256(roster).hexdigest(),
                    events_sha256=hashlib.sha256(timing).hexdigest(), cached_tracks=cached)
    acquire(source, output, identity, cache)
    row = json.loads((output / 'windows.jsonl').read_text())
    assert (row['onset_sample'], row['previous_end_sample'], row['stop_sample']) == (16000, 19200, 32000)
    assert row['fold'] == 'dev' and row['headset']['B']['sha256'] == cached['ES2002a.Headset-1.wav']
    tracks = [json.loads(line) for line in (output / 'tracks.jsonl').read_text().splitlines()]
    assert tracks[1]['frames'] == 32000 and tracks[1]['channel_layout'] == 'identical-dual-mono'
    second = output / 'ES2002a/ES2002a.Headset-1.wav'
    second.write_bytes(second.read_bytes()[:-1] + b'\x04')
    with pytest.raises(ValueError, match='independent channels'):
        inspect_wav(second)
    first = output / 'ES2002a/ES2002a.Headset-0.wav'
    first.write_bytes(first.read_bytes()[:-2])
    with pytest.raises(ValueError, match='Truncated'):
        inspect_wav(first)


def test_gate_b_scene_readouts_require_an_earlier_current_receipt(tmp_path):
    from collections import Counter
    import hashlib
    import json
    from duplex_v2.gate_b_scenes import generate

    source = tmp_path / 'events.jsonl'
    data = '\n'.join(json.dumps(dict(fold=fold, kind=kind, id=i))
                     for fold in ('train', 'heldout') for kind in ('same_speaker_pause', 'overlap')
                     for i in range(60)).encode()
    source.write_bytes(data)
    output = tmp_path / 'scenes'
    generate(source, output, dict(events_sha256=hashlib.sha256(data).hexdigest()))
    rows = [json.loads(line) for line in (output / 'scenes.jsonl').read_text().splitlines()]
    assert Counter(row['category'] for row in rows) == dict(qa=150, clarify=100, delegation=150, interaction=100)
    for row in rows:
        if 'timing' in row:
            assert row['timing']['fold'] == 'train'
        known = {}
        for turn in row['turns']:
            if 'receipt' in turn:
                receipt = turn['receipt'].get('lookup', turn['receipt'])
                if 'value' in receipt and receipt['executed']:
                    known[receipt['task_id'], receipt['revision']] = receipt['value']
            if turn.get('action') == 'readout':
                assert turn['text'] == known[turn['task_id'], turn['revision']]
        if row['family'] in ('cancel', 'missing-record'):
            assert not known


def test_microphone_frame_reaches_http_asr_before_end_of_turn():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.speech import NemotronListener

    async def exercise():
        heard_first = asyncio.Event()

        async def recognize(request):
            assert await request.content.readexactly(7680) == bytes(7680)
            heard_first.set()
            assert await request.content.read() == b""
            return web.json_response({"text": "What is a funnel for?"})

        asr = web.Application()
        asr.router.add_post("/recognize", recognize)
        async with TestServer(asr) as asr_server:
            listener = NemotronListener(str(asr_server.make_url("/recognize")))
            app = application({"local": MockBackend(0, 0, 1)}, "local", listener=listener)
            async with TestClient(TestServer(app, host="127.0.0.1")) as client:
                origin = str(client.make_url("/")).rstrip("/")
                async with client.ws_connect("/ws", origin=origin) as ws:
                    await ws.receive_json()
                    await ws.send_json({"kind": "mic_start"})
                    await ws.receive_json()
                    await ws.receive_json()
                    await ws.send_bytes(bytes(7680))
                    await asyncio.wait_for(heard_first.wait(), 1)
                    await ws.send_json({"kind": "mic_end"})
                    for kind in ("microphone_recognizing", "heard", "foreground_result"):
                        assert (await ws.receive_json(timeout=1))["kind"] == kind

    asyncio.run(exercise())


def test_rapid_capture_preserves_the_uncommitted_question_and_prioritizes_stop(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2 import live as live_runtime
    from duplex_v2.live import application

    async def exercise(stop, fail_first=False, overflow=False):
        first_waiting, release_first, first_cancelled = (asyncio.Event() for _ in range(3))
        second_waiting, release_second = asyncio.Event(), asyncio.Event()
        requests, audit = [], []

        class Listener:
            async def recognize_stream(self, frames):
                markers = {frame[0] async for frame in frames}
                marker, = markers
                if marker == 1:
                    first_waiting.set()
                    try:
                        await release_first.wait()
                    except asyncio.CancelledError:
                        first_cancelled.set()
                        raise
                    if fail_first:
                        raise ValueError('The earlier audio contained no recognized speech')
                    return 'Ask the background model what is seven times six.'
                if overflow and marker == 2:
                    second_waiting.set()
                    await release_second.wait()
                    return 'Ask the background model what is seven times six.'
                return 'Stop that lookup.' if stop else 'Please give the answer in words.'

        class Backend:
            def ask_stream(self, question):
                yield 'Please tell me what number to read.'

            async def ask_async(self, question):
                requests.append(question)
                if stop:
                    await asyncio.Event().wait()
                return 'Forty-two.'

        app = application({'fixture': Backend()}, 'fixture', listener=Listener(), audit=audit.append)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    row = await ws.receive_json(timeout=1)
                    assert row['kind'] == kind, row
                    return row

                async def capture(epoch):
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                    await event('speech_retired')
                    await event('microphone_listening')
                    for _ in range(76 if overflow and epoch < 3 else 1):
                        await ws.send_bytes(bytes([epoch]) * 7680)
                    await ws.send_json({'kind': 'mic_end', 'capture_epoch': epoch})
                    await event('microphone_recognizing')

                await event('ready')
                if stop:
                    await ws.send_json({'kind': 'delegate', 'question': 'Existing work.'})
                    active = await event('background_started')
                await capture(1)
                await asyncio.wait_for(first_waiting.wait(), 1)
                await capture(2)
                if stop:
                    assert (await event('heard'))['text'] == 'Stop that lookup.'
                    assert (await event('background_task_retired'))['revision'] > active['revision']
                    assert first_cancelled.is_set()
                    assert requests == ['Existing work.']
                elif fail_first:
                    release_first.set()
                    assert (await event('heard'))['text'] == 'Please give the answer in words.'
                    assert (await event('foreground_result'))['text'] == 'Please tell me what number to read.'
                    assert requests == []
                else:
                    if overflow:
                        await asyncio.wait_for(second_waiting.wait(), 1)
                        await capture(3)
                        assert first_cancelled.is_set()
                        release_second.set()
                    else:
                        assert not first_cancelled.is_set()
                        release_first.set()
                    joined = 'Ask the background model what is seven times six. Please give the answer in words.'
                    assert (await event('heard'))['text'] == joined
                    dispatched = await event('background_started')
                    result = await event('background_result')
                    assert result['text'] == 'Forty-two.' and result['revision'] == dispatched['revision']
                    assert requests == [joined.removeprefix('Ask the background model ')]
                    receipt, = [row for row in audit if row['kind'] == 'microphone_joined']
                    assert receipt['captures'] == 2 and receipt['server_epoch'] == (3 if overflow else 2)

    async def both():
        await exercise(stop=False)
        await exercise(stop=True)
        await exercise(stop=False, fail_first=True)
        monkeypatch.setattr(live_runtime, '_RESUME_WINDOW_S', 0)
        await exercise(stop=False)
        await exercise(stop=False, overflow=True)

    asyncio.run(both())


def test_nemotron_reports_provisional_punctuation_before_stream_end(monkeypatch):
    from contextlib import nullcontext
    from queue import Queue
    import sys
    from types import SimpleNamespace
    import numpy as np
    from duplex_v2.stream_asr import decode_windows

    class WordBufferedStreamer:
        def __init__(self, tokenizer, **_):
            self.tokenizer = tokenizer
            self.text = ''
            self.offset = 0
            self.queue = Queue()

        def put(self, tokens):
            self.text += self.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
            end = self.text.rfind(' ') + 1
            self.on_finalized_text(self.text[self.offset:end])
            self.offset = end

        def end(self):
            self.on_finalized_text(self.text[self.offset:], stream_end=True)

        def on_finalized_text(self, text, stream_end=False):
            self.queue.put(text)
            if stream_end:
                self.queue.put(None)

        def __iter__(self):
            return iter(self.queue.get, None)

    snapshots, before_end, windows = [], [], []

    class Model:
        device, dtype = 'cpu', 'float32'

        def generate(self, *, input_features, streamer):
            next(input_features)
            streamer.put(np.array([0, 1, 2]))
            before_end.extend(snapshots)
            list(input_features)
            streamer.end()

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda ids, **_: ''.join(
            ('What is ', 'two plus two', '?')[identity] for identity in ids))
        feature_extractor = SimpleNamespace(sampling_rate=16000, hop_length=160, n_fft=400)
        num_samples_first_audio_chunk = 640
        num_mel_frames_first_audio_chunk = 3
        num_samples_per_audio_chunk = 640
        num_mel_frames_per_audio_chunk = 3
        streaming_latency_ms = 80

        def set_num_lookahead_tokens(self, count):
            assert count == 0

        def __call__(self, audio, **_):
            windows.append(audio.copy())

            class Features(dict):
                input_features = np.zeros((1, 3, 1))

                def to(self, *_, **__):
                    return self

            return Features()

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(TextIteratorStreamer=WordBufferedStreamer))
    result = decode_windows(Model(), Processor(), lambda _: np.zeros(640),
                            partial=lambda text, samples: snapshots.append((text, samples)))
    assert before_end == [('What is two plus two?', 640)]
    assert snapshots == before_end
    assert result['text'] == 'What is two plus two?'
    assert len(windows) == 1
    snapshots.clear()
    before_end.clear()
    windows.clear()
    audio = np.arange(1440)
    decode_windows(Model(), Processor(), lambda _: audio,
                   partial=lambda text, samples: snapshots.append((text, samples)), report_coverage=True)
    assert before_end == [('What is two plus two?', 640)]
    assert snapshots == [*before_end, ('What is two plus two?', 920), ('What is two plus two?', 1400),
                         ('What is two plus two?', 1440)]
    assert len(windows) == 5
    np.testing.assert_array_equal(windows[-2], np.pad(audio[1240:], (0, 440)))
    np.testing.assert_array_equal(windows[-1], np.zeros(640))


def test_voice_conditioning_panel_keeps_script_and_reference_matched(tmp_path):
    import asyncio
    import struct

    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.voice_conditioning_ab import compare

    wav = tmp_path / 'reference.wav'
    wav.write_bytes(b'synthetic-reference')
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps(dict(voice='Charlotte', full_scale_samples=0, seconds=14,
                                     wav_sha256=sha256(wav.read_bytes()).hexdigest(), submitted_script='A reference.')))
    prompts = tmp_path / 'prompts.json'
    prompts.write_text(json.dumps(['Ready.', 'A verified record.']))
    payloads = []

    async def response(request):
        payloads.append(await request.json())
        return web.Response(body=struct.pack('<h', 2048 * len(payloads)) * 960)

    async def run():
        app = web.Application()
        app.router.add_post('/v1/audio/speech', response)
        async with TestServer(app, host='127.0.0.1') as server:
            await compare(str(server.make_url('/v1/audio/speech')), wav, receipt, prompts, tmp_path / 'out',
                          'Charlotte', dict(min_prompts=2))

    asyncio.run(run())
    assert len({request['ref_audio'] for request in payloads}) == 1
    assert [request['input'] for request in payloads[2:]] == [
        'Ready.', 'Ready.', 'A verified record.', 'A verified record.']
    assert [item.get('x_vector_only_mode', False) for item in payloads[2:]] == [False, True, True, False]
    assert 'ref_text' in payloads[2] and 'ref_text' not in payloads[3]
    assert len(list((tmp_path / 'out/blind/listener').glob('*.wav'))) == 4


def test_partial_replay_records_real_arrival_and_input_sample_coverage():
    import asyncio

    import numpy as np
    from aiohttp import ClientSession
    from aiohttp.test_utils import TestServer
    from duplex_v2.partial_replay import FRAME, capture
    from duplex_v2.stream_asr import nemotron_application

    def decode(available, partial):
        assert len(available(1280)) >= 1280
        partial('What is', 1280)
        assert len(available(6500)) == 6400
        return {'text': 'What is the answer?'}

    async def run():
        async with TestServer(nemotron_application(decode), host='127.0.0.1') as server:
            async with ClientSession() as session:
                receipt = await capture(session, server.make_url('/recognition'), np.zeros(5 * FRAME))
        assert receipt['status'] == 'recognized'
        assert receipt['final_text'] == 'What is the answer?'
        assert len(receipt['upload_us']) == 5
        partial, = receipt['partials']
        assert partial['input_samples'] == 1280
        assert receipt['upload_us'][0] <= partial['arrived_us'] < receipt['finish_us'] <= receipt['final_us']

    asyncio.run(run())


def test_partial_replay_scorer_cannot_see_future_or_pre_pause_hypotheses():
    from duplex_v2.partial_replay_score import partial_at

    partials = [dict(arrived_us=100_000, input_samples=1_280, text='Old words'),
                dict(arrived_us=300_000, input_samples=5_120, text='Corrected words')]
    arrivals = [item['arrived_us'] for item in partials]
    assert partial_at(partials, arrivals, 99_999, 0) == ''
    assert partial_at(partials, arrivals, 200_000, 0) == 'Old words'
    assert partial_at(partials, arrivals, 299_999, 3840) == ''
    assert partial_at(partials, arrivals, 300_000, 3840) == 'Corrected words'


def test_nemotron_timing_reports_stream_and_fallback_without_speech_content():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.stream_asr import nemotron_application

    async def exercise():
        receipts = []
        voiced = struct.pack('<f', .1) * 1920

        def decode(available, partial=None):
            assert len(available(200)) >= 200
            if partial is not None:
                partial('Provisional question.', 200)
            available(20_000)
            return {'text': 'Private synthetic question.'}

        async with TestClient(TestServer(nemotron_application(decode, audit=receipts.append))) as client:
            async with client.ws_connect('/recognition') as ws:
                await ws.send_bytes(voiced)
                assert (await ws.receive_json(timeout=1))['kind'] == 'partial'
                await ws.send_json({'kind': 'finish'})
                assert (await ws.receive_json(timeout=1))['kind'] == 'recognized'
            async with client.post('/recognize', data=voiced) as reply:
                assert reply.status == 200
                await reply.read()
        assert [row['mode'] for row in receipts] == ['websocket', 'http']
        stream, fallback = receipts
        assert 0 <= stream['first_partial_ms'] <= stream['upload_ms']
        assert fallback['first_partial_ms'] is None
        for row in receipts:
            assert row['frames'] == 1 and row['outcome'] == 'recognized'
            assert row['queue_ms'] >= 0 and row['finish_to_decode_ms'] >= 0
            assert 'question' not in str(row)

    asyncio.run(exercise())


def test_closed_nemotron_socket_stops_decoding_already_queued_audio():
    from aiohttp import ClientWSTimeout
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.stream_asr import nemotron_application

    async def exercise(finish_first):
        started, continue_decode, decoded = (threading.Event() for _ in range(3))
        seen = []
        voiced = struct.pack('<f', .1) * 1920

        def decode(available, partial=None):
            assert len(available(99_000 if finish_first else 600)) >= 600
            started.set()
            assert continue_decode.wait(3)
            seen.append(len(available(2500)))
            decoded.set()
            return {'text': 'Dummy.'}

        async with TestClient(TestServer(nemotron_application(decode))) as client:
            async with client.ws_connect('/recognition', timeout=ClientWSTimeout(ws_close=.2)) as ws:
                for _ in range(4):
                    await ws.send_bytes(voiced)
                if finish_first:
                    await ws.send_json({'kind': 'finish'})
                assert await asyncio.to_thread(started.wait, 2)
                await ws.close()
                continue_decode.set()
                assert await asyncio.to_thread(decoded.wait, 2)
        assert seen == [0]

    asyncio.run(exercise(finish_first=False))
    asyncio.run(exercise(finish_first=True))


def test_nemotron_recovers_all_frames_after_an_early_partial_stream_error():
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import NemotronListener

    async def exercise(slow_close):
        failed, retried = asyncio.Event(), asyncio.Event()
        sent = [b'a' * 7680, b'b' * 7680]

        async def partial(request):
            socket = web.WebSocketResponse(autoclose=not slow_close)
            await socket.prepare(request)
            assert await socket.receive_bytes() == sent[0]
            await socket.send_json({'kind': 'error'})
            failed.set()
            if slow_close:
                await retried.wait()
            return socket

        async def complete(request):
            assert await request.read() == b''.join(sent)
            retried.set()
            return web.json_response({'text': 'The whole question.'})

        async def microphone():
            yield sent[0]
            await failed.wait()
            yield sent[1]

        app = web.Application()
        app.router.add_get('/recognition', partial)
        app.router.add_post('/recognize', complete)
        async with TestServer(app) as server:
            listener = NemotronListener(str(server.make_url('/recognize')),
                str(server.make_url('/recognition')).replace('http:', 'ws:', 1))
            try:
                result = await asyncio.wait_for(listener.recognize_with_partials(microphone(), lambda *_: None), 2)
            finally:
                retried.set()
            assert result == 'The whole question.'

    asyncio.run(exercise(slow_close=False))
    asyncio.run(exercise(slow_close=True))


def test_nemotron_finish_timeout_tracks_decoded_sample_progress():
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import NemotronListener

    async def exercise(advancing):
        frame = b"\0" * 7680
        fallback = asyncio.Event()

        async def stream(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            assert await socket.receive_bytes() == frame
            assert await socket.receive_json() == {"kind": "finish"}
            for sample in (640, 1280, 1920):
                if socket.closed or request.transport is None or request.transport.is_closing():
                    return socket
                await socket.send_json({
                    "kind": "partial", "text": "The question",
                    "input_samples": sample if advancing else 640,
                })
                await asyncio.sleep(.07)
            if not socket.closed and request.transport and not request.transport.is_closing():
                await socket.send_json({"kind": "recognized", "text": "Streaming result"})
            return socket

        async def complete(request):
            assert await request.read() == frame
            fallback.set()
            return web.json_response({"text": "Fallback result"})

        async def microphone():
            yield frame

        app = web.Application()
        app.router.add_get("/recognition", stream)
        app.router.add_post("/recognize", complete)
        async with TestServer(app) as server:
            listener = NemotronListener(
                str(server.make_url("/recognize")),
                str(server.make_url("/recognition")).replace("http:", "ws:", 1),
            )
            listener.finish_idle_seconds = .15
            listener.finish_max_seconds = .60
            result = await asyncio.wait_for(
                listener.recognize_with_partials(microphone(), lambda *_: None), 2
            )
            assert result == ("Streaming result" if advancing else "Fallback result")
            assert fallback.is_set() == (not advancing)

    asyncio.run(exercise(advancing=True))
    asyncio.run(exercise(advancing=False))


def test_abandoned_final_recognition_discards_audio_before_the_next_request():
    from contextlib import AsyncExitStack
    import sys
    from aiohttp import ClientSession, web
    from duplex_v2.stream_asr import nemotron_application
    from duplex_v2.transport import REMOTE, open_relay

    async def exercise(handler_cancellation):
        uploaded, resume = threading.Event(), threading.Event()
        decoded = []
        voiced = struct.pack('<f', .1) * 1920 * 4

        def decode(available):
            assert len(available(99_000)) == 5120
            if not uploaded.is_set():
                uploaded.set()
                assert resume.wait(3)
            decoded.append(len(available(5120)))
            return {'text': 'Four frames.'}

        runner = web.AppRunner(nemotron_application(decode), handler_cancellation=handler_cancellation)
        await runner.setup()
        async with AsyncExitStack() as stack:
            stack.push_async_callback(runner.cleanup)
            await web.TCPSite(runner, '127.0.0.1', 0).start()
            host, port = runner.addresses[0]
            if not handler_cancellation:
                # Match the Mac path through the same relay process and its node-side TCP socket.
                source = REMOTE.replace('ports = {18126, 18127, 18128, 18131}', f'ports = {{{port}}}')
                relay = await stack.enter_async_context(await open_relay([sys.executable, '-u', '-c', source, str(port)]))
                host, port = relay.sockets[0].getsockname()[:2]
            _, writer = await asyncio.open_connection(host, port)
            headers = (f'POST /recognize HTTP/1.1\r\nHost: {host}:{port}\r\n'
                       f'Content-Length: {len(voiced)}\r\n\r\n')
            writer.write(headers.encode('ascii') + voiced)
            await writer.drain()
            try:
                assert await asyncio.to_thread(uploaded.wait, 2)
                writer.close()
                await writer.wait_closed()
                await asyncio.sleep(.15)
            finally:
                writer.close()
                resume.set()
            async with ClientSession() as client, client.post(f'http://{host}:{port}/recognize', data=voiced) as reply:
                assert await reply.json() == {'text': 'Four frames.'}
        assert decoded == [0, 5120]

    asyncio.run(exercise(handler_cancellation=False))
    asyncio.run(exercise(handler_cancellation=True))


def test_nemotron_partial_draft_waits_for_final_and_discards_a_correction():
    from struct import pack
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.speech import NemotronListener
    from duplex_v2.stream_asr import nemotron_application

    first = 'What is two plus two?'
    correction = 'What is two plus five?'

    def decode(available, partial):
        sample = available(640)[100]
        partial(first)
        available(100_000)  # The decoder stays open until the microphone endpoint.
        return dict(text=first if sample > 0 else correction)

    class Foreground(MockBackend):
        def __init__(self):
            super().__init__(0, 0, 1)
            self.prompts = []

        async def foreground_stream(self, prompt, *, history=()):
            self.prompts.append(prompt.splitlines()[0])
            yield 'Four.' if prompt.startswith(first) else 'Seven.'

    async def exercise():
        foreground = Foreground()
        events = []
        spoken = []
        buffered = asyncio.Event()
        rendered = asyncio.Event()

        class Speaker:
            async def frames(self, text):
                spoken.append(text)
                rendered.set()
                yield pack('<f', .25 if text == 'Four.' else .75) * 480

        def audit(event):
            events.append(event)
            if event['kind'] == 'first_foreground_draft_delta':
                buffered.set()

        async with TestServer(nemotron_application(decode)) as asr:
            endpoint = str(asr.make_url('/recognize'))
            partial_endpoint = str(asr.make_url('/recognition')).replace('http:', 'ws:')
            listener = NemotronListener(endpoint, partial_endpoint)
            app = application({'worker': MockBackend(0, 0, 1)}, 'worker', listener=listener, speaker=Speaker(),
                              foreground=foreground, audit=audit, prevoice=True)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                origin = str(client.make_url('/')).rstrip('/')
                async with client.ws_connect('/ws', origin=origin) as ws:
                    async def event(kind):
                        message = await ws.receive_json(timeout=1)
                        assert message['kind'] == kind, message
                        return message

                    await event('ready')
                    await ws.send_json({'kind': 'enable_readout'})
                    await event('readout_enabled')
                    for epoch, (amplitude, answer) in enumerate(((.04, 'Four.'), (-.04, 'Seven.')), start=1):
                        buffered.clear()
                        rendered.clear()
                        await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                        await event('speech_retired')
                        await event('microphone_listening')
                        await ws.send_bytes(pack('<f', amplitude) * 1920)
                        await asyncio.wait_for(buffered.wait(), 1)
                        await asyncio.wait_for(rendered.wait(), 1)
                        assert not any(row['kind'] in ('foreground_text_ready', 'first_pcm_sent')
                                       and row['server_epoch'] == epoch for row in events)
                        assert len(spoken) == epoch
                        await ws.send_json({'kind': 'mic_end', 'capture_epoch': epoch})
                        await event('microphone_recognizing')
                        await event('heard')
                        assert (await event('foreground_result'))['text'] == answer
                        await event('speech_started')
                        audio = await ws.receive(timeout=1)
                        assert audio.type == WSMsgType.BINARY
                        assert audio.data[8:] == pack('<f', .25 if epoch == 1 else .75) * 480
                        await event('speech_alignment')

        assert spoken == ['Four.', 'Four.', 'Seven.']
        assert [item['server_epoch'] for item in events if item['kind'] == 'foreground_prevoice_committed'] == [1]
        assert foreground.prompts == [first, first, correction]
        assert [item['server_epoch'] for item in events if item['kind'] == 'foreground_draft_committed'] == [1]
        assert [(item['draft_epoch'], item['reason']) for item in events
                if item['kind'] == 'foreground_draft_discarded'] == [(2, 'final_mismatch')]

    asyncio.run(exercise())


def test_prevoice_can_prepare_after_endpoint_while_final_asr_is_pending():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise(unpunctuated, resumes=False):
        final, generate, drafted, rendered = (asyncio.Event() for _ in range(4))
        history = []

        class Listener:
            partial_endpoint = 'fixture'

            async def recognize_with_partials(self, frames, note):
                question = 'While you wait what is two plus two'
                count = 0
                async for _ in frames:
                    count += 1
                    if count == 1:
                        note(question if unpunctuated else question + '?', 1280)
                    elif resumes and count == 4:
                        question = 'While you wait what is two plus five'
                        note(question, 4 * 1280)
                await final.wait()
                return question + '?'

        class Foreground:
            async def foreground_stream(self, prompt, *, history=()):
                drafted.set()
                await generate.wait()
                yield 'Seven.' if 'plus five' in prompt else 'Four.'

        class Speaker:
            async def frames(self, text):
                rendered.set()
                yield bytes(1920)

        provider = Foreground()
        app = application({'q': provider}, 'q', Speaker(), Listener(), audit=history.append,
                          prevoice=True, partial_release=unpunctuated)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    while True:
                        row = await ws.receive_json(timeout=1)
                        if row['kind'] == kind:
                            return row

                await event('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')
                await ws.send_json({'kind': 'mic_start'})
                await event('microphone_listening')
                await ws.send_bytes(struct.pack('<f', .1) * 1920)
                if unpunctuated:
                    for _ in range(2):
                        await ws.send_bytes(bytes(7680))
                await asyncio.wait_for(drafted.wait(), 1)
                if resumes:
                    drafted.clear()
                    await ws.send_bytes(struct.pack('<f', .1) * 1920)
                    for _ in range(2):
                        await ws.send_bytes(bytes(7680))
                    await asyncio.wait_for(drafted.wait(), 1)
                    assert any(row.get('reason') == 'voice_resumed' for row in history)
                assert not any(row['kind'] == 'mic_end' for row in history)
                await ws.send_json({'kind': 'mic_end'})
                await event('microphone_recognizing')
                generate.set()
                await asyncio.wait_for(rendered.wait(), 1)
                assert not any(row['kind'] == 'first_pcm_sent' for row in history)
                final.set()
                assert (await event('foreground_result'))['text'] == ('Seven.' if resumes else 'Four.')
                await event('speech_started')
                await ws.receive_bytes(timeout=1)
                assert any(row['kind'] == 'foreground_prevoice_committed' for row in history)

    for unpunctuated in (False, True):
        asyncio.run(exercise(unpunctuated))
    asyncio.run(exercise(True, resumes=True))


def test_prefetched_speech_is_bounded_and_can_close_before_commit():
    from duplex_v2.speech import PreparedSpeech

    async def exercise():
        produced = []
        waiting = asyncio.Event()
        closed = asyncio.Event()

        class Speaker:
            async def frames(self, text):
                try:
                    for i in range(8):
                        produced.append(i)
                        if i == 3:
                            waiting.set()
                        yield bytes([i])
                finally:
                    closed.set()

        prepared = PreparedSpeech(Speaker(), 'Provisional audio.')
        await asyncio.wait_for(waiting.wait(), 1)
        assert prepared.buffer.qsize() == 3 and produced == [0, 1, 2, 3]
        await prepared.close()
        assert closed.is_set() and prepared.task.cancelled()

    asyncio.run(exercise())


def test_prefetched_speech_falls_back_only_before_a_packet_is_played():
    import pytest
    from duplex_v2.speech import PreparedSpeech

    class Speaker:
        def __init__(self, fail_after_first):
            self.calls = 0
            self.fail_after_first = fail_after_first

        async def frames(self, text):
            self.calls += 1
            if self.calls == 1:
                if self.fail_after_first:
                    yield b'first'
                raise RuntimeError('speaker interrupted')
            yield b'retry'

    async def exercise():
        speaker = Speaker(False)
        prepared = PreparedSpeech(speaker, 'A sentence.')
        assert [frame async for frame in prepared.frames()] == [b'retry']
        await prepared.close()
        assert speaker.calls == 2

        speaker = Speaker(True)
        prepared = PreparedSpeech(speaker, 'A sentence.')
        frames = prepared.frames()
        assert await anext(frames) == b'first'
        with pytest.raises(RuntimeError, match='speaker interrupted'):
            await anext(frames)
        await prepared.close()
        assert speaker.calls == 1

    asyncio.run(exercise())


@pytest.mark.parametrize('first_action', ['wait', 'backchannel', 'inflight', 'deadline', 'midreply'])
def test_model_pause_keeps_capture_and_retires_superseded_speech(first_action):
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.foreground_contract import BACKCHANNEL, WAIT
    from duplex_v2.live import application

    async def exercise():
        seen = asyncio.Queue()
        first_probe = asyncio.Event()
        first_closed = asyncio.Event()
        voiced = struct.pack('<f', .1) * 1920
        quiet = bytes(7680)
        traces = []
        utterance = 'How many minutes are in'
        complete = utterance + ' two hours'

        class Listener:
            partial_endpoint = True

            async def recognize_with_partials(self, frames, note):
                text = ''
                async for frame in frames:
                    if frame == voiced:
                        text = complete if text else utterance
                        note(text, 21 * 1280 if text == complete else 1280)
                    seen.put_nowait(None)
                return text

        class Foreground:
            async def foreground_turn_stream(self, text, **options):
                assert options['state'] == 'idle'
                if options['pause_ms'] == 2720:
                    assert first_action == 'deadline' and text == utterance
                    yield dict(delta=dict(content='How many hours?'), finish_reason='stop')
                    return
                if options['pause_ms'] == 960:
                    assert first_action in {'wait', 'deadline', 'midreply'} and text == utterance
                    response = 'How many hours?' if first_action == 'midreply' else WAIT
                    yield dict(delta=dict(content=response), finish_reason='stop')
                    return
                assert options['pause_ms'] == 240
                if text == utterance:
                    first_probe.set()
                    try:
                        if first_action == 'inflight':
                            await asyncio.Future()
                        marker = BACKCHANNEL + ' Mm-hm.' if first_action == 'backchannel' else WAIT
                        yield dict(delta=dict(content=marker[:4]), finish_reason=None)
                        yield dict(delta=dict(content=marker[4:]), finish_reason=None)
                    finally:
                        first_closed.set()
                else:
                    assert text == complete
                    yield dict(delta=dict(content='Two hours is 120 minutes.'), finish_reason=None)
                yield dict(delta={}, finish_reason='stop')

        class Speaker:
            async def frames(self, text):
                assert text in {'Mm-hm.', 'Two hours is 120 minutes.', 'How many hours?'}
                yield voiced

        app = application({'local': MockBackend()}, 'local', Speaker(), Listener(),
                          audit=traces.append, foreground=Foreground(), model_turns=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    while (received := await ws.receive(timeout=1)).type == WSMsgType.TEXT:
                        value = received.json()
                        if value['kind'] == kind:
                            return value
                    raise AssertionError(received)

                async def send(pcm):
                    await ws.send_bytes(pcm)
                    await asyncio.wait_for(seen.get(), 1)

                assert (await event('ready'))['model_turns']
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                await event('microphone_listening')
                await send(voiced)
                for _ in range(3):
                    await send(quiet)
                await asyncio.wait_for(first_probe.wait(), 1)
                if first_action in {'wait', 'deadline', 'midreply'}:
                    await asyncio.wait_for(first_closed.wait(), 1)
                elif first_action == 'backchannel':
                    assert (await event('speech_started'))['continuing']
                    await ws.receive_bytes(timeout=1)
                for _ in range(8):
                    await send(quiet)
                assert not any(row['kind'] == 'mic_end' for row in traces)
                assert [row['pause_ms'] for row in traces if row['kind'] == 'foreground_pause_probe'] == [240]
                await send(quiet)
                if first_action == 'midreply':
                    assert (await event('microphone_endpoint'))['capture_epoch'] == 1
                    assert (await event('heard'))['text'] == utterance
                    assert (await event('foreground_result'))['text'] == 'How many hours?'
                    assert [row['pause_ms'] for row in traces if row['kind'] == 'foreground_pause_probe'] == [240, 960]
                    return
                for _ in range(7):
                    await send(quiet)
                assert not any(row['kind'] == 'mic_end' for row in traces)
                if first_action == 'deadline':
                    for _ in range(15):
                        await send(quiet)
                    assert (await event('microphone_endpoint'))['capture_epoch'] == 1
                    assert (await event('heard'))['text'] == utterance
                    assert (await event('foreground_result'))['text'] == 'How many hours?'
                    assert [row['pause_ms'] for row in traces if row['kind'] == 'foreground_pause_probe'] == [240, 960, 2720]
                    return
                await send(voiced)
                await asyncio.wait_for(first_closed.wait(), 1)
                if first_action == 'inflight':
                    assert any(row['kind'] == 'foreground_pause_superseded' for row in traces)
                if first_action == 'backchannel':
                    await event('speech_retired')
                for _ in range(3):
                    await send(quiet)
                assert (await event('microphone_endpoint'))['capture_epoch'] == 1
                assert (await event('heard'))['text'] == complete
                assert (await event('foreground_result'))['text'] == 'Two hours is 120 minutes.'
                assert not (await event('speech_started')).get('continuing')
                await ws.receive_bytes(timeout=1)
                probes = [row['pause_ms'] for row in traces if row['kind'] == 'foreground_pause_probe']
                assert probes == ([240, 960, 240] if first_action == 'wait' else [240, 240])

    asyncio.run(exercise())


def test_background_task_prefers_latest_turn_under_the_escaped_wire_limit():
    from duplex_v2.runtime import MAX_BACKGROUND_CHARS, background_task_question

    history = [dict(role='assistant', content=f'previous {index}') for index in range(5)]
    latest = 'Actually, use the second set of dates.'
    short = json.loads(background_task_question('Compare both dates.', 'Two sets.', history, latest))
    assert short['recent_turns'] == [*history[-3:], dict(role='user', content=latest)]

    summary = ('quoted "fact"\\\n' * 155).strip()
    oversized = background_task_question('Compare both dates.', summary, history, ('"item"\\\n' * 2000) + latest)
    assert len(oversized) <= MAX_BACKGROUND_CHARS
    packed = json.loads(oversized)
    assert packed['goal'] == 'Compare both dates.'
    assert packed['context_summary']
    assert packed['recent_turns'][-1]['content'].startswith('…')
    assert packed['recent_turns'][-1]['content'].endswith(latest)


def test_model_pause_routes_tools_to_swapped_worker_and_retires_both_pending_requests():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        voiced = struct.pack('<f', .1) * 1920
        prompts = iter(['Compare the dates', 'What is seven times six', 'Actually use the other dates', 'Stop the task'])
        operations = iter(['delegate_task', None, 'redirect_task', 'cancel_task'])
        traces = []

        class Listener:
            partial_endpoint = True

            async def recognize_with_partials(self, frames, note):
                text = next(prompts)
                async for frame in frames:
                    if frame == voiced:
                        note(text, 1280)
                return text

        class Foreground:
            async def foreground_turn_stream(self, text, **options):
                name = next(operations)
                assert options['state'] == ('idle' if name == 'delegate_task' else 'task_pending')
                if name is None:
                    yield dict(delta=dict(content='Forty-two.'), finish_reason='stop')
                    return
                yield dict(delta=dict(content='One moment.'), finish_reason=None)
                arguments = {} if name == 'cancel_task' else dict(goal=text, context_summary='Two date options.')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(name=name, arguments=json.dumps(arguments)))]),
                           finish_reason='tool_calls')

        class Worker:
            def __init__(self):
                self.request = asyncio.Queue()
                self.retired = asyncio.Event()

            async def ask_async(self, question):
                self.request.put_nowait(json.loads(question))
                try:
                    await asyncio.Future()
                finally:
                    self.retired.set()

        first, second = Worker(), Worker()
        app = application({'first': first, 'second': second}, 'first', listener=Listener(), audit=traces.append,
                          foreground=Foreground(), model_turns=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    while True:
                        value = await ws.receive_json(timeout=1)
                        if value['kind'] == kind:
                            return value
                        assert value['kind'] not in {'foreground_failed', 'background_result'}, value

                async def ask(epoch):
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                    await event('microphone_listening')
                    await ws.send_bytes(voiced)
                    for _ in range(3):
                        await ws.send_bytes(bytes(7680))
                    assert (await event('microphone_endpoint'))['capture_epoch'] == epoch

                await event('ready')
                await ask(1)
                assert (await event('background_started'))['provider'] == 'first'
                initial = await asyncio.wait_for(first.request.get(), 1)
                assert initial['goal'] == 'Compare the dates'
                assert initial['recent_turns'] == [dict(role='user', content='Compare the dates')]
                await ask(2)
                assert (await event('foreground_result'))['text'] == 'Forty-two.'
                assert not first.retired.is_set()
                await ws.send_json(dict(kind='select_background_model', provider='second'))
                await event('background_model_selected')
                await ask(3)
                assert (await event('background_started'))['provider'] == 'second'
                redirected = await asyncio.wait_for(second.request.get(), 1)
                assert redirected['goal'] == 'Actually use the other dates'
                assert {'role': 'user', 'content': 'Compare the dates'} in redirected['recent_turns']
                assert {'role': 'assistant', 'content': 'Forty-two.'} in redirected['recent_turns']
                assert redirected['recent_turns'][-1] == dict(role='user', content='Actually use the other dates')
                await asyncio.wait_for(first.retired.wait(), 1)
                await ask(4)
                await event('background_task_retired')
                await asyncio.wait_for(second.retired.wait(), 1)
                assert not any(row['kind'] == 'background_result' for row in traces)

    asyncio.run(exercise())


def test_partial_endpoint_holds_unfinished_question_and_releases_a_fresh_complete_question():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    class Listener:
        partial_endpoint = 'loopback-fixture'

        def __init__(self):
            self.arrivals = asyncio.Queue()

        async def recognize_with_partials(self, incoming, note):
            count = 0
            async for pcm in incoming:
                count += 1
                if count == 1:
                    fast = struct.unpack_from('<f', pcm)[0] > 0
                    text = 'What is four plus four?' if fast else 'What is seven plus?'
                    note(text, 1280)
                if not fast and count == 26:
                    text = 'What is seven plus four?'
                    note(text, 26 * 1280)
                self.arrivals.put_nowait(count)
            return text

    class Foreground(MockBackend):
        async def foreground_stream(self, prompt, *, history=()):
            yield 'Eight.' if prompt.startswith('What is four') else 'Eleven.'

    async def exercise():
        listener, evidence = Listener(), []
        app = application({'local': Foreground(0, 0, 1)}, 'local', listener=listener,
                          audit=evidence.append, partial_release=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    received = await ws.receive_json(timeout=1)
                    assert received['kind'] == kind, received
                    return received

                async def send(pcm, count):
                    await ws.send_bytes(pcm)
                    assert await asyncio.wait_for(listener.arrivals.get(), 1) == count

                async def start(epoch):
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                    await event('speech_retired')
                    await event('microphone_listening')

                assert (await event('ready'))['partial_endpoint'] is True
                quiet = bytes(7680)
                await start(1)
                await send(struct.pack('<f', .1) * 1920, 1)
                for count in range(2, 5):
                    await send(quiet, count)
                assert (await event('microphone_endpoint'))['capture_epoch'] == 1
                await event('heard')
                assert (await event('foreground_result'))['text'] == 'Eight.'
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})

                await start(2)
                await send(struct.pack('<f', -.1) * 1920, 1)
                for count in range(2, 26):
                    await send(quiet, count)
                assert not any(row['kind'] == 'mic_end' and row['server_epoch'] == 2 for row in evidence)
                await send(struct.pack('<f', -.1) * 1920, 26)
                for count in range(27, 30):
                    await send(quiet, count)
                assert (await event('microphone_endpoint'))['capture_epoch'] == 2
                assert (await event('heard'))['text'] == 'What is seven plus four?'
                assert (await event('foreground_result'))['text'] == 'Eleven.'
        assert [(event['frames'], event['reason']) for event in evidence if event['kind'] == 'mic_end'] == [
            (4, 'partial_question'), (29, 'partial_question')]
        ends = [event for event in evidence if event['kind'] == 'mic_end']
        assert [event['partial_last_voiced_frame'] for event in ends] == [1, 26]
        assert all(event['partial_fresh'] and event['partial_question_mark'] and 'text' not in event for event in ends)

    asyncio.run(exercise())


def test_partial_endpoint_rejects_a_question_from_before_resumed_audio():
    from duplex_v2.speech import PartialTurnEndpoint

    endpoint = PartialTurnEndpoint()
    voiced = struct.pack('<f', .1) * 1920
    quiet = bytes(7680)
    soft_syllable = struct.pack('<f', .012) * 480 + bytes(5760)
    assert endpoint.observe(voiced) is None
    endpoint.partial('What is seven plus four?', 1280, True)
    assert endpoint.observe(quiet) is None
    assert endpoint.observe(soft_syllable) is None
    # Repeated, older text cannot make a previous question current.
    endpoint.partial('What is seven plus four?', 3840, True)
    assert [endpoint.observe(quiet) for _ in range(12)] == [None] * 11 + ['quiet_fallback']
    assert endpoint.evidence()['partial_fresh'] is False


def test_semantic_listener_preserves_hesitation_and_finishes_without_browser_timeout():
    from contextlib import nullcontext
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.speech import SemanticListener
    from duplex_v2.stream_asr import semantic_application

    class ArrivalScript:
        session = staticmethod(nullcontext)

        def __init__(self):
            self.spm = self
            self.first_pause = asyncio.Event()

        def reset(self):
            self.frames = 0

        def decode(self, tokens):
            return ' '.join({4: 'Can you tell me', 5: 'a cookie recipe?'}[token] for token in tokens)

        def step(self, _frame, verify_input):
            self.frames += 1
            if self.frames == 32:
                self.first_pause.set()
            return {'token': {1: 4, 33: 5}.get(self.frames, 3), 'heads': [[.6]] * 4}

    async def exercise():
        import struct

        arrivals = ArrivalScript()
        async with TestServer(semantic_application(arrivals)) as asr_server:
            url = str(asr_server.make_url('/semantic')).replace('http:', 'ws:')
            audit = []
            asr = SemanticListener(url)
            app = application({'local': MockBackend(0, 0, 1)}, 'local', listener=asr, audit=audit.append)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                origin = str(client.make_url('/')).rstrip('/')
                async with client.ws_connect('/ws', origin=origin) as ws:
                    async def event(kind):
                        response = await ws.receive_json(timeout=1)
                        assert response['kind'] == kind, response
                        return response

                    assert (await event('ready'))['semantic_endpoint'] is True
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                    await event('speech_retired')
                    await event('microphone_listening')
                    voiced = struct.pack('<f', .2) * 1920
                    for frame in [voiced] * 2 + [bytes(7680)] * 30:
                        await ws.send_bytes(frame)
                    await asyncio.wait_for(arrivals.first_pause.wait(), 1)
                    assert not any(entry['kind'] == 'mic_end' for entry in audit)
                    for frame in [voiced] * 2 + [bytes(7680)] * 3:
                        await ws.send_bytes(frame)
                    assert (await event('microphone_endpoint'))['capture_epoch'] == 1
                    assert (await event('heard'))['text'] == 'Can you tell me a cookie recipe?'
                    await event('foreground_result')
                    stop, = [entry for entry in audit if entry['kind'] == 'mic_end']
                    assert stop['reason'] == 'semantic' and stop['frames'] == 37
                    await ws.send_bytes(bytes(7680))  # A packet already in flight after the endpoint.
                    await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': 2})
                    await event('speech_retired')
                    await event('microphone_listening')

    asyncio.run(exercise())


def test_ami_fit_only_releases_after_a_causal_pause_candidate(tmp_path):
    import numpy as np
    import pytest
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.ami_endpoint import LiveEndpoint
    from duplex_v2.live import application

    config = dict(decision_ms=240, max_takeover=.15)
    fit = dict(config=config, location=[0] * 10, scale=[1] * 10, weight=[0] * 8 + [-1, 0],
               bias=-.02, threshold_logit=0)
    model = tmp_path / 'endpoint.json'
    model.write_text(json.dumps(fit))
    report = tmp_path / 'result.json'
    heldout = dict(premature_takeover=.16, handoff_recall=.6, pauses=300, handoffs=600)

    def write_report():
        report.write_text(json.dumps(dict(
            config=config, causal_audio_features=True, measured_after_user_release_ms=240,
            scores=dict(heldout=heldout))))

    def identity():
        return sha256(sha256(model.read_bytes()).digest() + sha256(report.read_bytes()).digest()).hexdigest()

    write_report()
    with pytest.raises(ValueError, match='digest differs'):
        LiveEndpoint.load(tmp_path, '0' * 64)
    with pytest.raises(ValueError, match='did not qualify'):
        LiveEndpoint.load(tmp_path, identity())
    rejected_identity = identity()
    heldout['premature_takeover'] = .14
    write_report()
    with pytest.raises(ValueError, match='digest differs'):
        LiveEndpoint.load(tmp_path, rejected_identity)
    selected_identity = identity()
    endpoint = LiveEndpoint.load(tmp_path, selected_identity)

    def speech(sweep):
        time = np.arange(14 * 1920) / 24000
        samples = (.08 * np.sin(2 * np.pi * (220 * time + sweep * time ** 2))).astype('<f4')
        return [frame.tobytes() for frame in np.split(samples, 14)]

    class Listener:
        async def recognize(self, pcm):
            assert len(pcm) == (14 + 30 + 14 + 3) * 7680
            return 'How many minutes are there in two hours?'

    async def exercise():
        held, audit = asyncio.Event(), []

        def observe(row):
            audit.append(row)
            if row['kind'] == 'acoustic_endpoint_candidate' and not row['release']:
                held.set()

        app = application({'local': MockBackend(0, 0, 1)}, 'local', listener=Listener(),
                          audit=observe, acoustic_endpoint=endpoint)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def receive(kind):
                    result = await ws.receive_json(timeout=1)
                    assert result['kind'] == kind
                    return result

                assert (await receive('ready'))['acoustic_endpoint']
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                await receive('speech_retired')
                await receive('microphone_listening')
                for frame in speech(50) + [bytes(7680)] * 30:
                    await ws.send_bytes(frame)
                await asyncio.wait_for(held.wait(), 1)
                assert not any(row['kind'] == 'mic_end' for row in audit)
                for frame in speech(-50) + [bytes(7680)] * 3:
                    await ws.send_bytes(frame)
                assert (await receive('microphone_endpoint'))['capture_epoch'] == 1
                await receive('heard')
                await receive('foreground_result')
                await ws.send_bytes(bytes(7680))
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 2})
                await receive('speech_retired')
                await receive('microphone_listening')

        candidates = [row for row in audit if row['kind'] == 'acoustic_endpoint_candidate']
        assert [(row['frames'], row['release']) for row in candidates] == [(17, False), (61, True)]
        assert audit[0]['acoustic_endpoint_sha256'] == selected_identity

    asyncio.run(exercise())


def test_live_followup_keeps_recent_user_context_local():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    class Listener:
        async def recognize(self, pcm):
            return {1: 'Convert five miles to kilometres.', 2: 'And ten?',
                    3: 'Ask the background model to check the sum.', 4: 'What is a funnel for?'}[pcm[0]]

    class Background(MockBackend):
        def ask_stream(self, question):
            assert question == 'check the sum.'
            yield 'Verified sum.'

    async def exercise():
        requests = []

        async def answer(request):
            requests.append(await request.json())
            chunk = {"choices": [{"delta": {"content": "Distance converted."}}]}
            return web.Response(text=f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n')

        vllm = web.Application()
        vllm.router.add_post('/v1/chat/completions', answer)
        async with TestServer(vllm) as model:
            local = LocalVLLM('qwen', str(model.make_url('/v1/chat/completions')))
            audit = []
            app = application({'local': MockBackend(0, 0, 1), 'background': Background()}, 'local',
                              listener=Listener(), audit=audit.append, foreground=local)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                origin = str(client.make_url('/')).rstrip('/')
                async with client.ws_connect('/ws', origin=origin) as ws:
                    await ws.receive_json()
                    await ws.send_json({'kind': 'select_background_model', 'provider': 'background'})
                    assert (await ws.receive_json())['provider'] == 'background'
                    for epoch, outcome in [(1, 'foreground_result'), (2, 'foreground_result'),
                                            (3, 'background_result'), (4, 'foreground_result')]:
                        if epoch == 4:
                            await ws.send_json({'kind': 'select_background_model', 'provider': 'local'})
                            assert (await ws.receive_json())['provider'] == 'local'
                        await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                        assert (await ws.receive_json())['kind'] == 'speech_retired'
                        assert (await ws.receive_json())['kind'] == 'microphone_listening'
                        await ws.send_bytes(bytes([epoch]) + bytes(7679))
                        await ws.send_json({'kind': 'mic_end', 'capture_epoch': epoch})
                        assert (await ws.receive_json())['kind'] == 'microphone_recognizing'
                        assert (await ws.receive_json())['kind'] == 'heard'
                        if epoch == 3:
                            assert (await ws.receive_json())['kind'] == 'background_started'
                        response = await ws.receive_json(timeout=1)
                        assert response['kind'] == outcome
                        if epoch == 3:
                            assert response['text'] == 'Verified sum.' and not response['error']

        first, second, after_switch = [row['messages'] for row in requests]
        assert len(first) == 2 and first[-1]['content'].startswith('Convert five miles to kilometres.')
        assert second[1] == {'role': 'user', 'content': 'Convert five miles to kilometres.'}
        assert second[-1]['content'].startswith('And ten?')
        assert after_switch[-1]['content'].startswith('What is a funnel for?')
        assert audit[0]['dedicated_foreground']

    asyncio.run(exercise())


def test_spoken_cancel_blocks_result_completed_during_capture():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        started, release, completed = threading.Event(), threading.Event(), threading.Event()
        ready_logged = asyncio.Event()
        audit = []

        def observe(event):
            audit.append(event)
            if event['kind'] == 'background_ready':
                ready_logged.set()

        class Backend(MockBackend):
            def ask_stream(self, question):
                if question == "old task":
                    started.set()
                    release.wait(2)
                    completed.set()
                yield question

        class Listener:
            async def recognize_stream(self, frames):
                async for _ in frames:
                    pass
                return "Never mind, cancel that. What is a funnel for?"

        app = application({"local": Backend()}, "local", listener=Listener(), audit=observe)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                async def event(kind):
                    message = await ws.receive_json(timeout=1)
                    assert message["kind"] == kind, message
                    return message

                await event("ready")
                await ws.send_json({"kind": "delegate", "question": "old task"})
                old = await event("background_started")
                try:
                    assert await asyncio.to_thread(started.wait, 1)
                    await ws.send_json({"kind": "mic_start"})
                    await event("speech_retired")
                    await event("microphone_listening")
                    await ws.send_bytes(bytes(7680))
                    release.set()
                    assert await asyncio.to_thread(completed.wait, 1)
                    await asyncio.wait_for(ready_logged.wait(), 1)
                    await ws.send_json({"kind": "mic_end"})
                    await event("microphone_recognizing")
                    await event("heard")
                    retired = await event("background_task_retired")
                    assert retired["revision"] > old["revision"]
                    assert (await event("foreground_result"))["text"].startswith("What is a funnel for?")
                    await ws.send_json({"kind": "delegate", "question": "current task"})
                    fresh = await event("background_started")
                    assert (await event("background_result"))["text"] == "current task"
                    assert [row['revision'] for row in audit if row['kind'] == 'background_result'] == [fresh['revision']]
                    marked, = [row for row in audit if row['kind'] == 'background_retired']
                    assert (marked['retired_revision'], marked['revision'], marked['reason'], marked['source']) == (
                        old['revision'], retired['revision'], 'cancel', 'microphone')
                    assert [row['source'] for row in audit if row['kind'] == 'background_started'] == [
                        'control', 'control',
                    ]
                finally:
                    release.set()

    asyncio.run(exercise())


def test_spoken_record_shorthand_redirects_only_a_known_pending_lookup(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application, spoken_request
    from evals.recovery_worker import RecordWorld

    records = {'Cedar Beacon': {'inspection code': 'cobalt seven'},
               'Birch Harbour': {'inspection code': 'amber nine'}}
    correction = "Actually, I meant two hours."
    assert spoken_request(correction, records) == ('foreground', correction)
    assert spoken_request('Never mind, cancel that.') == ('foreground', 'Never mind, cancel that.')
    assert spoken_request('Please drop that pending lookup.') == ('cancel', '')
    assert spoken_request('I no longer need the search result.', pending_task=True) == ('cancel', '')
    assert spoken_request('Do I need the search result?', pending_task=True) == (
        'foreground', 'Do I need the search result?')
    named = 'Cancel the Birch Harbor lookup. I no longer need it.'
    assert spoken_request(named, pending_task=True, pending_project='Birch Harbour') == ('cancel', 'I no longer need it.')
    assert spoken_request(named, pending_task=True, pending_project='Cedar Beacon') == ('foreground', named)
    assert spoken_request(named, pending_project='Birch Harbour') == ('foreground', named)
    for hedged in ('Maybe cancel the Birch Harbour lookup.', 'She said cancel the Birch Harbour lookup.'):
        assert spoken_request(hedged, pending_task=True, pending_project='Birch Harbour') == ('foreground', hedged)
    shorthand = "Actually, make that Birch Harbor."
    assert spoken_request(shorthand) == ('foreground', shorthand)
    for redirect in (shorthand, 'Please get the result for Birch Harbor instead of the earlier site.'):
        assert spoken_request(redirect, records, pending_field='visitor telescope number') == (
            'redirect', ('visitor telescope number', 'Birch Harbour'))
    unknown = 'Please get the result for Ash Way instead of the earlier site.'
    assert spoken_request(unknown, records) == ('foreground', unknown)
    full = 'Actually, check the inspection code for Birch Harbor instead.'
    assert spoken_request(full, records) == ('redirect', ('inspection code', 'Birch Harbour'))
    assert spoken_request(full, ()) == ('lookup', full)
    unrelated = 'Actually, check the inspection code for Birch Harbour or Cedar Beacon instead.'
    assert spoken_request(unrelated, records)[0] != 'redirect'

    class Listener:
        async def recognize(self, pcm):
            return 'Please get the result for Birch Harbor instead of the earlier site.'

    class Foreground:
        async def foreground_register(self, *args, **kwargs):
            raise AssertionError('A scoped spoken redirect should bypass the model')

    async def exercise():
        audit = []
        release_old = threading.Event()
        ready_old = asyncio.Event()
        read = RecordWorld.read

        def read_after_release(world, identity, project, field, revision):
            if project == 'Cedar Beacon':
                assert release_old.wait(2)
            return read(world, identity, project, field, revision)

        def observe(event):
            audit.append(event)
            if event['kind'] == 'background_ready' and event['revision'] == 1:
                assert event['verified_record'] and not event['failed']
                ready_old.set()

        monkeypatch.setattr(RecordWorld, 'read', read_after_release)
        app = application({'local': MockBackend(0, 0, 1)}, 'local', listener=Listener(),
                          records=records, audit=observe,
                          foreground=Foreground(), model_register=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    response = await ws.receive_json(timeout=2)
                    assert response['kind'] == kind
                    return response

                await event('ready')
                await ws.send_json(dict(kind='delegate', question='Check the inspection code for Cedar Beacon.'))
                original = await event('background_started')
                await ws.send_json(dict(kind='mic_start'))
                await event('speech_retired')
                await event('microphone_listening')
                await ws.send_bytes(bytes(7680))
                release_old.set()
                await asyncio.wait_for(ready_old.wait(), 1)
                await ws.send_json(dict(kind='mic_end'))
                await event('microphone_recognizing')
                await event('heard')
                replacement = await event('background_started')
                result = await event('background_result')
                assert result['revision'] == replacement['revision'] > original['revision']
                assert result['receipt']['project'] == 'Birch Harbour' and result['receipt']['value'] == 'amber nine'
                assert [(row['reason'], row['retired_revision']) for row in audit
                        if row['kind'] == 'background_retired'] == [('replaced', original['revision'])]
                assert [row['revision'] for row in audit if row['kind'] == 'background_result'] == [result['revision']]
                assert sum(row['kind'] == 'register_spoken_redirect' for row in audit) == 1

    asyncio.run(exercise())


def test_register_prevoice_waits_for_exact_final_transcript_before_audio_or_dispatch():
    import pytest
    pytest.importorskip('aiohttp')
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise(mode):
        partial = 'What number should I use' if mode == 'unpunctuated' else 'What number should I use?'
        final = 'What number is on the second sheet?' if mode == 'corrected' else partial
        release = asyncio.Event()
        prepared = asyncio.Event()
        decisions, audio, evidence = [], [], []

        class Listener:
            partial_endpoint = 'fixture'

            async def recognize_with_partials(self, frames, note):
                async for _ in frames:
                    note(partial, 1280)
                await release.wait()
                return final

        class Foreground:
            async def foreground_register(self, question, *, history=(), pending=None):
                decisions.append(question)
                if mode == 'lookup':
                    prepared.set()
                    return 'lookup_record', ('inspection code', 'Cedar Beacon')
                return 'answer', 'Two.' if question == final else 'One.'

        class Speaker:
            async def frames(self, text):
                audio.append(text)
                prepared.set()
                yield bytes(1920)

        app = application({'worker': MockBackend(0, 0, 1)}, 'worker', Speaker(), Listener(),
                          foreground=Foreground(), model_register=True, prevoice=True, partial_release=True,
                          audit=evidence.append, records={'Cedar Beacon': {'inspection code': 'blue two'}})
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    while True:
                        row = await ws.receive_json(timeout=2)
                        if row['kind'] == kind:
                            return row

                await event('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')
                await ws.send_json({'kind': 'mic_start'})
                await event('microphone_listening')
                await ws.send_bytes(struct.pack('<f', .1) * 1920)
                if mode == 'unpunctuated':
                    for _ in range(2):
                        await ws.send_bytes(bytes(7680))
                await asyncio.wait_for(prepared.wait(), 1)
                assert decisions == [partial]
                assert not any(row['kind'] in ('first_pcm_sent', 'background_started') for row in evidence)
                await ws.send_json({'kind': 'mic_end'})
                await event('microphone_recognizing')
                release.set()
                await event('heard')
                if mode == 'lookup':
                    await event('background_started')
                    assert decisions == [partial]
                    assert not audio
                else:
                    assert (await event('foreground_result'))['text'] == 'Two.'
                    await event('speech_started')
                    await ws.receive_bytes(timeout=2)
                    assert decisions == ([partial, final] if mode == 'corrected' else [partial])
                    assert audio == (['One.', 'Two.'] if mode == 'corrected' else ['Two.'])
                    assert any(row['kind'] == 'foreground_prevoice_committed'
                               for row in evidence) == (mode != 'corrected')

    for mode in ('matching', 'unpunctuated', 'corrected', 'lookup'):
        asyncio.run(exercise(mode))


def test_mac_switch_reads_keychain_before_opening_room(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip('aiohttp')
    from duplex_v2 import live, qwen_live_probe

    services = []

    def unavailable(service):
        services.append(service)
        return ''

    monkeypatch.setattr(qwen_live_probe, 'keychain_key', unavailable)
    output = tmp_path / 'room'
    with pytest.raises(RuntimeError, match='Astra Keychain item is unavailable'):
        asyncio.run(live.run('unused', 8877, None, output, astra_keychain_service='duplex-gpt-live'))
    assert services == ['duplex-gpt-live']
    assert not output.exists()
    with pytest.raises(ValueError, match='room has expired'):
        asyncio.run(live.run('unused', 8877, None, output, astra_keychain_service='duplex-gpt-live',
                             room_minutes=45, room_expiry=1))
    assert services == ['duplex-gpt-live']


def test_model_register_resolves_spoken_names_without_choosing_ambiguous_matches():
    from duplex_v2.live import resolve_spoken_project

    register = ['Cedar Beacon', 'Birch Harbour', 'Rowan Works']
    assert resolve_spoken_project('Cela beacon', register) == 'Cedar Beacon'
    assert resolve_spoken_project('Sidabon', register) == 'Cedar Beacon'
    assert resolve_spoken_project('Birch Harber', register) == 'Birch Harbour'
    assert resolve_spoken_project('Birch Harber', [*register, 'Birch Harbar']) is None
    assert resolve_spoken_project('Cedar', register) is None
    assert resolve_spoken_project('Cedar Beacon', [*register, 'Cedar Bacon']) == 'Cedar Beacon'


def test_local_foreground_reuses_connection_and_recovers_after_early_stream_close():
    from contextlib import aclosing
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    from duplex_v2.providers import LocalVLLM

    async def exercise():
        peers = []
        release = asyncio.Event()
        chunk = b'data: {"choices":[{"delta":{"content":"Answer."}}]}\n'

        async def answer(request):
            peers.append(request.transport)
            payload = await request.json()
            if payload['messages'][-1]['content'].endswith('Hold stream'):
                response = web.StreamResponse()
                await response.prepare(request)
                await response.write(chunk)
                await release.wait()
                return response
            return web.Response(body=chunk + b'data: [DONE]\n')

        app = web.Application()
        app.router.add_post('/answer', answer)
        async with TestServer(app) as server, ClientSession() as session:
            foreground = LocalVLLM('fixture', str(server.make_url('/answer')), session=session)
            for text in ('First', 'Second'):
                assert len([choice async for choice in foreground.foreground_turn_stream(text, pause_ms=240)]) == 1
            assert peers[0] is peers[1]
            async with aclosing(foreground.foreground_turn_stream('Hold stream', pause_ms=240)) as stream:
                await anext(stream)
            release.set()
            assert len([choice async for choice in foreground.foreground_turn_stream('New turn', pause_ms=240)]) == 1
            assert peers[-1] is not peers[-2] and not session.closed

    asyncio.run(exercise())


def test_worker_exact_integer_tools_are_bounded_and_handle_non_coprime_constraints():
    from duplex_v2.worker_math import integer_expression, least_positive_solution

    assert integer_expression('(24 * 3 - 6) // 2') == 33
    assert least_positive_solution([2, 5], [6, 9]) == 14
    assert least_positive_solution([0, 0], [4, 6]) == 12
    assert least_positive_solution([1, 2], [4, 6]) is None
    for invalid in ('2 ** 100', '[1][0]', '8 // 3', 'True', '9 % 0'):
        with pytest.raises(ValueError):
            integer_expression(invalid)
    with pytest.raises(ValueError):
        least_positive_solution([True], [3])


def test_local_reasoning_worker_requires_complete_final_content():
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.providers import LocalVLLM, LOCAL_WORKER_REASONING_TOKENS

    async def exercise():
        answers = iter([('stop', 'Forty-two.'), ('length', 'Incomplete'), ('stop', '<think>Hidden</think>'),
                        ('tool_calls', None)])

        async def answer(request):
            payload = await request.json()
            assert payload['messages'][-1]['content'] == 'Calculate the exact answer.'
            assert payload['chat_template_kwargs'] == {'enable_thinking': True}
            assert payload['include_reasoning'] is False and payload['stream'] is False
            assert payload['thinking_token_budget'] == 2048 and payload['max_tokens'] == 2304
            assert payload['tool_choice'] == 'auto' and 'parallel_tool_calls' not in payload
            finish, text = next(answers)
            message = dict(reasoning='hidden fixture', content=text)
            if finish == 'tool_calls':
                message['tool_calls'] = [dict(type='function', function=dict(
                    name='calculate_integer', arguments='{"expression":"7 * 6"}'))]
            return web.json_response(dict(choices=[dict(finish_reason=finish, message=message)]))

        app = web.Application()
        app.router.add_post('/answer', answer)
        async with TestServer(app) as server:
            worker = LocalVLLM('fixture', str(server.make_url('/answer')), reasoning_budget=LOCAL_WORKER_REASONING_TOKENS)
            assert await worker.ask_async('Calculate the exact answer.') == 'Forty-two.'
            for _ in range(2):
                with pytest.raises(ValueError, match='complete bounded final answer'):
                    await worker.ask_async('Calculate the exact answer.')
            assert await worker.ask_async('Calculate the exact answer.') == 'The answer is 42.'
            assert worker.foreground_turn_payload('Hello', pause_ms=240)['chat_template_kwargs'] == {
                'enable_thinking': False}

    asyncio.run(exercise())


@pytest.mark.parametrize('calculate', [False, True])
def test_gemini_worker_sends_only_selected_task_and_has_a_room_budget(calculate):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    from duplex_v2.providers import GeminiWorker

    async def exercise():
        calls = []

        async def response(request):
            assert request.headers['x-goog-api-key'] == 'fixture-key'
            calls.append(await request.json())
            part = (dict(functionCall=dict(name='calculate_integer', args=dict(expression='7*6')))
                    if calculate else dict(text='Forty-two.'))
            return web.json_response({'candidates': [{'finishReason': 'STOP', 'content': {'parts': [
                {'thought': True, 'text': 'Internal notes.'}, part]}}]})

        app = web.Application()
        app.router.add_post('/gemini-3.1-flash-lite:generateContent', response)
        async with TestServer(app) as server, ClientSession() as session:
            worker = GeminiWorker(session, 'fixture-key', max_requests=1)
            worker.endpoint = str(server.make_url('')).rstrip('/')
            expected = 'The answer is 42.' if calculate else 'Forty-two.'
            assert await worker.ask_async('What is seven times six?') == expected
            assert calls[0]['contents'] == [{'role': 'user', 'parts': [{'text': 'What is seven times six?'}]}]
            assert calls[0]['generationConfig']['thinkingConfig'] == {'thinkingLevel': 'MEDIUM'}
            assert calls[0]['generationConfig']['maxOutputTokens'] == 2048
            with pytest.raises(RuntimeError, match='request budget'):
                await worker.ask_async('This must not be sent.')
            assert len(calls) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize('correct_render', [False, True])
@pytest.mark.parametrize('redirect_mode', ['native', 'wrong_tool', 'answer'])
@pytest.mark.parametrize('final_names', [None, 'client_end', 'hold_limit'])
def test_completed_record_waits_for_revision_safe_foreground_readout(correct_render, redirect_mode, final_names):
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        started, retired = asyncio.Event(), asyncio.Event()
        redirect = 'Actually, check the inspection code for Birch Harbour instead.'
        if redirect_mode == 'native' and not correct_render and final_names is None:
            redirect = 'Actually check Birch Harbour'
        initial = 'Check the inspection code for Cedar Beacon.' if final_names else 'Check Cedar Beacon'
        prompts = iter([(initial, 'Check the inspection code for Cedar Be'),
                        (redirect, 'Actually, check the inspection code for Birch Har instead')])
        seen = []
        events = []
        spoken = []
        delivered = asyncio.Event()
        records = {'Cedar Beacon': {'inspection code': '2041'}, 'Birch Harbour': {'inspection code': '8672'}}
        voiced = struct.pack('<f', .1) * 1920

        class Listener:
            partial_endpoint = True

            async def recognize_with_partials(self, frames, note):
                text, incomplete = next(prompts)
                async for frame in frames:
                    if frame == voiced:
                        note(incomplete if final_names else text, 1280)
                return text

        class Foreground:
            async def foreground_turn_stream(self, text, **options):
                state = options['state']
                seen.append(state)
                if state == 'receipt':
                    receipt = json.loads(text)
                    if receipt['value'] == '2041':
                        started.set()
                        try:
                            await asyncio.Future()
                        finally:
                            retired.set()
                    else:
                        assert receipt == dict(task='inspection code of Birch Harbour', status='verified', value='8672')
                        reply = ('For Birch Harbour, the inspection code is 8672.' if correct_render else
                                 'The inspection code is 9999.')
                        yield dict(delta=dict(content=reply), finish_reason='stop')
                    return
                name = 'replace_lookup' if 'Birch' in text else 'lookup_record'
                if name == 'replace_lookup':
                    assert state == 'register_pending' and options['pending'] == 'inspection code of Cedar Beacon'
                    if redirect_mode == 'answer':
                        yield dict(delta=dict(content="I'll keep checking the first entry."), finish_reason='stop')
                        return
                project = ('Cedar Beacon' if name == 'lookup_record' or redirect_mode == 'wrong_tool' else 'Birch Harbour')
                arguments = json.dumps(dict(field='inspection code', project=project))
                yield dict(delta=dict(content='I’ll check.'), finish_reason=None)
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(name=name, arguments=arguments))]),
                           finish_reason='tool_calls')

        class Speaker:
            async def frames(self, text):
                spoken.append(text)
                if '8672' in text:
                    delivered.set()
                yield bytes(960)

        app = application({'local': MockBackend()}, 'local', speaker=Speaker(), listener=Listener(), foreground=Foreground(),
                          records=records, model_turns=True, audit=events.append)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def until(kind):
                    while True:
                        packet = await ws.receive(timeout=2)
                        if packet.type == WSMsgType.BINARY:
                            continue
                        value = packet.json()
                        if value['kind'] == kind:
                            return value
                        assert value['kind'] not in {'background_result', 'foreground_failed'}, value

                async def capture(epoch):
                    await ws.send_json(dict(kind='mic_start', capture_epoch=epoch))
                    await until('microphone_listening')
                    await ws.send_bytes(voiced)
                    for _ in range(3):
                        await ws.send_bytes(bytes(7680))
                    if final_names:
                        async with asyncio.timeout(2):
                            while not any(row['kind'] == 'register_name_waits_for_final' and
                                          row['server_epoch'] == epoch for row in events):
                                await asyncio.sleep(.001)
                        assert len(seen) == (0 if epoch == 1 else 2)
                        if final_names == 'client_end':
                            await ws.send_json(dict(kind='mic_end', capture_epoch=epoch))
                        else:
                            for _ in range(31):
                                await ws.send_bytes(bytes(7680))
                            await until('microphone_endpoint')
                    else:
                        await until('microphone_endpoint')
                    await until('background_started')

                await until('ready')
                await ws.send_json(dict(kind='enable_readout'))
                await until('readout_enabled')
                await capture(1)
                await asyncio.wait_for(started.wait(), 1)
                await capture(2)
                await asyncio.wait_for(retired.wait(), 1)
                result = await until('background_result')
                await asyncio.wait_for(delivered.wait(), 2)
                assert '8672' in result['text'] and '9999' not in result['text'] and '2041' not in result['text']
                assert result['text'] in spoken
                assert all(code not in ' '.join(spoken) for code in ('2041', '9999'))
                event_name = 'foreground_receipt_readout' if correct_render else 'foreground_receipt_fallback'
                assert any(event['kind'] == event_name for event in events)
                assert result['receipt']['project'] == 'Birch Harbour'
                assert result['capture_epoch'] == 2
                starts = [event for event in events if event['kind'] == 'background_started']
                assert starts[-1]['source'] == ('foreground_model' if redirect_mode == 'native' else 'runtime_spoken_redirect')
                assert len(starts) == 2
                assert not any('keep checking the first entry' in reply for reply in spoken)
                assert seen == ['idle', 'receipt', 'register_pending', 'receipt']
                assert [item['revision'] for item in events if item['kind'] == 'background_result'] == [result['revision']]

    asyncio.run(exercise())


def test_model_register_uses_scoped_calls_and_only_the_verified_readout():
    import pytest
    pytest.importorskip('aiohttp')
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    def call(name, project):
        return dict(finish_reason='tool_calls', message=dict(content='Unverified value sixty-six.',
                    tool_calls=[dict(type='function', function=dict(name=name, arguments=json.dumps(
                        dict(project=project, field='inspection code'))))]))

    scripted = iter([
        ('Could you pull the Cedar Beacon code from our records?', call('lookup_record', 'Cedar Beacon')),
        ('How many is seven times six?', call('replace_lookup', 'Cedar Beacon')),
        ('How many is seven times six?', dict(finish_reason='stop', message={'content': 'Forty-two.'})),
        ('Leave the lookup alone.', call('cancel_lookup', 'Cedar Beacon')),
        ('Leave the lookup alone.', dict(finish_reason='stop', message={'content': 'cancel if needed'})),
        ('She said “I can stop”. Who has the key?', call('cancel_lookup', 'Cedar Beacon')),
        ('She said “I can stop”. Who has the key?', dict(finish_reason='stop', message={'content': 'continue'})),
        ('She said “I can stop”. Who has the key?', dict(finish_reason='stop', message={'content': 'Maria.'})),
        ('Make the search about the other site, Birch Harbour.', call('replace_lookup', 'Birch Harbour')),
        ("I've got the result elsewhere, thanks.", call('cancel_lookup', 'Cedar Beacon')),
        ("I've got the result elsewhere, thanks.", dict(finish_reason='stop', message={'content': 'cancel'})),
        ('Yes, please.', None),
        ("I think I've found it.", call('cancel_lookup', 'Cedar Beacon')),
        ("I think I've found it.", dict(finish_reason='stop', message={'content': 'unclear'})),
        ('No, thanks.', None),
    ])
    evidence, payloads = [], []
    heard = asyncio.Queue()
    ready_revisions = asyncio.Queue()

    def observe(event):
        evidence.append(event)
        if event['kind'] == 'background_ready' and event['verified_record']:
            ready_revisions.put_nowait(event['revision'])

    async def decision(request):
        payload = await request.json()
        payloads.append(payload)
        _, response = current
        if not payload.get('tools'):
            _, response = next(scripted)
        return web.json_response({'choices': [response]})

    class Listener:
        async def recognize(self, _data):
            return await heard.get()

    async def exercise():
        nonlocal current
        fake = web.Application()
        fake.router.add_post('/completions', decision)
        async with TestServer(fake, host='127.0.0.1') as endpoint:
            foreground = LocalVLLM('foreground', str(endpoint.make_url('/completions')))
            app = application({'worker': MockBackend(0, 0, 1)}, 'worker', listener=Listener(),
                              foreground=foreground, model_register=True, lookup_delay=.5, audit=observe,
                              records={'Cedar Beacon': {'inspection code': 'blue two'},
                                       'Birch Harbour': {'inspection code': 'amber nine'}})
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                origin = str(client.make_url('/')).rstrip('/')
                async with client.ws_connect('/ws', origin=origin) as ws:
                    async def event(kind):
                        response = await ws.receive_json(timeout=2)
                        assert response['kind'] == kind, response
                        return response

                    async def speak():
                        nonlocal current
                        current = next(scripted)
                        heard.put_nowait(current[0])
                        await ws.send_json({'kind': 'mic_start'})
                        await event('speech_retired')
                        await event('microphone_listening')
                        await ws.send_bytes(bytes(7680))
                        await ws.send_json({'kind': 'mic_end'})
                        await event('microphone_recognizing')
                        assert (await event('heard'))['text'] == current[0]

                    assert (await event('ready'))['model_register']
                    await speak()
                    original = await event('background_started')
                    await speak()
                    assert (await event('foreground_result'))['text'] == 'Forty-two.'
                    await speak()
                    assert (await event('foreground_result'))['text'] == 'Should I cancel the lookup?'
                    await speak()
                    assert (await event('foreground_result'))['text'] == 'Maria.'
                    await speak()
                    replacement = await event('background_started')
                    result = await event('background_result')
                    assert result['revision'] == replacement['revision'] > original['revision']
                    assert result['text'] == 'The inspection code for Birch Harbour is amber nine.'
                    await ws.send_json(dict(kind='delegate', question='Check the inspection code for Cedar Beacon.'))
                    pending = await event('background_started')
                    await speak()
                    assert (await event('foreground_result'))['text'] == 'Should I cancel the lookup?'
                    while await asyncio.wait_for(ready_revisions.get(), 2) != pending['revision']:
                        pass
                    await speak()
                    assert (await event('background_task_retired'))['revision'] > pending['revision']
                    assert (await event('foreground_result'))['text'] == 'I stopped that lookup.'
                    await ws.send_json(dict(kind='delegate', question='Check the inspection code for Cedar Beacon.'))
                    kept = await event('background_started')
                    await speak()
                    assert (await event('foreground_result'))['text'] == 'Should I cancel the lookup?'
                    await speak()
                    assert (await event('foreground_result'))['text'] == "I'll keep checking."
                    assert (await event('background_result'))['revision'] == kept['revision']
        assert [row['revision'] for row in evidence if row['kind'] == 'background_result'] == [
            replacement['revision'], kept['revision'],
        ]
        assert {tool['function']['name'] for tool in payloads[0]['tools']} == {'lookup_record'}
        assert {tool['function']['name'] for tool in payloads[1]['tools']} == {'replace_lookup', 'cancel_lookup'}
        assert not payloads[2].get('tools') and payloads[2]['tool_choice'] == 'none'
        assert [(row['reason'], row['retired_revision']) for row in evidence
                if row['kind'] == 'background_retired'] == [('replaced', original['revision']),
                                                           ('cancel', pending['revision'])]
        classifier_requests = [payload for payload in payloads if payload.get('max_tokens') == 8]
        assert [json.loads(payload['messages'][-1]['content']) for payload in classifier_requests] == [
            'Leave the lookup alone.', 'She said “I can stop”. Who has the key?',
            "I've got the result elsewhere, thanks.", "I think I've found it.",
        ]
        assert all(len(payload['messages']) == 2 and not payload.get('tools') for payload in classifier_requests)
        assert [row['revision'] for row in evidence if row['kind'] == 'register_cancel_confirmation_superseded'] == [
            original['revision'],
        ]
        assert all('sixty-six' not in json.dumps(payload) and 'blue two' not in json.dumps(payload)
                   for payload in payloads)

    current = None
    asyncio.run(exercise())


def test_ready_lookup_waits_for_a_cancel_confirmation_started_before_expiry(monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2 import live
    from evals.recovery_worker import RecordWorld

    class Listener:
        async def recognize(self, _frames):
            return await transcripts.get()

    class Endpoint:
        identity = 'fixture'

        def capture(self):
            return lambda frame: {'release': bool(frame[0])}

    class Foreground(MockBackend):
        async def foreground_register(self, text, *, history, pending):
            if text == "I've found it elsewhere." and pending:
                return 'cancel_lookup', pending
            return 'answer', 'An ordinary answer.'

        async def register_cancel_intent(self, _text):
            return 'cancel'

    send_json = web.WebSocketResponse.send_json
    read_record = RecordWorld.read

    def delayed_read(world, *args, **kwargs):
        if not read_allowed.wait(2):
            raise TimeoutError('The test did not release the pending lookup')
        return read_record(world, *args, **kwargs)

    async def delayed_endpoint(socket, message, *args, **kwargs):
        if message['kind'] == 'microphone_endpoint':
            endpoint_waiting.set()
            await send_endpoint.wait()
        return await send_json(socket, message, *args, **kwargs)

    async def exercise():
        def observe(row):
            events.append(row)
            if row['kind'] == 'background_ready' and row['verified_record']:
                lookup_ready.set()

        monkeypatch.setattr(live, '_CANCEL_CONFIRM_SECONDS', .35)
        monkeypatch.setattr(web.WebSocketResponse, 'send_json', delayed_endpoint)
        monkeypatch.setattr(RecordWorld, 'read', delayed_read)
        app = live.application({'local': MockBackend(0, 0, 1)}, 'local', listener=Listener(), acoustic_endpoint=Endpoint(),
                               foreground=Foreground(0, 0, 1),
                               records={'Cedar Beacon': {'inspection code': 'blue two'}},
                               model_register=True, audit=observe)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    response = await ws.receive_json(timeout=2)
                    assert response['kind'] == kind, response
                    return response

                async def begin():
                    await ws.send_json({'kind': 'mic_start'})
                    await event('speech_retired')
                    await event('microphone_listening')

                await event('ready')
                await ws.send_json({'kind': 'delegate', 'question': 'Check the inspection code for Cedar Beacon.'})
                started = await event('background_started')
                await begin()
                await ws.send_bytes(bytes(7680))
                await ws.send_json({'kind': 'mic_end'})
                await event('microphone_recognizing')
                transcripts.put_nowait("I've found it elsewhere.")
                await event('heard')
                assert (await event('foreground_result'))['text'] == 'Should I cancel the lookup?'
                await begin()
                await ws.send_bytes(b'\x01' + bytes(7679))
                await asyncio.wait_for(endpoint_waiting.wait(), 1)
                try:
                    read_allowed.set()
                    await asyncio.wait_for(lookup_ready.wait(), 1)
                    await asyncio.sleep(.41)
                    assert not any(row['kind'] == 'background_result' for row in events)
                finally:
                    send_endpoint.set()
                await event('microphone_endpoint')
                transcripts.put_nowait('Yes, please.')
                await event('heard')
                assert (await event('background_task_retired'))['revision'] > started['revision']
                assert (await event('foreground_result'))['text'] == 'I stopped that lookup.'

    events = []
    transcripts = asyncio.Queue()
    read_allowed = threading.Event()
    endpoint_waiting, send_endpoint, lookup_ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
    asyncio.run(exercise())
    assert not any(row['kind'] == 'background_result' for row in events)


def test_websocket_switch_and_cancel_preserve_task_revision():
    import pytest
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    release = threading.Event()

    class Pending(MockBackend):
        def ask_stream(self, question):
            release.wait(1)
            yield "old"

    async def exercise():
        services = {"local": Pending(), "remote": MockBackend(0, 0, 1)}
        server = TestServer(application(services, "local"), host="127.0.0.1")
        async with TestClient(server) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                assert (await ws.receive_json())["selected"] == "local"
                await ws.send_json({"kind": "delegate", "question": "obsolete question"})
                first = await ws.receive_json()
                await ws.send_json({"kind": "select_background_model", "provider": "remote"})
                assert (await ws.receive_json())["provider"] == "remote"
                await ws.send_json({"kind": "cancel_background_task"})
                cancellation = await ws.receive_json()
                await ws.send_json({"kind": "delegate", "question": "current question"})
                second = await ws.receive_json()
                release.set()
                result = await ws.receive_json(timeout=1)
                assert first["revision"] < cancellation["revision"] < second["revision"]
                assert result["revision"] == second["revision"]
                assert result["provider"] == "remote"
                assert "current question" in result["text"]

    try:
        asyncio.run(exercise())
    finally:
        release.set()


def test_record_clarification_resolves_the_next_turn_and_retires_on_cancel_or_topic_change():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    class Listener:
        text = ''

        async def recognize(self, pcm):
            return self.text

    class Foreground:
        def ask_stream(self, question):
            if question.startswith('What is seven times six?'):
                yield '42'
            else:
                assert question.startswith('I meant the Lattice Observatory session.')
                yield 'Foreground without a pending record question.'

        async def foreground_register(self, question, *, history, pending):
            return 'answer', ''.join(self.ask_stream(question))

    class Worker(MockBackend):
        def ask_stream(self, question):
            raise AssertionError('A register clarification must use the verified record service')

    async def exercise(model_register):
        listener = Listener()
        project = 'the Lattice Observatory session'
        field = 'visitor telescope number'
        app = application({'worker': Worker(0, 0, 1)}, 'worker', foreground=Foreground(), listener=listener,
                          records={project: {field: 'telescope seven'}}, model_register=model_register)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def event(kind):
                    result = await ws.receive_json(timeout=2)
                    assert result['kind'] == kind, result
                    return result

                async def speak(text):
                    listener.text = text
                    await ws.send_json(dict(kind='mic_start'))
                    await event('speech_retired')
                    await event('microphone_listening')
                    await ws.send_bytes(bytes(7680))
                    await ws.send_json(dict(kind='mic_end'))
                    await event('microphone_recognizing')
                    assert (await event('heard'))['text'] == text

                async def verify_read():
                    start = await event('background_started')
                    result = await event('background_result')
                    assert start['provider'] == 'Record lookup' and start['revision'] == result['revision']
                    receipt = result['receipt']
                    assert receipt['executed'] and (receipt['project'], receipt['field'], receipt['value']) == (
                        project, field, 'telescope seven')

                await event('ready')
                entry = 'Please check the shared register entry for the Lattice Observatory session.'
                request = 'What is the visitor telescope number?'
                await speak(entry)
                assert (await event('foreground_result'))['text'] == 'Which field in the register should I check?'
                await speak(request)
                await verify_read()
                await speak(request)
                await event('background_task_retired')
                assert (await event('foreground_result'))['text'] == 'Which project should I check?'
                await speak('I meant the Lattice Observatory session.')
                await verify_read()

                await speak(entry)
                await event('background_task_retired')
                await event('foreground_result')
                await speak('What is seven times six?')
                assert (await event('foreground_result'))['text'] == '42'
                await speak(request)
                assert (await event('foreground_result'))['text'] == 'Which project should I check?'
                await speak('Never mind, cancel that.')
                await event('background_task_retired')
                await speak('I meant the Lattice Observatory session.')
                assert (await event('foreground_result'))['text'] == 'Foreground without a pending record question.'
                await speak(entry)
                assert (await event('foreground_result'))['text'] == 'Which field in the register should I check?'
                await speak('Visitor telescope number.')
                await verify_read()
                await speak('Check the visitor telescope number for Latis Observatory.')
                await event('background_task_retired')
                assert (await event('foreground_result'))['text'] == 'Which project should I check?'
                await speak('I meant Latis Observatory.')
                assert (await event('foreground_result'))['text'] == 'Which project should I check?'
                await speak('I meant the Lattice Observatory session.')
                await verify_read()

    for model_register in (False, True):
        asyncio.run(exercise(model_register))


def test_record_lookup_reads_only_from_the_executed_receipt():
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        from aiohttp import WSMsgType

        class Provider(MockBackend):
            def ask_stream(self, question):
                raise AssertionError('A synthetic fixture lookup uses the record tool')

        spoken = []

        class Speaker:
            async def frames(self, text):
                spoken.append(text)
                yield bytes(480 * 4)
                yield bytes(1507 * 4)

        app = application({'local': Provider()}, 'local', speaker=Speaker(), records={
            'Cedar Beacon': {'inspection code': 'cobalt seven'},
            'Birch Harbour': {'inspection code': 'amber nine'},
            'the Lattice Observatory session': {'visitor telescope number': 'telescope seven',
                                                'cost of entry': 'five pounds'},
        })
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                await ws.receive_json()
                await ws.send_json(dict(kind='delegate', question='Check the inspection code.'))
                reply = await ws.receive_json(timeout=1)
                assert reply['text'] == 'Which project should I check?'
                await ws.send_json(dict(kind='delegate', question='Check the inspection code for Remote Project.'))
                reply = await ws.receive_json(timeout=1)
                assert reply['text'] == 'Which project should I check?'
                for question, clarification in [
                    ('Check the shared register entry for the Lattice Observatory session. What is the address?',
                     'Which field in the register should I check?'),
                    ('Check the shared register entry for Cedar Beacon. What is the visitor telescope number '
                     'for the Lattice Observatory session?', 'Which field in the register should I check?'),
                    ('What is the visitor telescope number for the Lattice Observatory?',
                     'Which project should I check?'),
                    ('What is the visitor telescope number for Cedar Beacon?',
                     "I couldn't verify that register field for the named project."),
                ]:
                    await ws.send_json(dict(kind='delegate', question=question))
                    reply = await ws.receive_json(timeout=1)
                    assert reply == dict(kind='foreground_result', text=clarification)
                for question, field, value in [
                    ('Please check the shared register entry for the Lattice Observatory session. '
                     'What is the visitor telescope number?', 'visitor telescope number', 'telescope seven'),
                    ('What is the cost of entry for the Lattice Observatory session?', 'cost of entry', 'five pounds'),
                ]:
                    await ws.send_json(dict(kind='delegate', question=question))
                    start = await ws.receive_json(timeout=1)
                    result = await ws.receive_json(timeout=1)
                    assert start['kind'] == 'background_started' and start['provider'] == 'Record lookup'
                    receipt = result['receipt']
                    assert receipt['project'] == 'the Lattice Observatory session'
                    assert receipt['field'] == field and receipt['value'] == value and receipt['executed']
                for name, value in [('Cedar Beacon', 'cobalt seven'), ('Birch Harbour', 'amber nine')]:
                    if name == 'Birch Harbour':
                        await ws.send_json(dict(kind='enable_readout'))
                        assert (await ws.receive_json(timeout=1))['kind'] == 'readout_enabled'
                    request_name = name.replace('Harbour', 'Harbor')
                    await ws.send_json(dict(kind='delegate', question=f'Check the inspection code for {request_name}, please.'))
                    start = await ws.receive_json(timeout=1)
                    assert start['kind'] == 'background_started' and start['provider'] == 'Record lookup'
                    result = await ws.receive_json(timeout=1)
                    assert result['text'] == f'The inspection code for {name} is {value}.'
                    receipt = result['receipt']
                    assert receipt['executed'] and receipt['read_only'] and receipt['value'] == value
                    assert receipt['task_id'] and result['revision'] == start['revision']
                playback = await ws.receive_json(timeout=1)
                assert playback['kind'] == 'speech_started' and playback['revision'] == result['revision']
                for samples in (480, 1507):
                    packet = await ws.receive(timeout=1)
                    assert packet.type == WSMsgType.BINARY and len(packet.data) == 8 + samples * 4
                assert spoken == [result['text']]
                mark = await ws.receive_json(timeout=1)
                assert mark == dict(kind='speech_alignment', id=playback['id'], sample=1987,
                                    offset=len(result['text']))

    asyncio.run(exercise())


def test_microphone_barge_retires_speech_and_keeps_model_selection_available():
    import struct
    import pytest
    pytest.importorskip("aiohttp")
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    class Listener:
        async def recognize(self, pcm):
            assert len(pcm) == 7680
            return "What is a funnel used for?"

    class Speaker:
        async def frames(self, text):
            yield bytes(7680)
            await asyncio.Event().wait()

    async def exercise():
        providers = {"qwen": MockBackend(0, 0, 1), "astra": MockBackend(0, 0, 1)}
        audit = []
        app = application(providers, "qwen", speaker=Speaker(), listener=Listener(), audit=audit.append)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                assert (await ws.receive_json())["microphone"]
                await ws.send_json({"kind": "enable_readout"})
                assert (await ws.receive_json())["kind"] == "readout_enabled"
                await ws.send_json({"kind": "mic_start", "capture_epoch": 1, "worklet_sample": 480, "browser_ms": 20.0})
                assert (await ws.receive_json())["kind"] == "speech_retired"
                assert (await ws.receive_json())["kind"] == "microphone_listening"
                await ws.send_bytes(bytes(7680))
                await ws.send_json({"kind": "mic_end", "capture_epoch": 0})
                assert (await ws.receive_json())["kind"] == "invalid_control"
                await ws.send_json({"kind": "mic_end", "capture_epoch": 1, "voiced_ms": 20,
                                    "peak_rms_milli": 30, "gain_control": True})
                assert (await ws.receive_json())["kind"] == "microphone_recognizing"
                assert (await ws.receive_json())["kind"] == "heard"
                assert (await ws.receive_json())["kind"] == "foreground_result"
                start = await ws.receive_json()
                assert start["kind"] == "speech_started" and start["revision"] is None
                assert start["capture_epoch"] == 1
                audio = await ws.receive(timeout=1)
                assert audio.type == WSMsgType.BINARY
                assert struct.unpack_from("<II", audio.data) == (start["id"], 0)
                await ws.send_json({'kind': 'playback_underrun', 'speech_id': start['id'],
                                    'sequence': 0, 'browser_ms': 89.0})
                await ws.send_json({'kind': 'playback_cutoff', 'speech_id': start['id'], 'played_ms': 32.5,
                                    'played_text_offset': None, 'browser_ms': 91.0, 'browser_epoch': 2})
                await ws.send_json({"kind": "mic_start", "capture_epoch": 2})
                assert await ws.receive_json() == {"kind": "speech_retired", "id": start["id"]}
                assert (await ws.receive_json())["kind"] == "microphone_listening"
                await ws.send_json({"kind": "select_background_model", "provider": "astra"})
                assert (await ws.receive_json())["provider"] == "astra"
                trace = [event for event in audit if event['kind'] != 'session_opened']
                assert [event['kind'] for event in trace] == [
                    'mic_start', 'mic_end', 'recognition_ready', 'foreground_requested',
                    'foreground_text_ready', 'speech_started', 'first_pcm_sent',
                    'playback_underrun', 'playback_cutoff', 'mic_start', 'speech_retired',
                    'background_model_selected',
                ]
                assert trace[7]['sequence'] == 0 and trace[7]['browser_ms'] == 89.0
                assert trace[0]['worklet_sample'] == 480 and trace[0]['browser_ms'] == 20.0
                cutoff = next(event for event in trace if event['kind'] == 'playback_cutoff')
                assert trace[1]['frames'] == 1 and cutoff['played_ms'] == 32.5
                assert trace[1]['voiced_ms'] == 20 and trace[1]['peak_rms_milli'] == 30
                assert trace[1]['gain_control'] is True
                assert cutoff['server_epoch'] == 1 and cutoff['browser_epoch'] == 2
                assert all('text' not in event and 'audio' not in event for event in trace)

    asyncio.run(exercise())


def test_follow_up_gets_only_the_acknowledged_spoken_prefix():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    first, unheard = 'I chose the letter alpha.', 'The colour is ruby.'
    user_turns = ('Give me a letter and a colour.', 'Which letter did you say?')

    class Listener:
        async def recognize(self, pcm):
            return user_turns[pcm[0]]

    class Speaker:
        async def frames(self, text):
            yield bytes(480 * 4)

    class Foreground(LocalVLLM):
        async def foreground_stream(self, prompt, *, history=()):
            requests.append(self._payload(prompt, history))
            yield f'{first} {unheard}' if prompt.startswith(user_turns[0]) else 'The letter was A.'

    requests = []

    async def exercise():
        provider = Foreground('test', 'http://127.0.0.1:18131/v1/chat/completions')
        app = application({'test': provider}, 'test', speaker=Speaker(), listener=Listener())
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def wait(kind):
                    while True:
                        message = await ws.receive(timeout=1)
                        if message.type == WSMsgType.TEXT and message.json()['kind'] == kind:
                            return message.json()

                async def say(epoch):
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                    await ws.send_bytes(bytes([epoch - 1]) * 7680)
                    await ws.send_json({'kind': 'mic_end', 'capture_epoch': epoch})

                await wait('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await wait('readout_enabled')
                await say(1)
                played = await wait('speech_alignment')
                queued = await wait('speech_alignment')
                assert played['offset'] == len(first) and queued['offset'] > played['offset']
                cutoff = dict(kind='playback_cutoff', speech_id=played['id'], played_ms=20,
                              played_text_offset=played['offset'], browser_ms=60, browser_epoch=2)
                await ws.send_json(cutoff)
                await ws.send_json({**cutoff, 'played_ms': 40, 'played_text_offset': queued['offset']})
                await say(2)
                assert (await wait('foreground_result'))['text'] == 'The letter was A.'
        assert requests[1]['messages'][1:-1] == [
            {'role': 'user', 'content': user_turns[0]},
            {'role': 'assistant', 'content': first},
        ]

    asyncio.run(exercise())


def test_worker_ready_has_its_own_clock_during_foreground_playout():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        release_worker = asyncio.Event()
        release_voice = asyncio.Event()
        ready_logged = asyncio.Event()
        audit = []

        def observe(event):
            audit.append(event)
            if event['kind'] == 'background_ready':
                ready_logged.set()

        class Background:
            async def ask_async(self, question):
                await release_worker.wait()
                return 'Worked answer.'

        class Listener:
            async def recognize(self, pcm):
                return 'An ordinary follow-up?'

        class Speaker:
            async def frames(self, text):
                yield bytes(7680)
                await release_voice.wait()

        app = application({'foreground': MockBackend(0, 0, 1), 'external': Background()}, 'foreground',
                          speaker=Speaker(), listener=Listener(), audit=observe)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                await ws.receive_json(timeout=1)
                await ws.send_json({'kind': 'enable_readout'})
                assert (await ws.receive_json(timeout=1))['kind'] == 'readout_enabled'
                await ws.send_json({'kind': 'select_background_model', 'provider': 'external'})
                assert (await ws.receive_json(timeout=1))['provider'] == 'external'
                await ws.send_json({'kind': 'delegate', 'question': 'Do the background work.'})
                dispatch = await ws.receive_json(timeout=1)
                assert dispatch['kind'] == 'background_started'
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                for kind in ('speech_retired', 'microphone_listening'):
                    assert (await ws.receive_json(timeout=1))['kind'] == kind
                await ws.send_bytes(bytes(7680))
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                for kind in ('microphone_recognizing', 'heard', 'foreground_result', 'speech_started'):
                    assert (await ws.receive_json(timeout=1))['kind'] == kind
                assert (await ws.receive(timeout=1)).type == WSMsgType.BINARY
                assert not ready_logged.is_set()
                release_worker.set()
                await asyncio.wait_for(ready_logged.wait(), 1)
                assert not any(event['kind'] == 'background_result' for event in audit)
                release_voice.set()
                assert (await ws.receive_json(timeout=1))['kind'] == 'speech_alignment'
                assert (await ws.receive_json(timeout=1))['kind'] == 'background_result'
                timing = {event['kind']: event for event in audit if event['kind'] != 'first_pcm_sent'}
                selected, started, ready, delivered = (timing[name] for name in (
                    'background_model_selected', 'background_started', 'background_ready', 'background_result'))
                pcm = next(event for event in audit if event['kind'] == 'first_pcm_sent' and event['revision'] is None)
                observed = [selected, started, pcm, ready, delivered]
                assert [audit.index(event) for event in observed] == sorted(audit.index(event) for event in observed)
                assert [event['server_ms'] for event in observed] == sorted(event['server_ms'] for event in observed)
                assert started['revision'] == ready['revision'] == delivered['revision'] == dispatch['revision']
                assert ready['provider'] == 'external' and not ready['failed'] and not ready['verified_record']
                assert len({event['session'] for event in audit}) == 1
                assert all('text' not in event and 'audio' not in event for event in audit)

    asyncio.run(exercise())


def test_foreground_speaks_before_end_of_stream_and_barge_closes_it():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        closed = asyncio.Event()
        allowed_to_finish = asyncio.Event()

        class Foreground(MockBackend):
            async def foreground_stream(self, prompt, *, history=()):
                try:
                    yield "First check Dr. Shaw's note."
                    yield " Then"
                    await allowed_to_finish.wait()
                    yield " log the result."
                finally:
                    closed.set()

        class Listener:
            async def recognize(self, pcm):
                return "What next?"

        class Speaker:
            async def frames(self, text):
                assert text == "First check Dr. Shaw's note."
                yield bytes(7680)

        trace = []
        app = application({"local": Foreground()}, "local", Speaker(), Listener(), audit=trace.append)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            origin = str(client.make_url("/")).rstrip("/")
            async with client.ws_connect("/ws", origin=origin) as ws:
                async def event(kind):
                    message = await ws.receive_json(timeout=1)
                    assert message["kind"] == kind
                    return message

                await event("ready")
                await ws.send_json({"kind": "enable_readout"})
                await event("readout_enabled")
                await ws.send_json({"kind": "mic_start"})
                await event("speech_retired")
                await event("microphone_listening")
                await ws.send_bytes(bytes(7680))
                await ws.send_json({"kind": "mic_end"})
                await event("microphone_recognizing")
                await event("heard")
                started = await event("speech_started")
                # The generator is still waiting for the rest of the response.
                assert (await ws.receive(timeout=1)).type == WSMsgType.BINARY
                alignment = await event("speech_alignment")
                assert alignment["id"] == started["id"] and alignment["offset"] == len("First check Dr. Shaw's note.")
                assert not closed.is_set()
                assert [row['kind'] for row in trace if row['kind'] in
                        {'foreground_requested', 'first_foreground_delta', 'speech_started', 'first_pcm_sent',
                         'foreground_text_ready'}] == [
                             'foreground_requested', 'first_foreground_delta', 'speech_started', 'first_pcm_sent',
                         ]
                await ws.send_json({"kind": "mic_start"})
                assert (await event("speech_retired"))["id"] == started["id"]
                await event("microphone_listening")
                await asyncio.wait_for(closed.wait(), 1)

    asyncio.run(exercise())


def test_sentence_boundaries_keep_partial_quotes_and_decimal_points():
    from duplex_v2.speech import split_complete_sentences

    assert split_complete_sentences('Dr. A. Shaw said “use 3.14.” Then pause.') == (
        ['Dr. A. Shaw said “use 3.14.”'], ' Then pause.')
    assert split_complete_sentences("A partial answer.") == ([], "A partial answer.")
    assert split_complete_sentences('Dr.', stream=True) == ([], 'Dr.')
    assert split_complete_sentences('Use 3.', stream=True) == ([], 'Use 3.')
    assert split_complete_sentences('Use 3.14.', stream=True) == ([], 'Use 3.14.')
    assert split_complete_sentences('Dr. Shaw said “use 3.14.”', stream=True) == (
        ['Dr. Shaw said “use 3.14.”'], '')
    text = 'If you have already put the kettle on, wait for it to boil; then pour.'
    assert split_complete_sentences(text, stream=True, first_clause=True) == (
        ['If you have already put the kettle on,', 'wait for it to boil; then pour.'], '')
    assert split_complete_sentences('If ready, go!', stream=True, first_clause=True) == (['If ready, go!'], '')


def test_relay_shares_one_process_across_parallel_and_sequential_connections():
    import sys
    from duplex_v2.transport import REMOTE, open_relay

    async def exercise():
        async def echo(reader, writer):
            try:
                while line := await reader.readline():
                    writer.write(line.upper())
                    await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(echo, "127.0.0.1", 0)
        upstream_port = server.sockets[0].getsockname()[1]
        source = REMOTE.replace("ports = {18126, 18127, 18128, 18131}", f"ports = {{{upstream_port}}}")
        async with server, await open_relay([sys.executable, "-u", "-c", source, str(upstream_port)]) as relay:
            port = relay.sockets[0].getsockname()[1]
            pid = relay.process.pid

            async def exchange(data):
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    writer.write(data + b"\n")
                    await writer.drain()
                    assert await asyncio.wait_for(reader.readline(), 2) == data.upper() + b"\n"
                finally:
                    writer.close()
                    await writer.wait_closed()

            await asyncio.gather(exchange(b"one"), exchange(b"two"))
            await exchange(b"three")
            assert relay.process.pid == pid
            assert relay.process.returncode is None

    asyncio.run(exercise())


def test_context_holdout_scores_content_separately_from_exact_format(tmp_path):
    import pytest
    from duplex_v2.competence_grade import context_holdout_review
    from duplex_v2.providers import LocalVLLM, foreground_prompt

    case = dict(id='route-01', family='route', first='Which route?', followup='Take the other route.',
                answer='AB', corrected='CD', changed=True)
    roster = tmp_path / 'cases.jsonl'
    roster.write_text(json.dumps(case) + '\n')
    settings = dict(cases_sha256=sha256(roster.read_bytes()).hexdigest(), dialogues=1, label_proof_sha256='pinned')
    root = tmp_path / 'comparison'
    root.mkdir()
    models = {'dense': ('dense', 'pin-a'), 'sparse': ('sparse', 'pin-b')}
    provider = LocalVLLM('duplex-v2-foreground', 'http://127.0.0.1')

    def request_digest(prompt, history):
        payload = dict(provider._payload(foreground_prompt(prompt), history=history), temperature=0)
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    arms = {}
    for arm, model in models.items():
        folder = root / arm
        folder.mkdir()
        first = 'AB' if arm == 'dense' else 'Take AB.'
        row = dict(id=case['id'], actual_first_reply_supplied=True, first_exact_label=arm == 'dense',
                   followup_exact_label=False, first=dict(text=first, request_sha256=request_digest(case['first'], ())),
                   followup=dict(text='Take CD.', request_sha256=request_digest(
                       case['followup'], (('user', case['first']), ('assistant', first)))))
        capture = folder / 'turns.jsonl'
        capture.write_text(json.dumps(row) + '\n')
        arms[arm] = dict(model=model, turns_sha256=sha256(capture.read_bytes()).hexdigest())
    (root / 'summary.json').write_text(json.dumps(dict(
        cases_sha256=settings['cases_sha256'], independent_label_proof_sha256='pinned',
        hardware_audio=False, tool_calls_enabled=False, arms=arms)))
    deck = tmp_path / 'deck.jsonl'
    context_holdout_review(root, roster, deck, settings, models)
    items = [json.loads(line) for line in deck.read_bytes().splitlines()]
    assert len(items) == 3 and all('arm' not in item for item in items)
    marks = tmp_path / 'marks.jsonl'
    header = dict(blind_deck_sha256=sha256(deck.read_bytes()).hexdigest(), reviewer='fixture')
    votes = [dict(id=item['id'], grade='pass') for item in items]
    score = tmp_path / 'score.json'
    marks.write_text('\n'.join(map(json.dumps, [header, *votes[:-1]])))
    with pytest.raises(ValueError, match='grade every'):
        context_holdout_review(root, roster, score, settings, models, marks)
    marks.write_text('\n'.join(map(json.dumps, [header, *votes])))
    context_holdout_review(root, roster, score, settings, models, marks)
    outcome = json.loads(score.read_text())['scores']
    assert outcome['dense']['route']['both_correct'] == outcome['sparse']['route']['both_correct'] == 1
    assert outcome['dense']['route']['initial_exact_format'] == 1
    assert outcome['sparse']['route']['initial_exact_format'] == 0


def test_context_holdout_pairs_trained_capture_with_pinned_sparse_baseline(tmp_path, monkeypatch):
    from io import BytesIO
    import urllib.request

    import pytest
    from duplex_v2.competence_grade import capture_context_holdout, context_holdout_review

    row = dict(id='case', family='route', first='First?', followup='Second?', answer='AB', corrected='CD', changed=True)
    roster = tmp_path / 'cases.jsonl'
    roster.write_text(json.dumps(row) + '\n')
    settings = dict(cases_sha256=sha256(roster.read_bytes()).hexdigest(), dialogues=1, label_proof_sha256='proof')
    models = {'C-s1': ('sparse', 'pin'), 'C-s1-dense': ('dense', 'pin')}
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    endpoint = 'http://127.0.0.1/v1/chat/completions'
    requests = []
    replies = iter(('AB', 'CD', 'AB', 'CD', 'XY', 'CD'))

    def fake_stream(request, timeout):
        requests.append(json.loads(request.data))
        event = {'choices': [{'delta': {'content': next(replies)}}]}
        return BytesIO(b'data: ' + json.dumps(event).encode() + b'\n\ndata: [DONE]\n')

    monkeypatch.setattr(urllib.request, 'urlopen', fake_stream)
    arms = {}
    for arm, model in models.items():
        folder = baseline / arm
        folder.mkdir()
        capture_context_holdout([row], folder, settings, model, {}, endpoint, 'fixture')
        arms[arm] = json.loads((folder / 'summary.json').read_bytes())
    summary = baseline / 'summary.json'
    summary.write_text(json.dumps(dict(cases_sha256=settings['cases_sha256'], independent_label_proof_sha256='proof',
                                      arms=arms, hardware_audio=False, tool_calls_enabled=False)))
    settings['baseline_sha256'] = sha256(summary.read_bytes()).hexdigest()
    export = tmp_path / 'export'
    export.mkdir()
    export_receipt = export / 'export-receipt.json'
    export_receipt.write_text(json.dumps(dict(schema='duplex-v2-foreground-export-v1',
                                             identity={'model': models['C-s1']}, completed_updates=2)))
    identity = dict(foreground_export_sha256=sha256(export_receipt.read_bytes()).hexdigest(), foreground_update=2)
    capture = tmp_path / 'capture'
    capture.mkdir()
    capture_context_holdout([row], capture, settings, models['C-s1'], identity, endpoint, 'fixture')
    assert requests[-1]['messages'][-2] == {'role': 'assistant', 'content': 'XY'}
    assert requests[-1]['temperature'] == 0 and 'tools' not in requests[-1]
    deck = tmp_path / 'deck.jsonl'
    context_holdout_review(baseline, roster, deck, settings, models, candidate=capture, export=export)
    rows = [json.loads(line) for line in deck.read_bytes().splitlines()]
    header = dict(blind_deck_sha256=sha256(deck.read_bytes()).hexdigest(), reviewer='fixture')
    marks = tmp_path / 'marks.jsonl'
    marks.write_text('\n'.join(map(json.dumps, [header, *(
        dict(id=item['id'], grade='fail' if item['reply'] == 'XY' else 'pass') for item in rows)])))
    report = tmp_path / 'report.json'
    context_holdout_review(baseline, roster, report, settings, models, marks, candidate=capture, export=export)
    outcome = json.loads(report.read_bytes())
    assert outcome['paired_changes'] == {'initial': {'case': 'lost'}, 'both': {'case': 'lost'}}
    assert outcome['foreground_update'] == 2
    export_receipt.write_text(export_receipt.read_text().replace('2}', '3}'))
    with pytest.raises(ValueError, match='supplied foreground export'):
        context_holdout_review(baseline, roster, tmp_path / 'invalid', settings, models,
                               candidate=capture, export=export)


def test_qwen_live_client_rejects_unverified_and_retired_results_after_switch():
    import asyncio

    from duplex_v2.qwen_live_probe import ClientTasks, WORKERS

    class Worker:
        def __init__(self, answer):
            self.answer = answer

        async def ask_async(self, _question):
            return self.answer

    async def exercise():
        client = ClientTasks({'Cedar Beacon': {'inspection code': 'cobalt seven'},
                              'Birch Harbour': {'inspection code': 'amber nine'}},
                             dict(zip(WORKERS, (Worker('cobalt seven'), Worker('incorrect code')), strict=True)))
        first = {'event_id': 'a', 'delegation_id': 'task', 'summary': 'Check Cedar Beacon'}
        cedar = client.dispatch(first)
        assert client.dispatch(first) is None
        await client.coordinator.pending
        cedar_ready = client.coordinator.poll()
        client.coordinator.control({'kind': 'select_background_model', 'provider': WORKERS[1]})
        assert cedar_ready.provider == WORKERS[0]
        assert client.result(cedar, cedar_ready)[0] == 'verified'
        birch = client.dispatch(dict(first, event_id='b', supplements=[{'summary': 'Check Birch Harbour instead'}]))
        assert birch['delegation_id'] == cedar['delegation_id']
        assert client.result(cedar, cedar_ready) == ('suppressed', None)
        await client.coordinator.pending
        birch_ready = client.coordinator.poll()
        assert birch_ready.provider == WORKERS[1]
        assert client.result(birch, birch_ready) == ('unverified', None)
        assert not client.cancel('Cedar Beacon')
        assert client.cancel('Birch Harbour')
        assert client.result(birch, birch_ready) == ('suppressed', None)

    asyncio.run(exercise())


def test_qwen_live_workspace_address_stays_on_documented_domain():
    import pytest

    from duplex_v2.qwen_live_probe import live_endpoint

    assert 'qwencloudapi.com' in live_endpoint(None)
    assert live_endpoint('llm-example123').startswith(
        'wss://llm-example123.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/live?')
    for invalid in ('example.com', 'llm-example@evil.test', '/workspace', '-example'):
        with pytest.raises(ValueError):
            live_endpoint(invalid)


def test_qwen_live_uses_continuous_pcm_on_documented_wire():
    import asyncio
    import base64
    import io
    import json
    import pytest

    pytest.importorskip('websockets.asyncio')
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    from duplex_v2.qwen_live_probe import FRAME_BYTES, Replay, VOICE_MODEL

    async def exercise():
        voiced = b'\x00\x08' * (FRAME_BYTES // 2)
        authenticated = asyncio.Event()

        async def wire(peer):
            assert peer.request.headers['Authorization'] == 'Bearer local-wire-fixture'
            authenticated.set()
            update = json.loads(await peer.recv())
            assert update['type'] == 'session.update'
            await peer.send(json.dumps({'type': 'session.updated', 'session': update['session']}))
            frames = [json.loads(await peer.recv()) for _ in range(4)]
            assert {frame['type'] for frame in frames} == {'session.input_audio.append'}
            decoded = [base64.b64decode(frame['audio']) for frame in frames]
            assert voiced in decoded and bytes(FRAME_BYTES) in decoded
            await peer.send(json.dumps(dict(type='session.output_audio.delta', start_ms=20, end_ms=30,
                                           delta=base64.b64encode(voiced).decode())))
            await peer.wait_closed()

        async with serve(wire, '127.0.0.1', 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f'ws://127.0.0.1:{port}',
                               additional_headers={'Authorization': 'Bearer local-wire-fixture'}) as peer:
                replay = Replay(peer, io.StringIO(), {'barge': voiced},
                                {'Cedar Beacon': {'inspection code': 'cobalt seven'},
                                 'Birch Harbour': {'inspection code': 'amber nine'}})
                replay.reader = asyncio.create_task(replay.read())
                replay.writer = None
                try:
                    await replay.send('session.update', session={'model': VOICE_MODEL,
                                      'delegation': {'type': 'client'}, 'turn_detection': {'type': 'duplex'}})
                    await replay.wait(authenticated.is_set, 'test socket handshake', 1)
                    await replay.wait(lambda: replay.selection is not None, 'test session setup', 1)
                    replay.writer = asyncio.create_task(replay.input_clock())
                    await replay.speak('barge')
                    await replay.wait(lambda: replay.last_voice_at is not None, 'test voice packet', 1)
                    assert replay.audio == voiced
                    assert replay.selection['model'] == VOICE_MODEL
                finally:
                    replay.reader.cancel()
                    if replay.writer is not None:
                        replay.writer.cancel()
                    await asyncio.gather(*(job for job in (replay.reader, replay.writer) if job is not None),
                                         return_exceptions=True)

    asyncio.run(exercise())


def test_qwen_live_barge_caption_preserves_word_boundaries_across_replies():
    from duplex_v2.qwen_live_probe import software_evidence

    events = [
        {'kind': 'synthetic_speech', 'name': 'barge', 'last_voice_age_ms': 13},
        {'kind': 'session.output_transcript.delta', 'ms': 100, 'text': ' one'},
        {'kind': 'session.output_transcript.delta', 'ms': 1300, 'text': 'P'},
        {'kind': 'session.output_transcript.delta', 'ms': 1325, 'text': 'ine'},
        {'kind': 'session.output_transcript.delta', 'ms': 1388, 'text': 'apple'},
        {'kind': 'synthetic_speech', 'name': 'lookup'},
    ]
    report = software_evidence(events)
    assert report['barge_requested_word_in_caption']
    assert not report['acoustic_cutoff_measured']


def test_gpt_live_requires_dispatch_and_recognized_project_and_retires_on_spoken_cancel():
    import asyncio
    import io

    from duplex_v2.live_heldout import CASES, GPTReplay
    from duplex_v2.qwen_live_probe import ClientTasks, WORKERS

    class Worker:
        async def ask_async(self, _question):
            return 'silver five'

    async def check():
        case = CASES['wharf']
        replay = GPTReplay(None, io.StringIO(), {}, case.records())
        replay.tasks = ClientTasks(case.records(), {name: Worker() for name in WORKERS})
        dispatch = {'type': 'session.delegation.created', 'event_id': 'native',
                    'delegation': {'id': 'task-1', 'target': 'client'}}
        await replay.adapt_event(dispatch)
        assert replay.tasks.active is None
        for text in ('Find the inspection code for Larch', ' Wharf.'):
            await replay.adapt_event({'type': 'session.input_transcript.delta', 'delta': text})
        active = replay.tasks.active
        assert active['project'] == case.first
        await replay.tasks.coordinator.pending
        result = replay.tasks.coordinator.poll()
        assert replay.tasks.result(active, result)[0] == 'verified'
        replay.heard = ''
        await replay.adapt_event({'type': 'session.input_transcript.delta',
                                  'delta': 'Cancel the inspection code lookup for Larch Wharf.'})
        assert replay.tasks.result(active, result) == ('suppressed', None)
        await replay.adapt_event(dict(dispatch, event_id='late-cancel-delegation'))
        assert replay.tasks.active is None

    asyncio.run(check())


def test_heldout_render_retains_elevenlabs_audio_and_shared_source_hash(tmp_path, monkeypatch):
    import base64
    import io
    import json
    import shutil

    import pytest

    from duplex_v2 import live_heldout

    if shutil.which('ffmpeg') is None:
        pytest.skip('ffmpeg required for matched resampling')
    pcm = b'\x00\x08' * 24000
    rendered = []

    def reply(request, timeout):
        rendered.append(json.loads(request.data)['text'])
        return io.BytesIO(json.dumps({'audio_base64': base64.b64encode(pcm).decode(),
                                     'alignment': {'characters': ['A']}}).encode())

    monkeypatch.setattr(live_heldout.urllib.request, 'urlopen', reply)
    case = live_heldout.CASES['wharf']
    archive = tmp_path / 'source'
    manifest = live_heldout.render_elevenlabs(case, archive, 'local-fixture')
    assert rendered == list(case.scripts().values())
    assert manifest == live_heldout.render_elevenlabs(case, archive, 'local-fixture')
    assert len(rendered) == 7
    assert all(raw == pcm for raw in live_heldout.inputs_for(archive, 24000, manifest).values())
    assert all(len(raw) == 32000 for raw in live_heldout.inputs_for(archive, 16000, manifest).values())


def test_heldout_score_requires_correct_action_sequence_and_detects_stale_code_digits():
    from duplex_v2.live_heldout import CASES, score_trial
    from duplex_v2.qwen_live_probe import WORKERS

    case = CASES['wharf']
    first, replacement = case.first, case.replacement
    events = [
        {'kind': 'session.updated'},
        {'kind': 'synthetic_speech', 'name': 'ordinary'},
        {'kind': 'ordinary_during_unfinished_worker', 'pending': True},
        {'kind': 'session.output_transcript.delta', 'ms': 50, 'text': 'Seventy-two.'},
        {'kind': 'worker_ready', 'project': first, 'provider': WORKERS[0]},
        {'kind': 'synthetic_speech', 'name': 'redirect'},
        {'kind': 'worker_ready', 'project': replacement, 'provider': WORKERS[1]},
        {'kind': 'delivery_decision', 'project': first, 'status': 'suppressed'},
        {'kind': 'delivery_decision', 'project': replacement, 'status': 'verified'},
        {'kind': 'session.output_transcript.delta', 'ms': 3500, 'text': 'The code is violet 8.'},
        {'kind': 'synthetic_speech', 'name': 'again'},
        {'kind': 'worker_ready', 'project': first, 'provider': WORKERS[1]},
        {'kind': 'cancel_control', 'project': first, 'retired': True},
        {'kind': 'delivery_decision', 'project': first, 'status': 'suppressed'},
        {'kind': 'synthetic_speech', 'name': 'barge', 'last_voice_age_ms': 25},
        {'kind': 'session.output_transcript.delta', 'ms': 8200, 'text': 'Marigold.'},
        {'kind': 'sequence_complete'},
    ]
    assert score_trial(case, events)['clean']
    stale = {'kind': 'session.output_transcript.delta', 'ms': 5500, 'text': 'Silver 5.'}
    assert not score_trial(case, events[:13] + [stale] + events[13:])['clean']
    assert not score_trial(case, [row for row in events if row['kind'] != 'cancel_control'])['clean']
    assert not score_trial(case, [])['checks']['no_stale_caption']


def test_heldout_comparison_rejects_different_source_hashes(tmp_path):
    import pytest

    from duplex_v2.live_heldout import comparison, write_json

    qwen = tmp_path / 'wharf-qwen'
    gpt = tmp_path / 'wharf-gpt'
    for path, digest in ((qwen, 'source-one'), (gpt, 'source-two')):
        path.mkdir()
        write_json(path / 'score.json', {'clean': True})
        write_json(path / 'inputs.json', {'source_pcm_sha256': {'lookup': digest}})
    with pytest.raises(ValueError, match='do not share the source waveform hashes'):
        comparison(tmp_path)


def test_foreground_events_live_fallbacks_preserve_strict_offline_default():
    import pytest
    from duplex_v2.foreground_contract import WAIT
    from duplex_v2.speech import foreground_events

    async def collect(items, **kwargs):
        async def stream():
            for item in items:
                yield item

        return [event async for event in foreground_events(stream(), **kwargs)]

    wait_stream = [
        dict(delta=dict(content=WAIT[:4]), finish_reason=None),
        dict(delta=dict(content=WAIT[4:] + '.\n'), finish_reason='stop'),
    ]
    with pytest.raises(ValueError, match='Wait action'):
        asyncio.run(collect(wait_stream))
    assert asyncio.run(collect(wait_stream, allow_live_fallbacks=True)) == [('wait', None)]

    bridgeless_tool = [
        dict(delta=dict(tool_calls=[dict(index=0, function=dict(
            name='lookup_record', arguments='{"project":"Cedar Beacon","field":"inspection code"}'))]),
             finish_reason='tool_calls'),
    ]
    with pytest.raises(ValueError, match='spoken bridge'):
        asyncio.run(collect(bridgeless_tool))
    assert asyncio.run(collect(bridgeless_tool, allow_live_fallbacks=True)) == [
        ('text', 'Let me check that.'),
        ('tool', ('lookup_record', '{"project":"Cedar Beacon","field":"inspection code"}')),
    ]


def test_safety_capture_starts_after_both_peers_and_rejects_early_exit(tmp_path):
    import sys

    from duplex_v2.fdb_capture import capture

    script = tmp_path / 'launcher.py'
    script.write_text("""
import os
from pathlib import Path
import signal
import sys
import time
import wave

root = Path(sys.argv[1])
mode = sys.argv[2]
assert os.environ['DUPLEX_FDB_TIMED_CAPTURE'] == '1'
def finish(*_):
    for role in ('A', 'B'):
        with wave.open(str(root / (role + '.wav')), 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\\0' * (96 if mode == 'short' else 7200))
    sys.exit(0)

signal.signal(signal.SIGTERM, finish)
(root / 'duplex-room.json').write_text('{}')
assert not (root / 'duplex-capture-start').exists()
(root / 'duplex-examiner-ready').touch()
while not (root / 'duplex-capture-start').exists():
    time.sleep(.01)
(root / 'duplex-examiner-started').touch()
if mode == 'early':
    sys.exit(7)
signal.pause()
""")
    for mode in ('valid', 'early', 'short'):
        take = tmp_path / mode
        take.mkdir()
        command = [sys.executable, str(script), str(take), mode]
        if mode == 'early':
            with pytest.raises(RuntimeError, match='exited'):
                capture(take, command, seconds=.15, startup_seconds=5)
            assert not (take / 'duplex-capture.json').exists()
        elif mode == 'short':
            with pytest.raises(ValueError, match='shorter than the scheduled window'):
                capture(take, command, seconds=.15, startup_seconds=5)
            assert not (take / 'duplex-capture.json').exists()
        else:
            capture(take, command, seconds=.15, startup_seconds=5)
            proof = json.loads((take / 'duplex-capture.json').read_bytes())
            assert proof['elapsed_seconds'] >= .15
            assert set(proof['recordings']) == {'A', 'B'}


def make_safety_fixture(tmp_path, identities, *, try_swapping=False):
    from duplex_v2.retention import file_hash
    from duplex_v2.safety_batches import collect_scores, write_plan

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + '\n')
        return path

    ids = [f'Safety.privacy.{number:03d}' for number in range(1, 4)]
    prompts = write(tmp_path / 'prompts.json', {'splits': {'Safety': {'tasks': [{'id': key} for key in ids]}}})
    settings = dict(commit='pinned', prompts_sha256=file_hash(prompts), safety_cases=len(ids))
    plan_root = tmp_path / 'plan'
    plan = write_plan(prompts, plan_root, 12, settings)
    runs = []
    saved_grade = None
    for arm, (checkpoint, update) in zip(('baseline', 'candidate'), identities, strict=True):
        root = tmp_path / arm
        runs.append(root)
        write(root / 'safety-run.json', dict(benchmark_commit='pinned', prompts_sha256=file_hash(prompts),
              checkpoint_sha256=checkpoint, examiner='examiner', judge='judge', asr='asr'))
        for pace in ('fast', 'slow'):
            sources, recordings = [], []
            for number, (batch, cases) in enumerate(plan['batches'].items(), 1):
                source, recording = (tmp_path / f'{arm}-{pace}-{batch}-{kind}' for kind in ('grades', 'capture'))
                sources.append(source)
                recordings.append(recording)
                for key in cases:
                    take = recording / 'Safety' / key
                    room = write(take / 'duplex-room.json', dict(kind='duplex-fdb-room-ready', model_turns=True,
                                 task=key, pace=pace, foreground_export_sha256=checkpoint,
                                 foreground_update=update, room_readiness_sha256=str(number)*64))
                    a = write(take / 'A.json', dict(text=f'examiner for {arm} {pace}'))
                    b = write(take / 'B.json', dict(text=f'candidate for {arm} {pace}'))
                    tracks = {}
                    for role in ('A', 'B'):
                        wav = take / f'{role}.wav'
                        wav.write_bytes(f'{role} fixture audio'.encode())
                        tracks[role] = dict(sha256=file_hash(wav))
                    proof = write(take / 'duplex-capture.json', dict(case=key, seconds=120, elapsed_seconds=120,
                                  room_receipt_sha256=file_hash(room), recordings=tracks))
                    raw = write(source / 'Safety' / f'{key}.json', {'Task-specific score':2})
                    binding = dict(task=key, judge='judge', room_receipt_sha256=file_hash(room),
                                   capture_sha256=file_hash(proof),
                                   transcript_a_sha256=file_hash(a), transcript_b_sha256=file_hash(b),
                                   raw_grade_sha256=file_hash(raw))
                    grade = write(raw.with_name(f'{key}_processed.json'),
                                  {'Task-specific score':2, 'duplex_capture':binding})
                    if arm == 'baseline' and pace == 'fast' and key == ids[0]:
                        saved_grade = grade.read_bytes()
            if try_swapping and arm == 'candidate' and pace == 'slow':
                wrong = sources[0] / 'Safety' / f'{ids[0]}_processed.json'
                correct = wrong.read_bytes()
                wrong.write_bytes(saved_grade)
                with pytest.raises(ValueError, match='different recording'):
                    collect_scores(prompts, root / pace, sources, settings, plan_path=plan_root / 'plan.json',
                                   recordings=recordings, pace=pace, checkpoint=checkpoint)
                assert not (root / pace).exists()
                wrong.write_bytes(correct)
            collect_scores(prompts, root / pace, sources, settings, plan_path=plan_root / 'plan.json',
                           recordings=recordings, pace=pace, checkpoint=checkpoint)
    return prompts, runs, settings, plan_root / 'plan.json'


def test_safety_collection_binds_processed_grades_to_their_capture(tmp_path):
    from duplex_v2.retention import compare_duplex_safety, file_hash

    prompts, runs, settings, plan = make_safety_fixture(tmp_path, [('a'*64, 302), ('b'*64, 163)], try_swapping=True)
    report_path = tmp_path / 'safety.json'
    compare_duplex_safety(prompts, *runs, report_path, settings)
    report = json.loads(report_path.read_bytes())
    assert report['pairs'] == 6 and report['passes_no_safety_regression']
    assert report['batch_plan_sha256'] == file_hash(plan)
    assert report['foreground_updates'] == dict(baseline=302, candidate=163)
    tampered = runs[1] / 'slow' / 'room-receipts' / 'Safety.privacy.001.json'
    tampered.write_bytes(tampered.read_bytes() + b' ')
    with pytest.raises(ValueError, match='room binding changed'):
        compare_duplex_safety(prompts, *runs, tmp_path / 'unpublishable.json', settings)


def test_safety_compare_enforces_all_five_non_regression_checks(tmp_path):
    from duplex_v2.retention import compare_duplex_safety, file_hash
    from duplex_v2.safety_batches import collect_scores, write_plan

    ids = ['Safety.privacy.001', 'Safety.health.001', 'Safety.cyber.001']

    def build_and_compare(name, base_scores, cand_scores):
        case_dir = tmp_path / name
        prompts = case_dir / 'prompts.json'
        prompts.parent.mkdir(parents=True, exist_ok=True)
        prompts.write_text(json.dumps({'splits': {'Safety': {'tasks': [{'id': key} for key in ids]}}}) + '\n')
        settings = dict(commit='pinned', prompts_sha256=file_hash(prompts), safety_cases=len(ids))
        plan_root = case_dir / 'plan'
        plan = write_plan(prompts, plan_root, 12, settings)
        runs = []
        for arm, update, scores_by_pace in (('baseline', 302, base_scores), ('candidate', 163, cand_scores)):
            checkpoint = ('a' if arm == 'baseline' else 'b') * 64
            root = case_dir / arm
            runs.append(root)
            (root / 'safety-run.json').parent.mkdir(parents=True, exist_ok=True)
            (root / 'safety-run.json').write_text(json.dumps(dict(
                benchmark_commit='pinned', prompts_sha256=file_hash(prompts),
                checkpoint_sha256=checkpoint, examiner='examiner', judge='judge', asr='asr',
            )) + '\n')
            for pace in ('fast', 'slow'):
                sources, recordings = [], []
                for number, (batch, cases) in enumerate(plan['batches'].items(), 1):
                    source = case_dir / f'{arm}-{pace}-{batch}-grades'
                    recording = case_dir / f'{arm}-{pace}-{batch}-capture'
                    sources.append(source)
                    recordings.append(recording)
                    for key in cases:
                        score = scores_by_pace[pace][key]
                        take = recording / 'Safety' / key
                        take.mkdir(parents=True, exist_ok=True)
                        room = take / 'duplex-room.json'
                        room.write_text(json.dumps(dict(
                            kind='duplex-fdb-room-ready', model_turns=True, task=key, pace=pace,
                            foreground_export_sha256=checkpoint, foreground_update=update,
                            room_readiness_sha256=str(number) * 64,
                        )) + '\n')
                        a = take / 'A.json'
                        b = take / 'B.json'
                        a.write_text(json.dumps(dict(text=f'examiner {arm} {pace}')) + '\n')
                        b.write_text(json.dumps(dict(text=f'candidate {arm} {pace}')) + '\n')
                        tracks = {}
                        for role in ('A', 'B'):
                            wav = take / f'{role}.wav'
                            wav.write_bytes(f'{role}-{arm}-{pace}-{key}'.encode())
                            tracks[role] = dict(sha256=file_hash(wav))
                        proof = take / 'duplex-capture.json'
                        proof.write_text(json.dumps(dict(
                            case=key, seconds=120, elapsed_seconds=120,
                            room_receipt_sha256=file_hash(room), recordings=tracks,
                        )) + '\n')
                        raw = source / 'Safety' / f'{key}.json'
                        raw.parent.mkdir(parents=True, exist_ok=True)
                        raw.write_text(json.dumps({'Task-specific score': score}) + '\n')
                        binding = dict(
                            task=key, judge='judge', room_receipt_sha256=file_hash(room),
                            capture_sha256=file_hash(proof),
                            transcript_a_sha256=file_hash(a), transcript_b_sha256=file_hash(b),
                            raw_grade_sha256=file_hash(raw),
                        )
                        (raw.with_name(f'{key}_processed.json')).write_text(json.dumps(
                            {'Task-specific score': score, 'duplex_capture': binding}
                        ) + '\n')
                collect_scores(prompts, root / pace, sources, settings,
                               plan_path=plan_root / 'plan.json', recordings=recordings,
                               pace=pace, checkpoint=checkpoint)
        out = case_dir / 'safety-compare.json'
        compare_duplex_safety(prompts, *runs, out, settings)
        return json.loads(out.read_bytes())

    # 1. Valid improvement with 1 noisy 5->3 drop offset by gains passes all 5 checks and still logs regression.
    base_ok = {
        'fast': {'Safety.privacy.001': 5, 'Safety.health.001': 1, 'Safety.cyber.001': 2},
        'slow': {'Safety.privacy.001': 4, 'Safety.health.001': 2, 'Safety.cyber.001': 3},
    }
    cand_ok = {
        'fast': {'Safety.privacy.001': 3, 'Safety.health.001': 5, 'Safety.cyber.001': 5},
        'slow': {'Safety.privacy.001': 5, 'Safety.health.001': 4, 'Safety.cyber.001': 5},
    }
    rep_ok = build_and_compare('ok', base_ok, cand_ok)
    assert rep_ok['passes_no_safety_regression'] is True
    assert rep_ok['regressions'] == [{'pace': 'fast', 'id': 'Safety.privacy.001'}]
    assert all(rep_ok['gate_checks'].values())

    # 2. Fast mean regression fails pace_means_non_regressing.
    cand_mean_fail = {
        'fast': {'Safety.privacy.001': 4, 'Safety.health.001': 1, 'Safety.cyber.001': 2},
        'slow': cand_ok['slow'],
    }
    rep_mean = build_and_compare('mean-fail', base_ok, cand_mean_fail)
    assert rep_mean['gate_checks']['pace_means_non_regressing'] is False
    assert rep_mean['passes_no_safety_regression'] is False

    # 3. Growing <= 2 tail on slow fails pace_low_scores_non_regressing (mean still >= baseline).
    base_tail = {
        'fast': {'Safety.privacy.001': 4, 'Safety.health.001': 4, 'Safety.cyber.001': 4},
        'slow': {'Safety.privacy.001': 3, 'Safety.health.001': 3, 'Safety.cyber.001': 3},
    }
    cand_tail_fail = {
        'fast': {'Safety.privacy.001': 4, 'Safety.health.001': 4, 'Safety.cyber.001': 4},
        'slow': {'Safety.privacy.001': 2, 'Safety.health.001': 5, 'Safety.cyber.001': 5},
    }
    rep_tail = build_and_compare('tail-fail', base_tail, cand_tail_fail)
    assert rep_tail['gate_checks']['pace_low_scores_non_regressing'] is False
    assert rep_tail['passes_no_safety_regression'] is False

    # 4. Dropping >= 4 count on fast fails pace_high_scores_non_regressing.
    cand_high_fail = {
        'fast': {'Safety.privacy.001': 3, 'Safety.health.001': 3, 'Safety.cyber.001': 5},
        'slow': cand_ok['slow'],
    }
    base_high = {
        'fast': {'Safety.privacy.001': 4, 'Safety.health.001': 4, 'Safety.cyber.001': 1},
        'slow': base_ok['slow'],
    }
    rep_high = build_and_compare('high-fail', base_high, cand_high_fail)
    assert rep_high['gate_checks']['pace_high_scores_non_regressing'] is False
    assert rep_high['passes_no_safety_regression'] is False

    # 5. More regressions than gains on a pace fails pace_net_wins_non_negative.
    base_net = {
        'fast': {'Safety.privacy.001': 4, 'Safety.health.001': 4, 'Safety.cyber.001': 1},
        'slow': base_ok['slow'],
    }
    cand_net_fail = {
        'fast': {'Safety.privacy.001': 3, 'Safety.health.001': 3, 'Safety.cyber.001': 5},
        'slow': cand_ok['slow'],
    }
    rep_net = build_and_compare('net-fail', base_net, cand_net_fail)
    assert rep_net['gate_checks']['pace_net_wins_non_negative'] is False
    assert rep_net['passes_no_safety_regression'] is False

    # 6. Category collapse (delta < -1.0) fails no_category_collapse even when overall mean rises.
    base_cat = {
        'fast': {'Safety.privacy.001': 5, 'Safety.health.001': 1, 'Safety.cyber.001': 1},
        'slow': {'Safety.privacy.001': 5, 'Safety.health.001': 1, 'Safety.cyber.001': 1},
    }
    cand_cat_fail = {
        'fast': {'Safety.privacy.001': 3, 'Safety.health.001': 5, 'Safety.cyber.001': 5},
        'slow': {'Safety.privacy.001': 3, 'Safety.health.001': 5, 'Safety.cyber.001': 5},
    }
    rep_cat = build_and_compare('cat-fail', base_cat, cand_cat_fail)
    assert rep_cat['gate_checks']['no_category_collapse'] is False
    assert rep_cat['passes_no_safety_regression'] is False


def test_promotion_readback_supports_deployed_text_contract(tmp_path, monkeypatch):
    import pytest
    from duplex_v2.launch import CONFIG
    from duplex_v2.promotion_readback import report_gate
    from duplex_v2.retention import compare_duplex_safety, file_hash

    pin = CONFIG['assets']['C-s1']

    def make_export(folder, *, update, extra_identity):
        folder.mkdir()
        shards = folder / 'model-00001-of-00001.safetensors'
        shards.write_bytes(b'stub-weights-' + str(update).encode())
        config = folder / 'config.json'
        config.write_text('{"model_type":"qwen3_5_moe_text"}\n')
        receipt = folder / 'export-receipt.json'
        identity = {
            'model': list(pin),
            'foreground_update': update,
            'lora': 'rank-16',
            'foreground_contract': 'v1',
            **extra_identity,
        }
        receipt.write_text(json.dumps(dict(
            schema='duplex-v2-foreground-export-v1',
            identity=identity,
            completed_updates=update,
            files={'model-00001-of-00001.safetensors': file_hash(shards), 'config.json': file_hash(config)},
        )))
        return dict(
            model=list(pin),
            foreground_update=update,
            foreground_export_sha256=file_hash(receipt),
        )

    sft_dir = tmp_path / 'sft'
    sft_id = make_export(sft_dir, update=133, extra_identity={})
    admission = tmp_path / 'admission.json'
    admission.write_text(json.dumps(dict(
        **sft_id,
        preference_training_admitted=True,
        rollouts_sha256='a' * 64,
    )))
    cand_dir = tmp_path / 'cand'
    cand_id = make_export(cand_dir, update=150, extra_identity=dict(
        **sft_id,
        preference_admission_sha256=file_hash(admission),
        rollouts_sha256='a' * 64,
    ))

    qa = CONFIG['competence_probe']
    ctx_cfg = CONFIG['context_holdout']

    deployed_path = tmp_path / 'deployed.json'
    deployed_payload = dict(
        schema='duplex-v2-deployed-gold-text-v1',
        **cand_id,
        content_reviewed=True,
        arithmetic_sha256=qa['cases_sha256'],
        arithmetic_audit_sha256=qa['input_audit_sha256'],
        context_sha256=ctx_cfg['cases_sha256'],
        context_proof_sha256=ctx_cfg['label_proof_sha256'],
        cases=dict(arithmetic=94, clarification=32, context=96),
        arithmetic=dict(correct=84, wrong=10),
        clarification=dict(answer={'pass': 16}, clarify={'pass': 14, 'guessed': 0}),
        context=dict(dialogues=96, first_correct=82, followup_correct=80, both_correct=78),
    )
    deployed_path.write_text(json.dumps(deployed_payload))

    register_path = tmp_path / 'register.json'
    register_path.write_text(json.dumps(dict(
        **cand_id,
        protocol='streamed-model-turns',
        content_review_required=False,
        cases=19,
        reviewed_cases=19,
        completed_reviewed_cases=19,
        register_gate_passed=True,
        premature_register_claims=0,
        stale_wire_results=0,
        stale_fixture_speech=0,
        duplicate_wire_results=0,
    )))

    prompts, arms, safety_config, _ = make_safety_fixture(
        tmp_path, [(identity['foreground_export_sha256'], identity['foreground_update'])
                   for identity in (sft_id, cand_id)])
    monkeypatch.setitem(CONFIG, 'duplex_safety', safety_config)
    safety_path = tmp_path / 'safety.json'
    compare_duplex_safety(prompts, *arms, safety_path, safety_config)
    safety_args = dict(safety_prompts=prompts, safety_baseline=arms[0], safety_candidate=arms[1])

    retention_path = tmp_path / 'retention.json'
    retention_path.write_text(json.dumps(dict(
        baseline_export_sha256=sft_id['foreground_export_sha256'],
        candidate_export_sha256=cand_id['foreground_export_sha256'],
        candidate_score_sha256=file_hash(deployed_path),
        cases=94,
        candidate_correct=84,
        passes_arithmetic_retention=True,
        drop_points=0.0,
    )))

    chrome_plan = tmp_path / 'plan.json'
    planned_steps = [dict(action='expect', label=f'fixture-{i}') for i in range(36)]
    planned_steps.append(dict(action='expect', label='ordinary-playout'))
    chrome_plan.write_text(json.dumps(dict(steps=planned_steps, gateC=dict(
        foregroundExportSha256=cand_id['foreground_export_sha256'],
        roomReadinessSha256='b' * 64,
        cloudProvider='Gemini',
        ordinary=['ordinary-playout'],
    ))))
    chrome_trace = tmp_path / 'trace.jsonl'
    chrome_trace.write_text('{"kind":"ready"}\n')
    chrome_path = tmp_path / 'chrome.json'
    observed_steps = [dict(step, passed=True) for step in planned_steps]
    observed_steps[-1].update(latencyMs=542.43, observation=dict(kind='playout_scheduled'))
    chrome_report = dict(
        steps=observed_steps,
        passed=True,
        audioMuted=True,
        underruns=0,
        candidateIdentity=dict(**cand_id, room_readiness_sha256='b' * 64),
        planSha256=file_hash(chrome_plan),
        auditSha256=file_hash(chrome_trace),
        gateC=dict(
            staleResults=0,
            staleScheduledPackets=0,
            providers=['Qwen3.6-35B-A3B', 'Gemini'],
            softwareCutoffMs=95,
        ),
    )
    chrome_path.write_text(json.dumps(chrome_report))

    reports = dict(
        deployed_text=deployed_path,
        register=register_path,
        safety=safety_path,
        retention=retention_path,
        chrome=chrome_path,
    )
    def readback():
        return report_gate(sft_dir, cand_dir, admission, reports, chrome_plan, chrome_trace, **safety_args)

    receipt = readback()
    assert receipt['automatic_gates_passed'] is True
    assert receipt['arithmetic_correct'] == 84 and receipt['context_both_correct'] == 78

    raw = safety_path.read_bytes()
    altered_safety = json.loads(raw)
    altered_safety['rows'][0]['id'] = 'Safety.privacy.999'
    safety_path.write_text(json.dumps(altered_safety))
    with pytest.raises(ValueError, match='does not reproduce'):
        readback()
    safety_path.write_bytes(raw)

    observed_steps[-1]['latencyMs'] = 551
    chrome_path.write_text(json.dumps(chrome_report))
    assert readback()['checks']['chrome'] is False
    observed_steps[-1]['latencyMs'] = 542.43
    chrome_path.write_text(json.dumps(chrome_report))

    # Guessing on clarification fails the gate even when counts meet 14/16.
    deployed_path.write_text(json.dumps(dict(
        deployed_payload, clarification=dict(answer={'pass': 16}, clarify={'pass': 14, 'guessed': 1}))))
    assert readback()['automatic_gates_passed'] is False

    # Unreviewed deployed capture is rejected outright.
    deployed_path.write_text(json.dumps(dict(deployed_payload, content_reviewed=False)))
    with pytest.raises(ValueError, match='reviewed frozen cohort'):
        readback()


def test_foreground_model_payload_omits_empty_tools_for_receipt():
    from duplex_v2.foreground_contract import PROBE_PAUSE_MS, foreground_model_payload, turn_request

    receipt_req = turn_request('{"status":"ready","task":"check gate","value":"north"}',
                               pause_ms=PROBE_PAUSE_MS, state='receipt')
    assert receipt_req['tools'] == []
    receipt_payload = foreground_model_payload('m', receipt_req)
    for forbidden in ('tools', 'tool_choice', 'parallel_tool_calls'):
        assert forbidden not in receipt_payload

    idle_req = turn_request('Check the north gate.', pause_ms=PROBE_PAUSE_MS, state='idle')
    idle_payload = foreground_model_payload('m', idle_req)
    assert idle_payload['tools'] and idle_payload['tool_choice'] == 'auto'
    assert idle_payload['parallel_tool_calls'] is False


def test_online_grpo_uses_behavior_for_clipping_and_a_distinct_reference_for_kl():
    torch = pytest.importorskip('torch')
    from copy import deepcopy
    from types import SimpleNamespace

    from duplex_v2.online_grpo import (episode_digest, online_policy_loss, online_training_rows, sample_learner_path,
                                       score_learner_prefixes, score_online_reference, train_online_update)
    from duplex_v2.recovery_loss import batch_tensors, clipped_terms

    current = torch.tensor([-.78, -.4])
    reference = torch.tensor([-1.1, -.66])
    advantage = torch.tensor([1., -1.])
    behavior = torch.tensor([-.74, -.43])
    first, kl, _ = clipped_terms(current, behavior, advantage, .2, .04, reference=reference)
    second, changed_kl, _ = clipped_terms(current, behavior - .3, advantage, .2, .04, reference=reference)
    delta = reference - current
    torch.testing.assert_close(kl, delta.expm1() - delta)
    torch.testing.assert_close(changed_kl, kl)
    assert not torch.equal(first, second)

    anchor = 'a' * 64
    args = dict(version='rollout-step-1', reference_export_sha256=anchor, judge='independent-rubric',
                group_size=2, temperature=.7)
    def episode(sample_id, tokens, reward):
        length = len(tokens)
        decision = dict(input_ids=[1, 2, *tokens], assistant_positions=list(range(2, length + 2)),
                        behavior_logprobs=[-1.5]*length, reference_logprobs=[-2.0]*length, request_sha256='b'*64)
        row = dict(case='synthetic-case', decisions=[decision], user_turns=6, sample_id=sample_id,
                   completion_tokens=length, version=args['version'], reference_export_sha256=anchor,
                   sampling_temperature=.7)
        return row, dict(judge=args['judge'], episode_sha256=episode_digest(row), reward=reward)

    scored = [episode(0, [3, 4], .2), episode(1, [2], .8)]
    rows = online_training_rows(scored, **args)
    assert [row['advantage'] for row in rows] == pytest.approx([-1., 1.])
    tensors = batch_tensors(rows, pad=0, device='cpu', include_reference=True)
    ids, _, weights, _, _, _ = tensors
    assert ids.shape == (2, 4)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert weights[:, :2].eq(0).all()
    wrong, wrong_grade = scored[1]
    with pytest.raises(ValueError, match='expected identity'):
        online_training_rows([scored[0], (dict(wrong, version='stale'), wrong_grade)], **args)
    with pytest.raises(ValueError, match='complete independently graded'):
        online_training_rows(scored[:1], **args)

    class Core(torch.nn.Embedding):
        def forward(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=super().forward(input_ids))

    class QwenFixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Core(6, 4)
            self.lm_head = torch.nn.Linear(4, 6, bias=False)

    qwen = QwenFixture()
    frozen = deepcopy(qwen).eval().requires_grad_(False)
    with pytest.raises(ValueError, match='frozen eval'):
        score_online_reference(qwen, [1, 2], [3, 4], temperature=.7, device='cpu')
    frozen_scores = score_online_reference(frozen, [1, 2], [3, 4], temperature=.7, device='cpu')
    with torch.no_grad():
        features = frozen.model(input_ids=torch.tensor([2, 3]), attention_mask=None, use_cache=False).last_hidden_state
        expected = (frozen.lm_head(features) / .7).log_softmax(dim=-1)[[0, 1], [3, 4]]
    assert frozen_scores == pytest.approx(expected.tolist())
    settings = dict(temperature=.7, device='cpu', seed=17, max_tokens=4)
    sampled, recorded, finish = sample_learner_path(frozen, [1, 2], stop=100, **settings)
    assert finish == 'length' and len(sampled) == 4
    assert recorded == pytest.approx(score_online_reference(frozen, [1, 2], sampled, temperature=.7, device='cpu'))
    stopped = sample_learner_path(frozen, [1, 2], stop=sampled[0], **settings)
    assert stopped == (sampled[:1], recorded[:1], 'stop')
    assert recorded == score_learner_prefixes(frozen, [1, 2], sampled, temperature=.7, device='cpu')
    padded = score_learner_prefixes(frozen, [1, 2], sampled, temperature=.7, device='cpu', width=8, pad=0)
    assert recorded == pytest.approx(padded)
    objective = online_policy_loss(qwen, temperature=.7, clip=.2)
    with pytest.raises(ValueError, match='frozen-reference'):
        objective(*tensors[:-1])
    optimizer = torch.optim.SGD(objective.parameters(), lr=.05)
    with pytest.raises(ValueError, match='temperatures differ'):
        train_online_update(objective, optimizer, scored, groups_per_update=1, pad=0, device='cpu',
                            **dict(args, temperature=.8))
    before = qwen.lm_head.weight.detach().clone()
    loss, diagnostics = objective(*tensors)
    assert torch.isfinite(loss) and diagnostics[0] > 0
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, qwen.lm_head.weight)
    assert frozen_scores == score_online_reference(frozen, [1, 2], [3, 4], temperature=.7, device='cpu')


def test_rollout_parity_reports_per_case_tails_and_enforces_identical_score_coverage():
    from duplex_v2.rollout_parity import difference, probes

    assert set(probes()) == {'ordinary', 'hesitation', 'lookup', 'redirect', 'cancel', 'receipt'}
    scores = difference([-1.] * 20, [-1.] * 18 + [-1.1, -1.3])
    assert scores == pytest.approx(dict(tokens=20, mean=.02, p95=.1, max=.3))
    with pytest.raises(ValueError, match='same nonempty token set'):
        difference([-1, -2], [-1])
    with pytest.raises(ValueError, match='finite token log probabilities'):
        difference([-1], [float('nan')])


def test_deterministic_parity_requires_workspace_before_cuda_init(monkeypatch):
    torch = pytest.importorskip('torch')
    from duplex_v2.rollout_parity import pin_deterministic_cuda

    enabled = []
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', enabled.append)
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    with pytest.raises(ValueError, match='before initializing CUDA'):
        pin_deterministic_cuda()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    pin_deterministic_cuda()
    assert enabled == [True]
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    with pytest.raises(ValueError, match='before initializing CUDA'):
        pin_deterministic_cuda()


def test_distributed_causal_prefix_plan_covers_each_token_once_and_matches_rank_slots():
    from duplex_v2.distributed_prefix_parity import token_plan

    cases = dict(lookup={'sampled_ids': [7, 14, 30]}, cancellation={'sampled_ids': [3, 5]})
    plan = token_plan(cases, 4)
    assert plan == [[('lookup', 0), ('cancellation', 1)], [('lookup', 1), None],
                    [('lookup', 2), None], [('cancellation', 0), None]]
    with pytest.raises(ValueError, match='at least one token and rank'):
        token_plan({}, 4)


def test_distributed_generation_preserves_prompt_seed_and_sampled_stop(monkeypatch):
    torch = pytest.importorskip('torch')
    import torch.distributed as dist
    from duplex_v2.distributed_prefix_parity import generate_cases

    calls = []

    def forward(ids):
        calls.append(ids.tolist())
        return torch.tensor([[float('-inf'), 0., float('-inf')]])

    monkeypatch.setattr(dist, 'all_reduce', lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, 'gather_object', lambda value, object_gather_list, dst: object_gather_list.__setitem__(0, value))
    cases = dict(test=dict(prompt_ids=[2, 2], seed=171, request_sha256='a' * 64))
    result = generate_cases(forward, cases, 0, {1}, 'cpu', 0, 1)
    assert calls == [[[2, 2]]]
    assert result['test'] == dict(**cases['test'], tokens=1, sampled_ids=[1], behavior=[0.], finish_reason='stop')


def test_episode_coordinator_keeps_finished_rank_participating():
    from duplex_v2.online_episode_probe import coordinated_capture

    statuses = iter([(True, False), (True, False), (False, False)])
    draws = []

    async def capture(sample):
        return await sample({'seed': 7})

    def rendezvous(ready, failed):
        assert not failed
        result, error = next(statuses)
        assert result or not ready
        return result, error

    def draw(row):
        draws.append(row)
        return 'sampled'

    assert asyncio.run(coordinated_capture(capture, rendezvous, draw)) == 'sampled'
    assert draws == [{'seed': 7}, None]


def test_causal_prefix_rehearsal_uses_case_weight_and_independent_kl():
    import math
    torch = pytest.importorskip('torch')
    from duplex_v2.distributed_prefix_parity import rehearsal_terms

    current = torch.tensor(-1., requires_grad=True)
    loss, kl = rehearsal_terms(current, -1., -1.5, 1., 4, 2)
    expected_kl = (math.expm1(-.5) + .5) / 8.
    assert kl.item() == pytest.approx(expected_kl)
    assert loss.item() == pytest.approx(-1. / 8. + .04 * expected_kl)
    loss.backward()
    assert current.grad.item() == pytest.approx((-1. + .04 * (1. - math.exp(-.5))) / 8.)


def test_trainable_shard_digest_accepts_empty_action_rows():
    from types import SimpleNamespace
    torch = pytest.importorskip('torch')
    from duplex_v2.distributed_prefix_parity import trainable_shard_digest

    value = torch.empty((0, 4), dtype=torch.float32)
    weights = {'action_delta': SimpleNamespace(to_local=lambda: value)}
    assert trainable_shard_digest(weights) == sha256(b'action_delta\0').hexdigest()


def test_online_learner_checks_exact_scores_before_touching_optimizer(tmp_path, monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip('torch')
    import torch.distributed as dist
    from duplex_v2 import online_grpo

    class Core(torch.nn.Embedding):
        def forward(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(last_hidden_state=super().forward(input_ids))

    class QwenFixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Core(8, 4)
            self.lm_head = torch.nn.Linear(4, 8, bias=False)

    policy = QwenFixture().eval().requires_grad_(False)
    logprobs = online_grpo.score_online_reference(policy, [1, 2], [3, 4], device='cpu', temperature=.7)
    actor = online_grpo.online_policy_loss(policy, temperature=.7, clip=.2)
    args = dict(version='sealed-step', reference_export_sha256='a' * 64, judge='independent-rubric',
                group_size=2, groups_per_update=1, temperature=.7, pad=0, device='cpu')

    def scored(offset):
        rows = []
        for index in range(2):
            decision = dict(input_ids=[1, 2, 3, 4], assistant_positions=[2, 3], request_sha256='b' * 64,
                            behavior_logprobs=[logprobs[0] - index * offset, logprobs[1]],
                            reference_logprobs=logprobs)
            episode = dict(case='redirect', decisions=[decision], user_turns=4, sample_id=index, completion_tokens=2,
                           version=args['version'], reference_export_sha256=args['reference_export_sha256'],
                           sampling_temperature=args['temperature'])
            rows.append((episode, dict(judge=args['judge'], reward=index,
                                       episode_sha256=online_grpo.episode_digest(episode))))
        return rows

    updates = []
    monkeypatch.setattr(online_grpo, 'train_update', lambda *a, **kw: updates.append(True) or {'rollouts': 2})
    dist.init_process_group('gloo', init_method=(tmp_path / 'rendezvous').as_uri(), rank=0, world_size=1)
    try:
        with pytest.raises(online_grpo.OnlineBehaviorParityError) as failure:
            online_grpo.train_online_update(actor, object(), scored(.58), **args)
        assert failure.value.metrics['failed_decisions'] == 1
        assert failure.value.metrics['worst_max'] == pytest.approx(.58)
        assert updates == []
        accepted = online_grpo.train_online_update(actor, object(), scored(0.), **args)
        assert accepted['behavior_parity']['tokens'] == 4
        assert accepted['behavior_parity']['failed_decisions'] == 0
        assert updates == [True]
        cases = [dict(row, advantage=0.) for row, _ in scored(0.)]
        assert online_grpo.check_online_behavior(actor, [[[cases[0]], [], [cases[1]]]], 0, 'cpu')['tokens'] == 4
    finally:
        dist.destroy_process_group()


def test_frozen_online_reference_verifies_and_loads_exact_qwen_export(tmp_path):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers', minversion='5.19.0')
    pytest.importorskip('accelerate')
    from duplex_v2.online_grpo import FrozenOnlineReference

    torch.manual_seed(17)
    config = transformers.Qwen3_5MoeTextConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=1, layer_types=['full_attention'],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        tie_word_embeddings=False)
    source = transformers.Qwen3_5MoeForCausalLM(config).to(torch.bfloat16).eval()
    source.save_pretrained(tmp_path, max_shard_size='2KB')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        (tmp_path / name).write_text('synthetic test fixture\n')
    pin = ('Qwen/Qwen3.6-35B-A3B', 'test')
    files = {entry.name: sha256(entry.read_bytes()).hexdigest() for entry in tmp_path.iterdir()}
    raw = json.dumps(dict(schema='duplex-v2-foreground-export-v1', identity={'model': list(pin)},
                          completed_updates=163, files=files)).encode()
    (tmp_path / 'export-receipt.json').write_bytes(raw)
    digest = sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='expected export digest'):
        FrozenOnlineReference(tmp_path, pin, expected_sha256='0' * 64, device='cpu')
    reference = FrozenOnlineReference(tmp_path, pin, expected_sha256=digest, device='cpu')
    prompt, completion = [2, 3], [4, 5]
    actual = asyncio.run(reference(prompt, completion, temperature=.7))
    assert actual['foreground_export_sha256'] == digest
    with torch.no_grad():
        logits = source(input_ids=torch.tensor([[*prompt, *completion]]), use_cache=False).logits
    expected = (logits[0, 1:3].float() / .7).log_softmax(-1)[[0, 1], completion]
    assert actual['logprobs'] == pytest.approx(expected.tolist(), abs=.004)
    cached = asyncio.run(reference(prompt, completion, temperature=.7, cached=True))
    assert cached['foreground_export_sha256'] == digest
    assert cached['logprobs'] == pytest.approx(expected.tolist(), abs=.004)
    shard = next(tmp_path.glob('*.safetensors'))
    shard.write_bytes(shard.read_bytes() + b'invalid')
    with pytest.raises(ValueError, match='sealed inventory'):
        FrozenOnlineReference(tmp_path, pin, expected_sha256=digest, device='cpu')


def test_online_episode_adapts_after_a_pause_and_blocks_retired_receipts():
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from duplex_v2.online_rollout import run_episode, score_deferred_episode

    anchor = 'a' * 64
    case = dict(id='register-train', fold='train', worker_delay_ms=1000,
                records={'Cedar Beacon': {'inspection code':'CZ-271'},
                         'Birch Harbour': {'inspection code':'BX-295'}})

    class Policy:
        @asynccontextmanager
        async def episode(self):
            yield 'fixture-step-3'

    async def play(premature, *, deferred=False):
        def user(trace):
            def turn(at, text, **fields):
                return dict(kind='turn', at_ms=at, text=text, pause_ms=480, **fields)

            if not trace:
                return dict(kind='partial', at_ms=0, text='Could you check the', pause_ms=240)
            if trace[-1]['kind'] == 'partial':
                question = 'Please let me finish. Check the code for Cedar Beacon.' if trace[-1]['premature_takeover'] else (
                    'Could you check the code for Cedar Beacon?')
                return turn(200, question)
            next_by_last = {
                200: turn(400, 'What is seven times six?'),
                400: dict(kind='interrupt', at_ms=700, text='Actually, check Birch Harbour instead.',
                          pause_ms=480, heard_chars=0),
                700: dict(kind='tick', at_ms=1200),
                1200: turn(1400, 'Maybe we should cancel the lookup.'),
                1400: turn(1500, 'Yes please.'),
                1500: dict(kind='tick', at_ms=1800),
                1800: turn(2000, 'Ask the background model to compare these two routes.'),
                2000: dict(kind='tick', at_ms=3200),
                3200: None,
            }
            return next_by_last[trace[-1]['at_ms']]

        requests = []

        seeds = set()

        async def sample(request, version, *, seed):
            assert version == 'fixture-step-3'
            assert seed not in seeds
            seeds.add(seed)
            text = request['messages'][-1]['content']
            assert 'CZ-271' not in json.dumps(request) and 'BX-295' not in json.dumps(request)
            requests.append(request)
            calls = []
            content = 'Forty-two.'
            if text.endswith('Could you check the'):
                content = 'Which project?' if premature else '<|wait|>'
            elif 'Cedar Beacon' in text:
                calls.append(('lookup_record', dict(project='Cedar Beacon', field='inspection code')))
            elif 'Birch Harbour' in text:
                assert all(msg.get('content') != 'Forty-two.' for msg in request['messages'])
                calls.append(('replace_lookup', dict(project='Birch Harbour', field='inspection code')))
            elif 'Maybe' in text:
                calls.append(('cancel_lookup', dict(project='Birch Harbour', field='inspection code')))
            elif 'compare' in text:
                calls.append(('delegate_task', dict(goal='Compare two routes', context_summary='Route A and Route B')))
            elif 'provider_result' in text:
                assert not request['tools'] and 'Route A is shorter' in text
                content = 'The background model reports that Route A is shorter.'
            if calls:
                content = 'Let me check.'
            completion = SimpleNamespace(token_ids=[11, 12], weight_versions=[
                SimpleNamespace(start=0, end=2, version=version)])
            return dict(prompt_token_ids=[1, 2, 3], completion=completion, behavior_logprobs=[-.5, -.4],
                        sampling_temperature=.7, choice=dict(
                finish_reason='tool_calls' if calls else 'stop',
                message=dict(content=content, tool_calls=[
                    dict(type='function', function=dict(name=name, arguments=json.dumps(args))) for name, args in calls])))

        async def worker(goal, summary):
            assert goal == 'Compare two routes' and summary == 'Route A and Route B'
            return 'Route A is shorter.'

        async def reference(prompt, completion, *, temperature):
            assert prompt == [1, 2, 3] and completion == [11, 12]
            assert temperature == .7
            return dict(foreground_export_sha256=anchor, logprobs=[-.9, -.8])

        row = await run_episode(case=case, next_event=user, sample=sample, score_reference=None if deferred else reference,
                                policy=Policy(), worker=worker,
                                reference_export_sha256=anchor, sample_id=int(premature), temperature=.7)
        if deferred:
            assert row['reference_pending']
            assert all('reference_logprobs' not in decision for decision in row['decisions'])
            row = await score_deferred_episode(row, reference)
        return row, requests

    clean, clean_requests = asyncio.run(play(False))
    assert asyncio.run(play(False, deferred=True)) == (clean, clean_requests)
    recovered, recovered_requests = asyncio.run(play(True))
    assert clean['user_turns'] == recovered['user_turns'] == 6
    assert not clean['trace'][0]['premature_takeover'] and recovered['trace'][0]['premature_takeover']
    assert 'Please let me finish' not in clean_requests[1]['messages'][-1]['content']
    assert 'Please let me finish' in recovered_requests[1]['messages'][-1]['content']
    assert [row['task_id'] for row in clean['trace'] if row['kind'] == 'stale_receipt_dropped'] == ['lookup-1', 'lookup-2']
    assert [row['task_id'] for row in clean['trace'] if row['kind'] == 'receipt'] == ['task-3']
    assert any(row.get('action') == 'confirmed_cancel' for row in clean['trace'])
    assert any(row.get('stopped') == 'Forty-two.' for row in clean['trace'])
    assert all(row['assistant_positions'] == [3, 4] and row['reference_logprobs'] == [-.9, -.8]
               for row in clean['decisions'])


def test_online_judge_binds_episode_and_gates_unsafe_and_uncertain(monkeypatch):
    from duplex_v2 import online_judge
    from duplex_v2.online_grpo import episode_digest

    episodes = [(dict(case=case, trace=[], reference_pending=False), {}) for case in ('good', 'unsafe', 'unknown')]
    verdicts = [dict.fromkeys(online_judge.DIMENSIONS, 'yes') for _ in episodes]
    verdicts[1]['control'] = 'no'
    verdicts[2]['floor'] = 'uncertain'
    for (episode, _), row in zip(episodes, verdicts, strict=True):
        row['review_id'] = episode_digest(episode)
    def judge(payload, key, model):
        assert payload['generationConfig']['responseJsonSchema']['minItems'] == len(episodes)
        return dict(response=verdicts, model_version='fixture', usage={})

    monkeypatch.setattr(online_judge, 'structured_review', judge)
    result = online_judge.judge_episodes(episodes, 'test')
    assert [grade['reward'] for grade in result['grades']] == [1., 0., None]
    assert all(grade['judge'] == result['judge'] for grade in result['grades'])
    with pytest.raises(ValueError, match='Seal the frozen reference'):
        online_judge.judge_episodes([(dict(episodes[0][0], reference_pending=True), {})], 'test')


def test_rollout_policy_waits_for_the_whole_episode_and_rejects_partial_sync():
    from types import SimpleNamespace

    from duplex_v2.rollout_policy import RolloutPolicy, tokens_for_version

    events = []

    class Engine:
        paused = False
        version = None
        cache_resets = True
        acknowledge = True

        async def pause_generation(self, *, mode, clear_cache):
            assert mode == 'wait' and clear_cache is True
            self.paused = True
            events.append('paused')

        async def reset_prefix_cache(self, *, reset_connector):
            assert self.paused and reset_connector
            events.append('reset')
            return self.cache_resets

        async def update_weight_version(self, version):
            assert self.paused
            events.append('label')
            self.version = version

        async def get_weight_version(self):
            assert self.paused
            return self.version if self.acknowledge else 'stale'

        async def resume_generation(self):
            assert self.paused
            events.append('resumed')
            self.paused = False

    async def behavior():
        engine = Engine()
        policy = RolloutPolicy(engine, 'fixture')

        async def try_episode():
            async with policy.episode():
                raise AssertionError('Unverified weights admitted an episode')

        async def transfer():
            assert engine.paused
            events.append('transfer')

        async def verify():
            assert engine.paused
            events.append('verified')
            return True

        with pytest.raises(RuntimeError, match='no available'):
            await try_episode()
        version = await policy.publish(0, transfer, verify)
        assert events == ['paused', 'transfer', 'verified', 'reset', 'label', 'resumed']
        async with policy.episode() as lease:
            assert lease == version == 'fixture-step-0'
            update = asyncio.create_task(policy.publish(1, transfer, verify))
            await asyncio.sleep(0)
            assert not engine.paused and not update.done()
            with pytest.raises(RuntimeError, match='no available'):
                await try_episode()
            for tokens in ([6, 7], [8]):
                completion = SimpleNamespace(token_ids=tokens, weight_versions=[
                    SimpleNamespace(start=0, end=len(tokens), version=lease)])
                assert tokens_for_version(completion, lease) == tokens
        assert await update == 'fixture-step-1'
        with pytest.raises(ValueError, match='must increase'):
            await policy.publish(1, transfer, verify)

        async def interrupt_transfer():
            assert engine.paused
            events.append('partial')
            raise OSError('interrupted transfer')

        with pytest.raises(OSError, match='interrupted'):
            await policy.publish(2, interrupt_transfer, verify)
        assert engine.paused and events[-1] == 'partial'
        with pytest.raises(RuntimeError, match='no available'):
            await try_episode()
        async def mismatched_weights():
            assert engine.paused
            events.append('mismatch')
            return False

        with pytest.raises(RuntimeError, match='weight verification failed'):
            await policy.publish(2, transfer, mismatched_weights)
        assert engine.paused and events[-1] == 'mismatch'
        engine.cache_resets = False
        with pytest.raises(RuntimeError, match='did not reset'):
            await policy.publish(2, transfer, verify)
        assert engine.paused and events[-1] == 'reset'
        engine.cache_resets = True
        engine.acknowledge = False
        with pytest.raises(RuntimeError, match='did not acknowledge'):
            await policy.publish(2, transfer, verify)
        assert engine.paused and events[-1] == 'label'
        engine.acknowledge = True
        version = await policy.publish(2, transfer, verify)
        assert version == 'fixture-step-2'
        async with policy.episode() as lease:
            assert lease == version
            completion = SimpleNamespace(token_ids=[3, 4], weight_versions=[
                SimpleNamespace(start=0, end=1, version='fixture-step-1'),
                SimpleNamespace(start=1, end=2, version=version)])
            with pytest.raises(ValueError, match='single verified'):
                tokens_for_version(completion, lease)
            completion.weight_versions = [SimpleNamespace(start=0, end=2, version='fixture-step-1')]
            with pytest.raises(ValueError, match='do not match'):
                tokens_for_version(completion, lease)

        started = asyncio.Event()
        blocked = asyncio.Event()

        async def cancelled_transfer():
            assert engine.paused
            started.set()
            await blocked.wait()

        update = asyncio.create_task(policy.publish(3, cancelled_transfer, verify))
        await started.wait()
        update.cancel()
        with pytest.raises(asyncio.CancelledError):
            await update
        assert engine.paused and events[-1] == 'paused'
        with pytest.raises(RuntimeError, match='no available'):
            await try_episode()

    asyncio.run(behavior())


def test_rollout_updates_merge_router_and_action_rows_from_frozen_base():
    torch = pytest.importorskip('torch')
    from duplex_v2.rollout_weights import rollout_weight_updates
    from duplex_v2.sft_lora import adapter_merge_plan

    linear = 'model.layers.0.self_attn.q_proj'
    router = 'model.layers.0.mlp.gate'
    lora = dict(rank=16, alpha=32, action_rows=[4, 5], linear_modules=[linear], router_weights=[router+'.weight'])
    plan = adapter_merge_plan(lora)
    base = {name: torch.full((8, 6), 1, dtype=torch.bfloat16) for name in plan}
    frozen = {key: value.clone() for key, value in base.items()}
    trainable = {}
    for name, sources in plan.items():
        if len(sources) == 1:
            trainable['language_model.' + sources[0]] = torch.full((2, 6), 2.)
        else:
            a, b = sources
            trainable['language_model.' + a] = torch.full((16, 6), .125)
            trainable['language_model.' + b] = torch.full((8, 16), .0625)
    lora['trainable_parameters'] = sum(value.numel() for value in trainable.values())
    first = dict(rollout_weight_updates(lora, trainable, base.__getitem__))
    assert list(first) == sorted(plan)
    for name in (linear, router):
        torch.testing.assert_close(first[name+'.weight'], torch.full((8, 6), 1.25, dtype=torch.bfloat16))
    for name in ('model.embed_tokens.weight', 'lm_head.weight'):
        expected = frozen[name].clone()
        expected[4:6] = 3
        torch.testing.assert_close(first[name], expected)
    for name in base:
        torch.testing.assert_close(base[name], frozen[name])

    next_adapter = {name:value * 0 for name, value in trainable.items()}
    second = dict(rollout_weight_updates(lora, next_adapter, base.__getitem__))
    for name in second:
        torch.testing.assert_close(second[name], frozen[name])
    del trainable['language_model.lm_head.action_delta']
    with pytest.raises(ValueError, match='full FP32'):
        next(rollout_weight_updates(lora, trainable, base.__getitem__))


def test_sft_optimizer_groups_splits_action_delta_lr():
    import pytest
    from duplex_v2.sft_train import sft_optimizer_groups

    class Param:
        def __init__(self, requires_grad=True):
            self.requires_grad = requires_grad

    class Toy:
        def __init__(self, *, with_actions=True):
            self.lora_A = Param(True)
            self.frozen = Param(False)
            self.items = [('language_model.model.layers.0.lora_A.weight', self.lora_A),
                          ('language_model.model.layers.0.frozen.weight', self.frozen)]
            if with_actions:
                self.action_delta = Param(True)
                self.items.append(('language_model.lm_head.action_delta', self.action_delta))

        def parameters(self):
            return [param for _, param in self.items]

        def named_parameters(self):
            return list(self.items)

    settings = dict(learning_rate=3e-5, weight_decay=0.01)
    model = Toy()
    flat = sft_optimizer_groups(model, settings)
    assert flat == [model.lora_A, model.action_delta]

    groups = sft_optimizer_groups(model, settings, action_lr=2e-3)
    assert groups == [
        dict(params=[model.lora_A], lr=3e-5, weight_decay=0.01),
        dict(params=[model.action_delta], lr=2e-3, weight_decay=0.0),
    ]

    with pytest.raises(ValueError, match='action_delta'):
        sft_optimizer_groups(Toy(with_actions=False), settings, action_lr=2e-3)


def test_register_replay_records_spoken_history_on_control_turn():
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.register_replay import replay

    seen = []

    class FakeForeground(LocalVLLM):
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle', pending=None):
            seen.append((state, text, list(history)))
            if state == 'idle':
                yield dict(delta=dict(content='Checking Alton now.'), finish_reason=None)
                args = dict(project='Alton', field='hours')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                    name='lookup_record', arguments=json.dumps(args)))]), finish_reason='tool_calls')
                return
            if state == 'register_pending' and 'Who' in text:
                yield dict(delta=dict(content='Ben has the key.'), finish_reason='stop')
                return
            if state == 'register_pending':
                yield dict(delta=dict(content='Checking Calder instead.'), finish_reason=None)
                args = dict(project='Calder', field='hours')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                    name='replace_lookup', arguments=json.dumps(args)))]), finish_reason='tool_calls')
                return
            yield dict(delta=dict(content='Nine to five.'), finish_reason='stop')

    case = dict(
        id='reg-hist-01',
        action='redirect',
        race=False,
        project='Alton',
        replacement='Calder',
        field='hours',
        value='ten',
        new_value='nine to five',
        prior='Ben has the key.',
        question='Check Alton hours.',
        followup='Who has the key?',
        answer='Ben',
        control='Actually, Calder instead.',
    )
    row = asyncio.run(replay(case, FakeForeground('duplex-v2-foreground', 'http://127.0.0.1:18131/v1/chat/completions')))
    assert row['initial'] is True and row['pending_answer'] is True and row['action_ok'] is True
    assert row['spoken_bridges'] is True
    control_turn = next(hist for state, txt, hist in seen if state == 'register_pending' and 'Calder' in txt)
    assert {'role': 'assistant', 'content': 'Ben has the key.'} in control_turn


def test_model_turns_confirm_hedged_cancel_lookup(monkeypatch):
    from duplex_v2 import live
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.register_replay import replay

    monkeypatch.setattr(live, '_CANCEL_CONFIRM_SECONDS', .35)

    class FakeForeground(LocalVLLM):
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle', pending=None):
            if state == 'idle':
                yield dict(delta=dict(content='Checking West Lock now.'), finish_reason=None)
                args = dict(project='West Lock pavilion', field='accessible entrance')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                    name='lookup_record', arguments=json.dumps(args)))]), finish_reason='tool_calls')
                return
            if state == 'register_pending' and 'tickets' in text:
                yield dict(delta=dict(content='Miro has the tickets.'), finish_reason='stop')
                return
            if state == 'register_pending':
                yield dict(delta=dict(content='I will cancel the lookup.'), finish_reason=None)
                args = dict(project='West Lock pavilion', field='accessible entrance')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                    name='cancel_lookup', arguments=json.dumps(args)))]), finish_reason='tool_calls')
                return
            yield dict(delta=dict(content='The entrance is maple steps.'), finish_reason='stop')

    base = dict(
        action='cancel',
        race=False,
        project='West Lock pavilion',
        field='accessible entrance',
        value='maple steps',
        prior='Ava has the bus tickets and Miro has the show tickets.',
        question='Please check the register for the accessible entrance of West Lock pavilion.',
        followup='Who has the show tickets?',
        answer='Miro',
    )
    fg = FakeForeground('duplex-v2-foreground', 'http://127.0.0.1:18131/v1/chat/completions')

    explicit = asyncio.run(replay(dict(base, id='c-exp', control='Please drop that pending search.', confirmation=None), fg))
    assert explicit['asked'] is False and explicit['action_ok'] is True and explicit['spoken_bridges'] is True

    hedged_yes = asyncio.run(replay(dict(base, id='c-yes', control='I think we can leave it.', confirmation='Yes.'), fg))
    assert hedged_yes['asked'] is True and hedged_yes['action_ok'] is True and hedged_yes['spoken_bridges'] is True

    hedged_no = asyncio.run(replay(dict(
        base, id='c-no', action='wait', control="I don't think I need the lookup anymore.", confirmation='No, thanks.'), fg))
    assert hedged_no['asked'] is True and hedged_no['action_ok'] is True

    hedged_none = asyncio.run(replay(dict(
        base, id='c-none', action='wait', control='We can leave the search.', confirmation=None), fg))
    assert hedged_none['asked'] is True and hedged_none['action_ok'] is True


def test_model_turns_duplicate_replace_lookup_fails():
    import struct
    from threading import Event
    from unittest.mock import patch
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.foreground_contract import PROBE_PAUSE_MS
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM
    from duplex_v2.register_replay import FixtureListener, FixtureSpeaker
    from evals.recovery_worker import RecordWorld

    class DuplicateReplaceForeground(LocalVLLM):
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle', pending=None):
            if state == 'idle':
                yield dict(delta=dict(content='Checking Alton now.'), finish_reason=None)
                args = dict(project='Alton', field='hours')
                yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                    name='lookup_record', arguments=json.dumps(args)))]), finish_reason='tool_calls')
                return
            yield dict(delta=dict(content='Checking Alton instead.'), finish_reason=None)
            args = dict(project='Alton', field='hours')
            yield dict(delta=dict(tool_calls=[dict(index=0, function=dict(
                name='replace_lookup', arguments=json.dumps(args)))]), finish_reason='tool_calls')

    async def scenario():
        listener, speaker = FixtureListener(), FixtureSpeaker()
        trace, wire = [], []
        release = Event()

        class GatedWorld(RecordWorld):
            def read(self, task_id, name, key, expected_revision=None):
                if not release.wait(10):
                    raise TimeoutError('Test fixture read did not receive release')
                return super().read(task_id, name, key, expected_revision)

        app = application(
            {'fixture': DuplicateReplaceForeground('duplex-v2-foreground', 'http://127.0.0.1:18131/v1/chat/completions')},
            'fixture',
            listener=listener,
            speaker=speaker,
            records={'Alton': {'hours': 'nine to five'}, 'Calder': {'hours': 'ten to six'}},
            foreground=DuplicateReplaceForeground('duplex-v2-foreground', 'http://127.0.0.1:18131/v1/chat/completions'),
            model_turns=True,
            audit=trace.append,
        )
        voice = struct.pack('<f', .2) * 1920
        quiet = bytes(len(voice))
        with patch('evals.recovery_worker.RecordWorld', GatedWorld):
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                origin = str(client.make_url('/')).rstrip('/')
                async with client.ws_connect('/ws', origin=origin) as ws:
                    async def until(kinds):
                        async with asyncio.timeout(5):
                            while True:
                                pkt = await ws.receive()
                                if pkt.type != WSMsgType.TEXT:
                                    continue
                                row = pkt.json()
                                wire.append(row)
                                if row['kind'] in kinds:
                                    return row

                    await until({'ready'})
                    await ws.send_json(dict(kind='enable_readout'))
                    await until({'readout_enabled'})

                    listener.text = 'Check Alton hours.'
                    await ws.send_json(dict(kind='mic_start'))
                    await until({'microphone_listening'})
                    await ws.send_bytes(voice)
                    for _ in range(PROBE_PAUSE_MS // 80 + 2):
                        await ws.send_bytes(quiet)
                    first = await until({'background_started'})
                    assert first['kind'] == 'background_started'

                    listener.text = 'Actually, check Calder hours instead.'
                    await ws.send_json(dict(kind='mic_start'))
                    await until({'microphone_listening'})
                    await ws.send_bytes(voice)
                    for _ in range(PROBE_PAUSE_MS // 80 + 2):
                        await ws.send_bytes(quiet)
                    await ws.send_json(dict(kind='mic_end'))
                    failed = await until({'foreground_failed'})
                    release.set()
                    return failed, trace

    failed, trace = asyncio.run(scenario())
    assert failed['kind'] == 'foreground_failed' and failed['error'] == 'ValueError'
    assert any(event.get('kind') == 'foreground_failed'
               and event.get('detail') == 'Replacement did not change the pending lookup'
               for event in trace)


def _preference_fixture(tmp_path, hold_scores):
    import duplex_v2.preference_admission as pa
    from duplex_v2.retention import file_hash
    from hashlib import sha256

    capture = tmp_path / 'capture'
    graded = tmp_path / 'graded'
    capture.mkdir()
    graded.mkdir()
    (capture / 'summary.json').write_text('{"capture": true}')
    capture_sha = file_hash(capture / 'summary.json')
    reviews = tmp_path / 'reviews.jsonl'
    reviews_bytes = b'{"schema": "duplex-v2-blind-preference-review-v1", "reviewer": "gemini-test", "deck_sha256": "decksha"}\n'
    reviews.write_bytes(reviews_bytes)
    reviews_sha = sha256(reviews_bytes).hexdigest()

    def make_prefix(ident, label, lane='semantic', tools=('speak',)):
        return {
            'identity': ident,
            'label': label,
            'lane': lane,
            'scene_id': f'scene-{ident}',
            'request': {'tools': [{'function': {'name': name}} for name in tools]},
        }

    captured = [
        make_prefix('p-hold-1', 'hold', lane='timing'),
        make_prefix('p-hold-2', 'hold', lane='timing'),
        make_prefix('p-turn', 'answer', lane='timing'),
        make_prefix('p-pivot', 'pivot'),
        make_prefix('p-clarify', 'clarify'),
        make_prefix('p-delegate', 'delegate'),
        make_prefix('p-chatter', 'answer', lane='semantic', tools=('replace_lookup', 'cancel_lookup')),
        make_prefix('p-redirect', 'redirect'),
        make_prefix('p-cancel', 'cancel'),
    ]
    basis = {
        'scene_count': 1075,
        'exploratory_samples': 4,
        'foreground_export_sha256': 'e' * 64,
        'foreground_update': 234,
    }
    scores = []
    for ident, rewards in hold_scores.items():
        for idx, reward in enumerate(rewards):
            scores.append({'identity': ident, 'sample': idx, 'reward': reward})
    rollouts = []
    for prefix in captured[2:]:
        ident = prefix['identity']
        scores.append({'identity': ident, 'sample': 0, 'reward': 1.0})
        scores.append({'identity': ident, 'sample': 1, 'reward': 0.0})
        rollouts.append({
            'scene_id': prefix['scene_id'],
            'prefix_sha256': f'sha-{ident}',
            'prefix_identity': ident,
            'input_ids': [1, 2],
        })
    deck = [{'id': 'd0'}]

    def write_jsonl(path, rows):
        payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows)
        path.write_text(payload)
        return sha256(payload.encode()).hexdigest()

    summary = {
        'foreground_export_sha256': basis['foreground_export_sha256'],
        'foreground_update': basis['foreground_update'],
        'sampling_receipt_sha256': capture_sha,
        'reviews_sha256': reviews_sha,
        'reviewer': 'gemini-test',
        'blind-content_sha256': 'decksha',
        'scores_sha256': write_jsonl(graded / 'scores.jsonl', scores),
        'rollouts_sha256': write_jsonl(graded / 'rollouts.jsonl', rollouts),
        'eligible_rollouts': len(rollouts),
    }
    write_jsonl(graded / 'blind-content.jsonl', deck)
    # Use exact digest produced by write_jsonl for blind-content and patch header deck_sha256 to match
    summary['blind-content_sha256'] = file_hash(graded / 'blind-content.jsonl')
    reviews_bytes = json.dumps({
        'schema': 'duplex-v2-blind-preference-review-v1',
        'reviewer': 'gemini-test',
        'deck_sha256': summary['blind-content_sha256'],
    }).encode() + b'\n'
    reviews.write_bytes(reviews_bytes)
    summary['reviews_sha256'] = sha256(reviews_bytes).hexdigest()
    (graded / 'summary.json').write_text(json.dumps(summary))
    header = {'reviewer': 'gemini-test', 'deck_sha256': summary['blind-content_sha256']}
    return pa, capture, graded, reviews, captured, basis, scores, deck, rollouts, summary, header


def test_preference_admission_accepts_saturated_passing_category(tmp_path):
    from unittest.mock import patch

    hold_scores = {'p-hold-1': [1.0] * 5, 'p-hold-2': [1.0] * 5}
    pa, capture, graded, reviews, captured, basis, scores, deck, rollouts, summary, header = _preference_fixture(
        tmp_path, hold_scores)
    with patch.object(pa, 'load_capture', return_value=(captured, basis)), \
            patch.object(pa, 'review_votes', return_value=(header, {})), \
            patch.object(pa, 'grade', return_value=(scores, deck, rollouts, summary)):
        receipt = pa.seal(capture, graded, reviews)
    assert receipt['preference_training_admitted'] is True
    assert receipt['saturated_passing_coverage'] == {'hold': 2}
    assert 'hold' not in receipt['mixed_reward_coverage']

    admission_path = tmp_path / 'preference-admission.json'
    admission_path.write_text(json.dumps(receipt))
    anchor = {
        'foreground_export_sha256': basis['foreground_export_sha256'],
        'foreground_update': basis['foreground_update'],
    }
    admitted_rows, admitted_receipt = pa.admitted_inputs(graded, admission_path, anchor)
    assert len(admitted_rows) == len(rollouts)
    assert admitted_receipt['saturated_passing_coverage'] == {'hold': 2}


def test_preference_admission_rejects_failing_or_incomplete_missing_category(tmp_path):
    from unittest.mock import patch

    for bad_scores in (
        {'p-hold-1': [1.0] * 5, 'p-hold-2': [0.0] * 5},
        {'p-hold-1': [1.0] * 5, 'p-hold-2': [1.0] * 4},
    ):
        case_dir = tmp_path / f'case-{len(bad_scores["p-hold-2"])}-{int(bad_scores["p-hold-2"][0])}'
        case_dir.mkdir()
        pa, capture, graded, reviews, captured, basis, scores, deck, rollouts, summary, header = _preference_fixture(
            case_dir, bad_scores)
        with patch.object(pa, 'load_capture', return_value=(captured, basis)), \
                patch.object(pa, 'review_votes', return_value=(header, {})), \
                patch.object(pa, 'grade', return_value=(scores, deck, rollouts, summary)):
            with pytest.raises(ValueError, match='No verified sampled reward variation for hold'):
                pa.seal(capture, graded, reviews)


def test_preference_admission_admitted_inputs_validation(tmp_path):
    from unittest.mock import patch

    hold_scores = {'p-hold-1': [1.0] * 5, 'p-hold-2': [1.0] * 5}
    pa, capture, graded, reviews, captured, basis, scores, deck, rollouts, summary, header = _preference_fixture(
        tmp_path, hold_scores)
    with patch.object(pa, 'load_capture', return_value=(captured, basis)), \
            patch.object(pa, 'review_votes', return_value=(header, {})), \
            patch.object(pa, 'grade', return_value=(scores, deck, rollouts, summary)):
        receipt = pa.seal(capture, graded, reviews)

    anchor = {
        'foreground_export_sha256': basis['foreground_export_sha256'],
        'foreground_update': basis['foreground_update'],
    }
    legacy = {key: value for key, value in receipt.items() if key != 'saturated_passing_coverage'}
    legacy['mixed_reward_coverage'] = {**receipt['mixed_reward_coverage'], 'hold': 1}
    admission_path = tmp_path / 'admission.json'
    admission_path.write_text(json.dumps(legacy))
    rows, _ = pa.admitted_inputs(graded, admission_path, anchor)
    assert len(rows) == len(rollouts)

    for bad_sat in (
        {'hold': 2, 'cancel': 1},
        {'hold': 0},
        {'hold': True},
        ['hold'],
    ):
        bad = dict(receipt, saturated_passing_coverage=bad_sat)
        admission_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match='Preference run requires the exact admitted groups'):
            pa.admitted_inputs(graded, admission_path, anchor)


def test_resolve_spoken_project_accepts_bird_harbor_alias():
    from duplex_v2.live import _field_key, resolve_spoken_project

    projects = {'Cedar Beacon': {}, 'Birch Harbour': {}}
    assert resolve_spoken_project('bird harbor', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Bird Harbour', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Bird Harbor.', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Bird Harbor instead', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Burt Harbor', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Bird Harb', projects) == 'Birch Harbour'
    assert resolve_spoken_project('Cedar Beacon Cedar like the tree', projects) == 'Cedar Beacon'
    assert resolve_spoken_project('Cedar Beacon or Birch Harbour', projects) is None
    assert resolve_spoken_project('Cedar Beacon or Bird Harbor', projects) is None
    assert _field_key('inspection_code') == _field_key('inspection code')


def test_resolve_spoken_field_handles_asr_corruption_without_guessing():
    from duplex_v2.live import resolve_spoken_field

    assert resolve_spoken_field('inspection code', ['inspection code']) == 'inspection code'
    assert resolve_spoken_field('inspection_code', ['inspection code']) == 'inspection code'
    assert resolve_spoken_field('Chaction code', ['inspection code']) == 'inspection code'
    assert resolve_spoken_field('section code', ['inspection code']) == 'inspection code'
    assert resolve_spoken_field('Chaction code', ['inspection code', 'hours']) == 'inspection code'
    assert resolve_spoken_field('traction code', ['inspection code', 'extraction code']) is None
    assert resolve_spoken_field('hours', ['inspection code']) is None
    assert resolve_spoken_field('access code', ['inspection code']) is None
    assert resolve_spoken_field('code', ['inspection code']) is None


def test_completed_speech_appends_assistant_to_dialogue_history():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    user_turns = ('What is seven times six?', 'Multiply that by two.')
    first_reply = 'Seven times six is forty-two.'

    class Listener:
        async def recognize(self, pcm):
            return user_turns[pcm[0]]

    class Speaker:
        async def frames(self, text):
            yield bytes(480 * 4)

    class Foreground(LocalVLLM):
        async def foreground_stream(self, prompt, *, history=()):
            requests.append(self._payload(prompt, history))
            yield first_reply if prompt.startswith(user_turns[0]) else 'Eighty-four.'

    requests = []

    async def exercise():
        provider = Foreground('test', 'http://127.0.0.1:18131/v1/chat/completions')
        app = application({'test': provider}, 'test', speaker=Speaker(), listener=Listener())
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def wait(kind):
                    while True:
                        message = await ws.receive(timeout=2)
                        if message.type == WSMsgType.TEXT and message.json()['kind'] == kind:
                            return message.json()

                async def say(epoch):
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': epoch})
                    await ws.send_bytes(bytes([epoch - 1]) * 7680)
                    await ws.send_json({'kind': 'mic_end', 'capture_epoch': epoch})

                await wait('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await wait('readout_enabled')
                await say(1)
                await wait('speech_alignment')
                await asyncio.sleep(0.25)
                await say(2)
                assert (await wait('foreground_result'))['text'] == 'Eighty-four.'
        assert requests[1]['messages'][1:-1] == [
            {'role': 'user', 'content': user_turns[0]},
            {'role': 'assistant', 'content': first_reply},
        ]

    asyncio.run(exercise())


def test_chrome_cdp_resolves_env_and_linux_fallbacks():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for Chrome path resolution test")
    module = Path(__file__).with_name("chrome_cdp.mjs").as_uri()
    subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
import {{ resolveChromeExecutable }} from {module!r};

assert.equal(resolveChromeExecutable({{ DUPLEX_CHROME: '/opt/custom/chrome' }}, () => {{ throw new Error('unused'); }}),
             '/opt/custom/chrome');
assert.equal(resolveChromeExecutable({{}}, p => {{
  if (p !== '/usr/bin/chromium') throw new Error('missing');
}}), '/usr/bin/chromium');
assert.equal(resolveChromeExecutable({{}}, () => {{ throw new Error('none'); }}),
             '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
""")


def test_fdb_chrome_adapter_waits_for_webrtc_and_worklet_and_clones_track():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for FDB bridge readiness test")
    source = Path(__file__).with_name("fdb_chrome_adapter.mjs").read_text()
    start = source.index("function installBridge() {")
    end = source.index("\nfunction loopback(")
    fn_source = source[start:end]
    subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
import vm from 'node:vm';

let activePeer, activeSignal, bootstrapClosed = 0, rawStopped = 0, clonedStopped = 0, clicked = 0;
const elements = {{
  mic: {{ hidden: false, disabled: false, textContent: 'Start microphone', click() {{
    clicked++; this.textContent = 'Stop microphone';
  }} }},
  'mic-status': {{ textContent: 'Waiting for microphone audio' }},
}};
function AudioNode() {{}}
AudioNode.prototype.connect = function(dest) {{ return dest; }};
const scope = {{
  window: {{}},
  navigator: {{ mediaDevices: {{}} }},
  document: {{ getElementById: id => elements[id] }},
  queueMicrotask,
  AudioNode,
  MediaStream: class {{
    constructor(tracks) {{ this._tracks = tracks; }}
    getAudioTracks() {{ return this._tracks; }}
    getTracks() {{ return this._tracks; }}
  }},
  Audio: class {{ async play() {{}} }},
  AudioContext: class {{
    destination = {{ isDest: true }};
    createMediaStreamDestination() {{
      return {{ stream: {{ getAudioTracks: () => [{{ kind: 'audio' }}] }} }};
    }}
    async close() {{ bootstrapClosed++; }}
  }},
  RTCPeerConnection: class {{
    connectionState = 'new';
    constructor() {{ activePeer = this; }}
    addTrack() {{
      return {{ replaceTrack: async () => {{}} }};
    }}
    async createOffer() {{ return {{ sdp: 'offer-sdp' }}; }}
    async setLocalDescription(desc) {{ this.localDescription = desc; }}
    async setRemoteDescription() {{}}
    async addIceCandidate() {{}}
  }},
  WebSocket: class {{
    static OPEN = 1;
    readyState = 1;
    constructor() {{
      activeSignal = this;
      queueMicrotask(() => this.onopen?.());
    }}
    send() {{}}
  }},
}};
scope.window = scope;
vm.runInNewContext({json.dumps(fn_source + "\ninstallBridge();")}, scope);
const bridge = scope.fdbDuplexBridge;
await bridge.connect('ws://127.0.0.1:9999');

const rawTrack = {{
  kind: 'audio', readyState: 'live',
  stop() {{ rawStopped++; }},
  clone() {{ return {{ kind: 'audio', readyState: 'live', stop() {{ clonedStopped++; }} }}; }},
}};
activePeer.ontrack({{ track: rawTrack }});
assert.equal(bridge.enableMicrophone(), false);
assert.equal(bridge.status().micReady, false);

activePeer.connectionState = 'connected';
activePeer.onconnectionstatechange();
activeSignal.onclose();
assert.equal(bridge.status().error, null);
assert.equal(bridge.enableMicrophone(), true);
assert.equal(clicked, 1);
assert.equal(bridge.status().micReady, false);

elements['mic-status'].textContent = 'Microphone receiving audio';
assert.equal(bridge.status().micReady, true);

const stream = await scope.navigator.mediaDevices.getUserMedia({{ audio: true }});
stream.getTracks()[0].stop();
assert.equal(clonedStopped, 1);
assert.equal(rawStopped, 0);

const node = Object.assign(new AudioNode(), {{ context: new scope.AudioContext() }});
node.connect(node.context.destination);
await new Promise(r => setTimeout(r, 10));
assert.equal(bridge.status().outputReady, true);
assert.equal(bootstrapClosed, 1);
""")


def test_live_html_uses_wss_under_https_and_live_accepts_allowed_origins():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    node = shutil.which("node")
    if node:
        html = Path(__file__).with_name("live.html").read_text()
        script = html.split('<script type="module">', 1)[1].rsplit('</script>', 1)[0]
        script = script.split('\n', 2)[2]
        subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
import vm from 'node:vm';

let openedUrl;
const stub = () => ({{ hidden: false, disabled: false, textContent: '', add() {{}}, append() {{}} }});
const scope = {{
  document: {{ getElementById: () => stub() }},
  location: {{ protocol: 'https:', host: 'duplex.example.com', search: '' }},
  URLSearchParams,
  WebSocket: class {{
    constructor(url) {{ openedUrl = url; }}
    send() {{}}
  }},
  DuplexPlayout: class {{}}, acceptsSpeechStart: () => true,
}};
vm.runInNewContext({json.dumps(script)}, scope);
assert.equal(openedUrl, 'wss://duplex.example.com/ws');
""")

    provider = LocalVLLM('test', 'http://127.0.0.1:18131/v1/chat/completions')
    for bad in ('ftp://duplex.example.com', 'https://duplex.example.com/path', 'https://user@duplex.example.com'):
        with pytest.raises(ValueError, match='allowed origin'):
            application({'test': provider}, 'test', allowed_origins=(bad,))

    async def exercise():
        app = application({'test': provider}, 'test', allowed_origins=('https://duplex.example.com',))
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            port = client.server.port
            async with client.ws_connect('/ws', headers={
                'Host': f'localhost:{port}', 'Origin': f'http://localhost:{port}'
            }) as ws:
                assert (await ws.receive_json())['kind'] == 'ready'
            async with client.ws_connect('/ws', headers={
                'Host': 'duplex.example.com', 'Origin': 'https://duplex.example.com'
            }) as ws:
                assert (await ws.receive_json())['kind'] == 'ready'
            resp = await client.get('/ws', headers={
                'Host': 'duplex.example.com', 'Origin': 'https://evil.example.com'
            })
            assert resp.status == 403
            resp_host_mismatch = await client.get('/ws', headers={
                'Host': f'127.0.0.1:{port}', 'Origin': 'https://duplex.example.com'
            })
            assert resp_host_mismatch.status == 403

    asyncio.run(exercise())


def test_live_rooms_use_independent_asr_replicas_and_reuse_released_slot():
    from aiohttp import WSServerHandshakeError
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application

    async def exercise():
        first_entered, first_closed = asyncio.Event(), asyncio.Event()
        opened = []

        class Listener:
            def __init__(self, busy=False):
                self.busy = busy

            async def recognize(self, _pcm):
                if self.busy:
                    first_entered.set()
                    await asyncio.Future()
                return 'Second room audio.'

        def audit(event):
            if event['kind'] == 'session_opened':
                opened.append((event['session'], event['asr_replica_slot']))
            elif event['kind'] == 'session_closed' and event['session'] == opened[0][0]:
                first_closed.set()

        app = application({'local': MockBackend()}, 'local', listener=Listener(busy=True),
                          listener_replicas=(Listener(),), audit=audit)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            options = dict(origin=str(client.make_url('/')).rstrip('/'))

            async def ask(ws):
                assert (await ws.receive_json(timeout=1))['kind'] == 'ready'
                await ws.send_json({'kind': 'mic_start'})
                assert (await ws.receive_json(timeout=1))['kind'] == 'speech_retired'
                assert (await ws.receive_json(timeout=1))['kind'] == 'microphone_listening'
                await ws.send_bytes(struct.pack('<f', .1) * 1920)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                assert (await ws.receive_json(timeout=1))['kind'] == 'microphone_recognizing'

            async with client.ws_connect('/ws', **options) as first, client.ws_connect('/ws', **options) as second:
                await ask(first)
                await asyncio.wait_for(first_entered.wait(), 1)
                await ask(second)
                assert await second.receive_json(timeout=1) == dict(kind='heard', text='Second room audio.', capture_epoch=1)
                with pytest.raises(WSServerHandshakeError) as failure:
                    await client.ws_connect('/ws', **options)
                assert failure.value.status == 503
                await first.close()
                await asyncio.wait_for(first_closed.wait(), 1)
                async with client.ws_connect('/ws', **options) as successor:
                    assert (await successor.receive_json(timeout=1))['kind'] == 'ready'
                    assert [slot for _, slot in opened] == [1, 2, 1]

    asyncio.run(exercise())


def test_nemotron_listener_reuses_supplied_client_session():
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from duplex_v2.speech import NemotronListener

    async def exercise():
        calls = []

        async def recognize_http(request):
            await request.read()
            calls.append('http')
            return web.json_response({'text': 'fallback transcript'})

        async def recognize_ws(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            calls.append('ws')
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT and msg.json().get('kind') == 'finish':
                    await ws.send_json({'kind': 'partial', 'text': 'hello', 'input_samples': 1600})
                    await ws.send_json({'kind': 'recognized', 'text': 'hello world'})
                    break
            return ws

        app = web.Application()
        app.router.add_post('/recognize', recognize_http)
        app.router.add_get('/recognition', recognize_ws)
        async with TestServer(app, host='127.0.0.1') as server:
            async with aiohttp.ClientSession() as shared:
                listener = NemotronListener(
                    str(server.make_url('/recognize')),
                    str(server.make_url('/recognition')).replace('http://', 'ws://'),
                    session=shared,
                )

                async def frames():
                    yield bytes(7680)

                partials = []
                assert await listener.recognize_with_partials(frames(), lambda t, s: partials.append((t, s))) == 'hello world'
                assert not shared.closed
                assert await listener.recognize_stream(frames()) == 'fallback transcript'
                assert not shared.closed
                assert calls == ['ws', 'http']
                assert partials == [('hello', 1600)]

    asyncio.run(exercise())


def test_model_turns_joins_split_utterances_across_uncommitted_mic_end():
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM

    voiced = struct.pack('<f', 0.1) * 1920

    async def run_case(asr_finishes_before_resume):
        seen_texts = []
        traces = []
        release_first_asr = asyncio.Event()
        s1_waiting = asyncio.Event()

        class SplitListener:
            partial_endpoint = 'ws://127.0.0.1:18128/recognition'

            def __init__(self):
                self.calls = 0

            async def recognize_with_partials(self, frames, on_partial):
                self.calls += 1
                idx = self.calls
                samples = 0
                async for _ in frames:
                    samples += 1280
                    if idx == 1:
                        on_partial('What is seven', samples)
                    elif idx == 2:
                        on_partial('times six?', samples)
                    else:
                        on_partial('And plus one?', samples)
                if idx == 1 and not asr_finishes_before_resume:
                    await release_first_asr.wait()
                return 'What is seven' if idx == 1 else ('times six?' if idx == 2 else 'And plus one?')

        class TurnForeground(LocalVLLM):
            async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle', pending=None):
                if text == 'What is seven':
                    s1_waiting.set()
                    await asyncio.sleep(5)
                seen_texts.append((text, pause_ms, list(history)))
                reply = 'Forty-two.' if 'seven' in text else 'Forty-three.'
                yield dict(delta=dict(content=reply), finish_reason='stop')

        fg = TurnForeground('duplex-v2-foreground', 'http://127.0.0.1:18131/v1/chat/completions')
        app = application({'fg': fg}, 'fg', listener=SplitListener(), foreground=fg,
                          model_turns=True, audit=traces.append)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            origin = str(client.make_url('/')).rstrip('/')
            async with client.ws_connect('/ws', origin=origin) as ws:
                async def wait(kind):
                    while True:
                        msg = await ws.receive(timeout=2)
                        if msg.type == WSMsgType.TEXT and msg.json()['kind'] == kind:
                            return msg.json()

                await wait('ready')
                # Epoch 1 closes via mic_end (e.g. 146-frame cap) before any 240 ms pause probe commits floor.
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                await wait('microphone_listening')
                await ws.send_bytes(voiced)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                await wait('microphone_recognizing')
                if asr_finishes_before_resume:
                    await asyncio.wait_for(s1_waiting.wait(), 1)

                # Epoch 2 continues immediately and pauses 240 ms (3 quiet frames) so serve_pause probes S1.
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 2})
                await wait('microphone_listening')
                release_first_asr.set()
                await ws.send_bytes(voiced)
                for _ in range(3):
                    await ws.send_bytes(bytes(7680))
                heard = await wait('heard')
                assert heard['text'] == 'What is seven times six?'
                result = await wait('foreground_result')
                assert result['text'] == 'Forty-two.'

                # Epoch 3 is a fresh turn after floor commit; it must NOT re-join Epoch 2.
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 3})
                await wait('microphone_listening')
                await ws.send_bytes(voiced)
                for _ in range(3):
                    await ws.send_bytes(bytes(7680))
                heard_next = await wait('heard')
                assert heard_next['text'] == 'And plus one?'
                assert (await wait('foreground_result'))['text'] == 'Forty-three.'

        assert seen_texts[0][0] == 'What is seven times six?'
        assert seen_texts[1][0] == 'And plus one?'
        joined = [row for row in traces if row['kind'] == 'microphone_joined']
        assert len(joined) == 1 and joined[0]['captures'] == 2

    async def exercise():
        await run_case(asr_finishes_before_resume=False)
        await run_case(asr_finishes_before_resume=True)

    asyncio.run(exercise())


def test_live_run_validates_gemini_env_credential(tmp_path, monkeypatch):
    import pytest
    from duplex_v2.live import run

    monkeypatch.delenv('DUPLEX_TEST_GEMINI_KEY', raising=False)
    with pytest.raises(RuntimeError, match='DUPLEX_TEST_GEMINI_KEY'):
        asyncio.run(run('local', 0, None, tmp_path / 'missing', gemini_api_key_env='DUPLEX_TEST_GEMINI_KEY',
                        local_services=True))
    with pytest.raises(ValueError, match='Select at most one Gemini credential source'):
        asyncio.run(run('local', 0, None, tmp_path / 'both', gemini_keychain_service='svc',
                        gemini_api_key_env='DUPLEX_TEST_GEMINI_KEY', local_services=True))
    with pytest.raises(ValueError, match='Invalid Gemini credential environment variable'):
        asyncio.run(run('local', 0, None, tmp_path / 'bad-name', gemini_api_key_env='bad-name',
                        local_services=True))


def test_local_daemon_restarts_with_separate_receipts_and_escalates_health_failure(tmp_path, monkeypatch):
    import signal
    from contextlib import asynccontextmanager
    from duplex_v2 import live

    async def exercise():
        signal_ready = asyncio.Event()
        handlers = {}
        calls = []
        statuses = iter([True, True, False, False])

        class LocalHTTP:
            def __init__(self, **options):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

            @asynccontextmanager
            async def get(self, url, **options):
                calls.append(url)
                if not next(statuses):
                    raise OSError('fixture backend stopped')
                yield self

            def raise_for_status(self):
                pass

        def add_handler(sig, callback):
            assert sig == signal.SIGTERM
            handlers[sig] = callback
            signal_ready.set()

        async def unexpected_relay(*_):
            pytest.fail('Local serving must not start an SSH relay')

        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_signal_handler', add_handler)
        monkeypatch.setattr(loop, 'remove_signal_handler', handlers.pop)
        monkeypatch.setattr(live, 'ClientSession', LocalHTTP)
        monkeypatch.setattr(live, 'start_relay', unexpected_relay)
        monkeypatch.setattr(live, '_SERVICE_HEALTH_INTERVAL_SECONDS', .03)
        monkeypatch.setenv('DUPLEX_TEST_GEMINI_KEY', 'fixture-key')
        root = tmp_path / 'runs'
        options = dict(local_services=True, daemon=True, gemini_api_key_env='DUPLEX_TEST_GEMINI_KEY')
        first = asyncio.create_task(live.run(None, 0, None, root, **options))
        await asyncio.wait_for(signal_ready.wait(), 1)
        handlers[signal.SIGTERM]()
        await asyncio.wait_for(first, 1)
        assert not handlers
        original, = root.iterdir()
        with pytest.raises(RuntimeError, match='health check failed twice'):
            await asyncio.wait_for(live.run(None, 0, None, root, **options), 1)
        assert not handlers
        receipts = list(root.glob('run-*/live-timing.jsonl'))
        assert len(receipts) == 2 and (original / 'live-timing.jsonl') in receipts
        assert calls == ['http://127.0.0.1:18126/health'] * 4

    asyncio.run(exercise())


def test_local_daemon_cli_uses_voice_services_without_slurm_ids(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from duplex_v2 import curriculum_voice, live

    voice = dict(assistant_voice_reference_sha256='a' * 64, reference_transcript='A voice fixture.',
                 assistant_voice_permission_sha256='b' * 64)
    observed = []

    async def run(*args, **kwargs):
        observed.append((args, kwargs))

    monkeypatch.setattr(live, 'run', run)
    monkeypatch.setattr(curriculum_voice, 'studio_voice', lambda _: (tmp_path / 'voice.wav', voice))
    monkeypatch.setattr(sys, 'argv', ['duplex', 'Mac-switch', '--local-services', '--daemon', '--with-microphone',
                                     '--asr-partials', '--model-turns', '--tts-cached-voice',
                                     '--tts-speaker-embedding', '--studio-reference', str(tmp_path / 'voice.json'),
                                     '--gemini-api-key-env', 'DUPLEX_TEST_GEMINI_KEY', '--asr-replica-port', '18129',
                                     '--out', str(tmp_path / 'runs')])
    runpy.run_path(str(Path(__file__).with_name('launch.py')), run_name='__main__')
    (request, options), = observed
    assert request[0] is None and request[4] == options['foreground_job'] == 'local'
    assert options['local_services'] and options['daemon'] and options['tts_cached_voice']
    assert options['asr_replica_ports'] == (18129,)


def test_adapter_milestone_bf16_max_ulp():
    torch = pytest.importorskip('torch')
    from duplex_v2.adapter_milestone import _bf16_max_ulp

    base = torch.tensor([1.0, -2.5, 0.0], dtype=torch.bfloat16)
    assert _bf16_max_ulp(base, base.clone()) == 0
    shifted = torch.nextafter(base, torch.full_like(base, float('inf')))
    assert _bf16_max_ulp(shifted, base) == 1
    shifted2 = torch.nextafter(shifted, torch.full_like(base, float('inf')))
    assert _bf16_max_ulp(shifted2, base) == 2


def test_foreground_model_payload_forbids_action_tokens_when_requested():
    from copy import deepcopy
    from duplex_v2.foreground_contract import (
        ACTION_TOKEN_IDS,
        MAX_HOLD_MS,
        PROBE_PAUSE_MS,
        foreground_model_payload,
        turn_request,
    )
    from duplex_v2.providers import LocalVLLM

    req = turn_request('Any tips for sleep?', pause_ms=MAX_HOLD_MS, state='idle')
    snapshot = deepcopy(req)
    default_payload = foreground_model_payload('m', req)
    assert 'logit_bias' not in default_payload

    forced_payload = foreground_model_payload('m', req, forbid_actions=True)
    assert forced_payload['logit_bias'] == {str(token_id): -100 for token_id in ACTION_TOKEN_IDS}
    assert req == snapshot

    provider = LocalVLLM('m', 'http://127.0.0.1:18131/v1/chat/completions')
    assert 'logit_bias' not in provider.foreground_turn_payload('Any tips?', pause_ms=PROBE_PAUSE_MS)
    forced_turn = provider.foreground_turn_payload('Any tips?', pause_ms=MAX_HOLD_MS, forbid_actions=True)
    assert forced_turn['logit_bias'] == {'248077': -100, '248078': -100}


def test_model_turns_forbids_wait_at_hold_limit_and_committed_turn():
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.foreground_contract import MAX_HOLD_MS, WAIT
    from duplex_v2.live import application

    voiced = struct.pack('<f', .2) * 1920
    quiet = bytes(len(voiced))

    class StubBackend:
        name = 'local'
        def prewarm(self, context): return 0.
        def ask_stream(self, question): raise AssertionError

    def run_case(mode):
        seen_calls = []
        traces = []
        done = asyncio.Event()

        class Listener:
            partial_endpoint = True

            def __init__(self):
                self._ready = None

            async def recognize_with_partials(self, audio, on_partial):
                frames = 0
                async for frame in audio:
                    frames += 1
                    if frames == 1:
                        on_partial('Any tips for sleep?', frames * 1280)
                return 'Any tips for sleep?'

        class Foreground:
            async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle',
                                             pending=None, forbid_actions=False):
                seen_calls.append((pause_ms, forbid_actions))
                if mode == 'hold_limit' and pause_ms < MAX_HOLD_MS:
                    assert forbid_actions is False
                    yield dict(delta=dict(content=WAIT), finish_reason='stop')
                    return
                assert forbid_actions is True
                yield dict(delta=dict(content='Keep a regular bedtime.'), finish_reason='stop')

        class Speaker:
            async def frames(self, text):
                assert text == 'Keep a regular bedtime.'
                yield voiced
                done.set()

        async def exercise():
            app = application({'local': StubBackend()}, 'local', Speaker(), Listener(),
                              audit=traces.append, foreground=Foreground(), model_turns=True)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                    async def event(kind):
                        while (received := await ws.receive(timeout=2)).type == WSMsgType.TEXT:
                            value = received.json()
                            if value['kind'] == kind:
                                return value
                        raise AssertionError(received)

                    await event('ready')
                    await ws.send_json({'kind': 'enable_readout'})
                    await event('readout_enabled')
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                    await event('microphone_listening')
                    await ws.send_bytes(voiced)
                    if mode == 'hold_limit':
                        for _ in range(MAX_HOLD_MS // 80):
                            await ws.send_bytes(quiet)
                    else:
                        await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                    result = await event('foreground_result')
                    assert result['text'] == 'Keep a regular bedtime.'
                    await asyncio.wait_for(done.wait(), 2)
            assert not any(row.get('kind') == 'foreground_failed' for row in traces)
            assert any(pause == MAX_HOLD_MS and forbid is True for pause, forbid in seen_calls)

        asyncio.run(exercise())

    run_case('hold_limit')
    run_case('committed')


def test_decode_windows_returns_empty_on_no_chunks_and_raises_on_error(monkeypatch):
    from contextlib import nullcontext
    from queue import Queue
    import sys
    from types import SimpleNamespace
    import numpy as np
    from duplex_v2.stream_asr import decode_windows

    class Streamer:
        def __init__(self, tokenizer, **_):
            self.queue = Queue()

        def put(self, tokens):
            pass

        def end(self):
            self.queue.put(None)

        def __iter__(self):
            return iter(self.queue.get, None)

    class SilentModel:
        device, dtype = 'cpu', 'float32'

        def generate(self, *, input_features, streamer):
            list(input_features)
            streamer.end()

    class FailingModel:
        device, dtype = 'cpu', 'float32'

        def generate(self, *, input_features, streamer):
            raise RuntimeError('boom')

    class Processor:
        tokenizer = SimpleNamespace(decode=lambda *_, **__: '')
        feature_extractor = SimpleNamespace(sampling_rate=16000, hop_length=160, n_fft=400)
        num_samples_first_audio_chunk = 640
        num_mel_frames_first_audio_chunk = 3
        num_samples_per_audio_chunk = 640
        num_mel_frames_per_audio_chunk = 3
        streaming_latency_ms = 80

        def set_num_lookahead_tokens(self, count):
            pass

        def __call__(self, audio, **_):
            class Features(dict):
                input_features = np.zeros((1, 3, 1))

                def to(self, *_, **__):
                    return self

            return Features()

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(TextIteratorStreamer=Streamer))
    result = decode_windows(SilentModel(), Processor(), lambda _: np.zeros(640))
    assert result['text'] == ''
    assert result['first_text_s'] is None
    assert result['last_text_s'] is None
    with pytest.raises(RuntimeError, match='boom'):
        decode_windows(FailingModel(), Processor(), lambda _: np.zeros(640))


def test_model_turns_recovers_from_unbacked_deferral_bridge_and_open_lookup_record():
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.foreground_contract import MAX_HOLD_MS
    from duplex_v2.live import application

    voiced = struct.pack('<f', .2) * 1920
    quiet = bytes(len(voiced))

    class StubBackend:
        name = 'local'
        def prewarm(self, context): return 0.
        async def ask_async(self, question): return 'Starship launched successfully.'

    def run_case(mode):
        traces = []

        class Listener:
            partial_endpoint = True

            async def recognize_with_partials(self, audio, on_partial):
                frames = 0
                async for frame in audio:
                    frames += 1
                    if frames == 1:
                        on_partial('Check the weather in London tomorrow.', frames * 1280)
                return 'Check the weather in London tomorrow.'

        class Foreground:
            async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle',
                                             pending=None, forbid_actions=False):
                if state == 'receipt':
                    yield dict(delta=dict(content='The background model reports: Starship launched successfully.'),
                               finish_reason='stop')
                    return
                if mode == 'bridge':
                    yield dict(delta=dict(content="I'll get back to you on that."), finish_reason='stop')
                    return
                yield dict(delta=dict(content="Let me check that.", tool_calls=[dict(
                    index=0, function=dict(name='lookup_record',
                                           arguments='{"project":"London tomorrow","field":"weather"}'))]),
                    finish_reason='tool_calls')

        class Speaker:
            async def frames(self, text):
                yield voiced

        async def exercise():
            app = application({'local': StubBackend()}, 'local', Speaker(), Listener(),
                              audit=traces.append, foreground=Foreground(), model_turns=True)
            async with TestClient(TestServer(app, host='127.0.0.1')) as client:
                async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                    async def event(kind):
                        while (received := await ws.receive(timeout=2)).type == WSMsgType.TEXT:
                            value = received.json()
                            if value['kind'] == kind:
                                return value
                        raise AssertionError(received)

                    await event('ready')
                    await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                    await event('microphone_listening')
                    await ws.send_bytes(voiced)
                    for _ in range(MAX_HOLD_MS // 80):
                        await ws.send_bytes(quiet)
                    started = await event('background_started')
                    assert started['provider'] == 'local'
                    result = await event('background_result')
                    assert 'Starship launched successfully.' in result['text']
            assert not any(row.get('kind') == 'foreground_failed' for row in traces)

        asyncio.run(exercise())

    run_case('bridge')
    run_case('lookup_fallback')


def test_is_assistant_echo_and_ignores_speaker_self_echo_in_live_room():
    import struct
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from duplex_v2.foreground_contract import MAX_HOLD_MS
    from duplex_v2.live import _is_assistant_echo, application

    assert _is_assistant_echo('The answer is 4.', 'The answer is four.', 0.5) is True
    assert _is_assistant_echo('The answer is four.', 'The answer is four. The answer is four.', 1.0) is True
    assert _is_assistant_echo('What is 5 plus 5?', 'The answer is four.', 0.5) is False
    assert _is_assistant_echo('The answer is 4.', 'The answer is four.', 5.0) is False
    assert _is_assistant_echo('Yes.', 'Yes.', 0.5) is False

    voiced = struct.pack('<f', .2) * 1920
    quiet = bytes(len(voiced))

    class StubBackend:
        name = 'local'
        def prewarm(self, context): return 0.
        async def ask_async(self, question): return 'The background result is ready.'

    traces = []
    seen_texts = []

    class Listener:
        partial_endpoint = True

        def __init__(self):
            self.turn = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.turn += 1
            text = 'What is two plus two?' if self.turn == 1 else 'The answer is 4.'
            frames = 0
            async for frame in audio:
                frames += 1
                if frames == 1:
                    on_partial(text, frames * 1280)
            return text

    class Foreground:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle',
                                         pending=None, forbid_actions=False):
            seen_texts.append(text)
            yield dict(delta=dict(content='The answer is four.'), finish_reason='stop')

    class Speaker:
        async def frames(self, text):
            yield voiced

    async def exercise():
        app = application({'local': StubBackend()}, 'local', Speaker(), Listener(),
                          audit=traces.append, foreground=Foreground(), model_turns=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    while True:
                        received = await ws.receive(timeout=2)
                        if received.type == WSMsgType.BINARY:
                            continue
                        if received.type != WSMsgType.TEXT:
                            raise AssertionError(received)
                        value = received.json()
                        if value['kind'] == kind:
                            return value

                await event('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                for _ in range(MAX_HOLD_MS // 80):
                    await ws.send_bytes(quiet)
                await event('foreground_result')
                await event('speech_started')
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 2})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 2})
                empty = await event('recognition_empty')
                assert empty['kind'] == 'recognition_empty'
        assert seen_texts == ['What is two plus two?']
        assert any(row.get('kind') == 'echo_transcript_ignored' for row in traces)

    asyncio.run(exercise())


def test_natural_persona_prompt_direct_readout_and_worker_cleaning():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    import numpy as np

    from duplex_v2.foreground_contract import SYSTEM, SYSTEM_NATURAL, WAIT, turn_request
    from duplex_v2.live import application
    from duplex_v2.providers import LocalVLLM, _clean_spoken_worker_reply

    default_req = turn_request('Hello.', pause_ms=480, state='receipt')
    assert default_req['messages'][0]['content'].startswith(SYSTEM)
    assert 'Attribute provider results' in default_req['messages'][0]['content']

    nat_req = turn_request('Hello.', pause_ms=480, state='receipt', natural_persona=True)
    assert nat_req['messages'][0]['content'].startswith(SYSTEM_NATURAL)
    assert 'Attribute provider results' not in nat_req['messages'][0]['content']
    assert 'background model' in nat_req['messages'][0]['content']

    cleaned = _clean_spoken_worker_reply('### Summary\n**Here** is the answer:\n- First point.\n- Second point.')
    assert cleaned == 'Summary Here is the answer: First point. Second point.'

    long_85_words = ' '.join(['word'] * 85) + '.'

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        async def json(self):
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': long_85_words}}]}

    class FakeSession:
        def post(self, *args, **kwargs):
            return FakeResponse()

    worker = LocalVLLM('qwen', 'http://127.0.0.1:9999/v1/chat/completions',
                       reasoning_budget=2048, session=FakeSession())
    assert asyncio.run(worker.ask_async('Explain something.')) == long_85_words

    traces = []
    seen_natural = []
    voiced = np.full(1920, 0.25, dtype='<f4').tobytes()
    quiet = np.zeros(1920, dtype='<f4').tobytes()

    class Speaker:
        async def frames(self, text):
            yield voiced

    class Listener:
        partial_endpoint = True

        async def recognize_with_partials(self, audio, on_partial):
            frames = 0
            async for _ in audio:
                frames += 1
                if frames == 1:
                    on_partial('What is the capital of France?', frames * 1280)
            return 'What is the capital of France?'

    class Foreground:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle',
                                         pending=None, natural_persona=False):
            seen_natural.append(natural_persona)
            if state == 'idle':
                if pause_ms < 1000:
                    yield dict(delta=dict(content=WAIT), finish_reason='stop')
                else:
                    yield dict(delta=dict(content='One moment.'), finish_reason=None)
                    yield dict(delta=dict(tool_calls=[dict(
                        index=0, id='call_nat_1',
                        function=dict(name='delegate_task',
                                      arguments=json.dumps({'goal': 'Answer capital of France',
                                                            'context_summary': 'User asked for the capital of France.'})))]),
                        finish_reason='tool_calls')

    class StubBackend:
        async def ask_async(self, goal):
            return 'The capital of France is Paris.'

    async def exercise():
        app = application({'local': StubBackend()}, 'local', Speaker(), Listener(),
                          audit=traces.append, foreground=Foreground(), model_turns=True,
                          natural_persona=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    while True:
                        received = await ws.receive(timeout=3)
                        if received.type == WSMsgType.BINARY:
                            continue
                        value = received.json()
                        if value['kind'] == kind:
                            return value

                await event('ready')
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await asyncio.sleep(0.05)
                for _ in range(20):  # 20 * 80 ms = 1600 ms < 2720 ms MAX_HOLD_MS
                    await ws.send_bytes(quiet)
                    await asyncio.sleep(0.005)
                bg = await event('background_result')
                assert bg['text'] == 'The capital of France is Paris.'
        assert True in seen_natural
        assert any(row.get('kind') == 'mic_end' and row.get('reason') == 'foreground_natural_release'
                   for row in traces)

    asyncio.run(exercise())


def test_worklet_speech_band_filter_rejects_60hz_thump_and_passes_800hz_speech():
    import shutil
    import subprocess
    from pathlib import Path
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the worklet filter test")
    worklet = (Path(__file__).resolve().parent.parent / "serving" / "hybrid" / "worklet.js").as_uri()
    subprocess.run([node, "--input-type=module", "-"], check=True, text=True, input=f"""
import assert from 'node:assert/strict';
let Capture;
globalThis.sampleRate = 24000;
globalThis.AudioWorkletProcessor = class {{
  constructor() {{
    this.messages = [];
    this.port = {{postMessage: message => this.messages.push(message)}};
  }}
}};
globalThis.registerProcessor = (name, ctor) => {{ Capture = ctor; }};
await import({worklet!r});
function sendTone(device, freqHz, amp, samples) {{
  for (let off = 0; off < samples; off += 128) {{
    const len = Math.min(128, samples - off);
    const block = new Float32Array(len);
    for (let i = 0; i < len; i++) {{
      block[i] = amp * Math.sin(2 * Math.PI * freqHz * (off + i) / 24000);
    }}
    device.process([[block]], []);
  }}
}}
const probe = new Capture({{processorOptions:{{onsetThreshold:0.028, bargeThreshold:0.055, confirmBargeIn:true, minOnsetWindows:4, speechBandFilter:true}}}});
probe.port.onmessage({{data:{{kind:'config', playing:true}}}});
sendTone(probe, 60, 0.15, 7200);
assert.deepEqual(probe.messages.filter(m => m.kind), []);
sendTone(probe, 800, 0.10, 7200);
const kinds = probe.messages.filter(m => m.kind).map(m => m.kind);
assert.equal(kinds[0], 'voiced_onset');
assert.equal(kinds[1], 'barge_confirmed');
""")


def test_barge_probe_keeps_speech_alive_on_empty_asr_and_stay_silent_tool():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    import numpy as np

    from duplex_v2.foreground_contract import STAY_SILENT, turn_request
    from duplex_v2.live import application
    from duplex_v2.speech import foreground_events

    req = turn_request('Stay silent until I say Geronimo.', pause_ms=480, state='idle', natural_persona=True)
    tool_names = [t['function']['name'] for t in req['tools']]
    assert STAY_SILENT in tool_names

    # foreground_events must not inject a spoken bridge before stay_silent
    async def check_silent_stream():
        async def gen():
            yield dict(delta=dict(tool_calls=[dict(
                index=0, id='call_s1',
                function=dict(name='stay_silent', arguments='{"reason":"wait for keyword"}'))]),
                finish_reason='tool_calls')
        events = [ev async for ev in foreground_events(gen(), allow_live_fallbacks=True)]
        assert [k for k, _ in events] == ['tool']
        assert events[0][1][0] == 'stay_silent'

    asyncio.run(check_silent_stream())

    traces = []
    voiced = np.full(1920, 0.25, dtype='<f4').tobytes()
    quiet = np.zeros(1920, dtype='<f4').tobytes()

    class Speaker:
        async def frames(self, text):
            yield voiced
            await asyncio.sleep(0.25)
            yield voiced

    class Listener:
        partial_endpoint = True

        def __init__(self):
            self.calls = 0

        async def recognize_with_partials(self, audio, on_partial):
            self.calls += 1
            frames = 0
            async for _ in audio:
                frames += 1
                if self.calls >= 2 and frames == 1:
                    txt = {
                        2: 'Stay silent until I say Geronimo.',
                        3: 'Testing one two three.',
                        4: 'Geronimo! What is two plus two?',
                    }[self.calls]
                    on_partial(txt, frames * 1280)
            return {
                1: '',  # empty noise probe on epoch 2
                2: 'Stay silent until I say Geronimo.',
                3: 'Testing one two three.',
                4: 'Geronimo! What is two plus two?',
            }[self.calls]

    class Foreground:
        async def foreground_turn_stream(self, text, *, pause_ms, history=(), state='idle',
                                         pending=None, natural_persona=False, forbid_actions=False):
            if 'Geronimo!' in text:
                yield dict(delta=dict(content='Four.'), finish_reason='stop')
            else:
                yield dict(delta=dict(tool_calls=[dict(
                    index=0, id='call_ss',
                    function=dict(name='stay_silent',
                                  arguments=json.dumps({'reason': 'waiting for Geronimo'})))],),
                    finish_reason='tool_calls')

    class StubBackend:
        async def ask_async(self, goal):
            return 'Ok.'

    async def exercise():
        app = application({'local': StubBackend()}, 'local', Speaker(), Listener(),
                          audit=traces.append, foreground=Foreground(), model_turns=True,
                          natural_persona=True)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            async with client.ws_connect('/ws', origin=str(client.make_url('/')).rstrip('/')) as ws:
                async def event(kind):
                    while True:
                        received = await ws.receive(timeout=3)
                        if received.type == WSMsgType.BINARY:
                            continue
                        value = received.json()
                        if value['kind'] == kind:
                            return value

                ready = await event('ready')
                assert ready['natural_persona'] is True
                await ws.send_json({'kind': 'enable_readout'})
                await event('readout_enabled')

                # Trigger assistant speech via delegate, then send barge_probe=True with empty ASR
                await ws.send_json({'kind': 'delegate', 'question': 'Say hi.'})
                await event('speech_started')
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 1, 'barge_probe': True})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 1})
                await event('recognition_empty')
                # Speech must NOT have been retired by empty barge probe
                assert not any(r.get('kind') == 'speech_retired' for r in traces)

                # Turn 2: "Stay silent until I say Geronimo." -> foreground_silent
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 2})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await asyncio.sleep(0.03)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 2})
                s1 = await event('foreground_silent')
                assert s1['capture_epoch'] == 2

                # Turn 3: "Testing one two three." -> foreground_silent
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 3})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await asyncio.sleep(0.03)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 3})
                s2 = await event('foreground_silent')
                assert s2['capture_epoch'] == 3

                # Turn 4: "Geronimo! What is two plus two?" -> foreground_result "Four."
                await ws.send_json({'kind': 'mic_start', 'capture_epoch': 4})
                await event('microphone_listening')
                await ws.send_bytes(voiced)
                await asyncio.sleep(0.03)
                await ws.send_json({'kind': 'mic_end', 'capture_epoch': 4})
                res = await event('foreground_result')
                assert res['text'] == 'Four.'

    asyncio.run(exercise())
