"""Compare frozen native engines on the same continuously paced PCM."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace


RATE = 24_000
FRAME = 1_920
PERIOD = FRAME / RATE
LEVEL = .01  # -40 dBFS RMS. This marks signal activity, not speech recognition.


def compare_timeline(source, output, elapsed, completed):
    import numpy as np

    def active(pcm):
        return np.sqrt(np.mean(pcm.reshape(-1, FRAME) ** 2, axis=1)) >= LEVEL

    user, assistant = active(source), active(output)
    speech = np.flatnonzero(user)
    if not len(speech):
        raise ValueError("Expected a voiced native replay fixture")
    last = int(speech[-1]) + 1
    response = np.flatnonzero(assistant[last:])
    on_grid = int(response[0]) if len(response) else None
    return dict(
        user_release_frame=last,
        assistant_active_before_release_ms=int(assistant[:last].sum()) * 80,
        simultaneous_signal_ms=int((user & assistant).sum()) * 80,
        first_post_release_signal_ms=on_grid * 80 if on_grid is not None else None,
        first_post_release_signal_compute_ms=round((completed[last + on_grid] - last * PERIOD) * 1000, 3)
        if on_grid is not None else None,
        step_ms_median=round(median(elapsed), 3),
        step_ms_p95=round(float(np.percentile(elapsed, 95)), 3),
        steps_over_80_ms=sum(value > 80 for value in elapsed),
    )


def context_checkpoint(arm, export_dir, plan, native, training, voice_sha, sha):
    if arm == 'released':
        path = Path(native['project_root']) / training['checkpoint']
        expected = training['checkpoint_sha256']
    else:
        path = export_dir / 'model.pt'
        report = json.loads((export_dir / 'summary.json').read_text())
        steps = 500 * training['epochs'] // (training['accumulation'] * training['world'])
        if (report['context_commit'] != native['context_commit'] or report['optimizer_updates'] != steps
                or report['voice_sha256'] != voice_sha or report['plan_sha256'] != plan
                or report['dtype'] != 'bfloat16'):
            raise ValueError('Expected a completed clean Gate B inference export for this replay')
        expected = report['model_sha256']
    if sha(path) != expected:
        raise ValueError('Full Context Spanning checkpoint digest differs')
    return path, expected


def context_engine(checkpoint, native):
    import torch
    from training.personaplex.matched_generation import construct_engine
    from evals.context_native_layout import install
    from evals.context_execution import snapshot
    if __package__:
        from .gate_b_train import implementation, model_state
    else:
        from gate_b_train import implementation, model_state

    commit = implementation(native)
    from contextspan.model import engine as module, weights

    def load(checkpoint, device='cuda', cpu_offload=False):
        if cpu_offload:
            raise ValueError('Both full-weight arms use the same GPU execution')
        lm = model_state(Path(checkpoint), weights.loaders._lm_kwargs)
        lm = lm.to(device=device, dtype=torch.bfloat16).requires_grad_(False).eval()
        return lm, weights.load_mimi(device), weights.load_tokenizer()

    engine = construct_engine(module, load, checkpoint=str(checkpoint), device='cuda', temp=.8, temp_text=.7)
    if engine.lm.dep_q != 16 or engine.frame_size != FRAME or engine.frame_rate != 12.5:
        raise ValueError('Unchanged full native geometry required')
    install(engine)
    return engine, dict(source_commit=commit, strict_load=True, all_weights_frozen=True, execution=snapshot(engine.lm))


class ReplayTokens:
    """Observe decoded token order without injecting an action or changing its timing."""

    def __init__(self, engine):
        self.engine = engine
        self.tokens = []

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def step(self, frame):
        result = self.engine.step(frame)
        self.tokens.append(result['text_token'])
        return result


def connected_receipt_observation(engine, fixture, tokens, observed):
    if __package__:
        from .gate_b_compare import receipt_matches, verified_deliveries
    else:
        from gate_b_compare import receipt_matches, verified_deliveries

    _, delivered = verified_deliveries(observed)
    first = min((frame for frame, _ in delivered), default=None)
    boundary = first - 1 if first is not None else len(tokens)
    if not 0 <= boundary <= len(tokens):
        raise ValueError('Connected delivery is outside the native output clock')
    return dict(expected_fixture_receipt=any(receipt_matches(receipt, fixture) for _, receipt in delivered),
                first_verified_receipt_frame=first,
                decoded_before_verified_receipt=engine.decode_text(tokens[:boundary]),
                decoded_after_verified_receipt=engine.decode_text(tokens[boundary:]) if first is not None else None)


async def connected_cases(engine, cases, clips, asr, voice, persona, seed_all, output, sha):
    import numpy as np
    import soundfile as sf
    from evals.native_grounded_lookup_comparison import recognizer
    from evals.native_grounded_lookup_replay import replay
    from evals.native_register_holdout_worker import run as worker

    transcribe = recognizer(asr)
    first_prompt = np.frombuffer(clips[cases[0]['id']], dtype='<i2').astype(np.float32) / 32768
    transcribe(first_prompt, RATE)
    rows = []
    for case in cases:
        seed_all(42)
        engine.reset()
        engine.set_persona(persona, voice)
        identity = case['id']
        pcm = np.frombuffer(clips[identity], dtype='<i2').astype(np.float32) / 32768
        fixture = case['fixture']
        records = {fixture['project']: {fixture['field']: fixture['value']}} if fixture else {}
        clock = ReplayTokens(engine)
        playback, observed = await replay(clock, pcm, transcribe, worker, records, response_seconds=16)
        receipt = connected_receipt_observation(engine, fixture, clock.tokens, observed)
        path = output / f'{identity}.wav'
        sf.write(path, playback, RATE, subtype='FLOAT')
        rows.append(dict(id=identity, route=case['route'], prompt_pcm_sha=hashlib.sha256(clips[identity]).hexdigest(),
                         audio_sha=sha(path), **receipt, **observed))
        print(f'connected {len(rows)}/{len(cases)} {identity}', flush=True)
    return rows


def run(archive, output, arm, config, capture_probe=False, *,
        native=None, training=None, plan=None, trained=None, grounded_asr=None, probe_data=None):
    """Run frozen inputs with no forced dispatch or playback gate."""
    import numpy as np
    import soundfile as sf
    import torch
    import evals
    if __package__:
        from .gate_b_probe import observer
    else:
        from gate_b_probe import observer

    capsule = archive / 'eval-v4-resume326'
    evals.__path__ = [str(capsule / 'evals'), *evals.__path__]
    from evals.context_execution import math_attention
    from evals.native_register_holdout_replay import inputs
    from training.personaplex.expanded_capture import BASE, INSTRUCTIONS, PP, REFERENCE_SHA, VENDOR, WEIGHTS, sha
    from training.personaplex.expanded_evaluation import make_engine

    if (os.environ.get('SLURM_JOB_ACCOUNT') != 'brics.u6ada'
            or not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1):
        raise ValueError('Expected one assigned Isambard GPU')
    audio_path = archive / 'holdout-v4'
    audit = capsule / 'audit.json'
    historical = arm in ('base', 'step343')
    if historical:
        selection_path = capsule / 'job-8725502/request-selection.json'
        if sha(selection_path) != config['selection_sha']:
            raise ValueError('Step 343 selection receipt changed')
        selection = json.loads(selection_path.read_text())['selection']
        if selection['step'] != 343 or selection['checkpoint_sha256'] != config['checkpoint_sha']:
            raise ValueError('Expected the exact request-loss step 343')
    if probe_data is None:
        if sha(audio_path / 'inputs.json') != config['inputs_sha']:
            raise ValueError('V4 input roster changed')
        cases, clips, _ = inputs(audio_path, audit, config['audit_sha'])
        audit_sha = config['audit_sha']
    else:
        if historical or grounded_asr is not None or not capture_probe:
            raise ValueError('Probe collection requires a frozen full-weight arm without a worker')
        from duplex_v2.competence import eligible_read_point
        cases, clips, probe_proof = probe_data
        audit_sha = probe_proof['input_audit_sha256']
    ref = BASE / 'native-expanded1072-phase-v1/capture/shard-00'
    ref_meta = json.loads((ref / 'capture.json').read_text())
    if (ref_meta['reference_source_sha256'] != REFERENCE_SHA or ref_meta['instructions'] != INSTRUCTIONS
            or sha(ref / 'voice.pt') != ref_meta['voice_sha256']):
        raise ValueError('British voice reference changed')
    voice = torch.load(ref / 'voice.pt', weights_only=True, map_location='cpu')['codes']
    output.mkdir(exist_ok=False)
    driver = subprocess.check_output([sys.executable, '-B', '-m', 'evals.cuda_linker_path',
                                      '--out', str(output / 'driver')], text=True).strip()
    os.environ.update(CS_BASE_DIR=str(PP), CS_WEIGHTS_DIR=str(WEIGHTS), CS_VOICES_DIR=str(WEIGHTS / 'voices'),
                      HF_HUB_OFFLINE='1', TRITON_LIBCUDA_PATH=driver)
    sys.path.insert(0, str(VENDOR))
    from contextspan.model.engine import seed_all

    # Match the pinned inference/comparison settings of the archive for both arms.
    math_attention()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    seed_all(42)
    if historical:
        engine = make_engine(SimpleNamespace(capacity='baseline' if arm == 'base' else 'step343'), selection)
        checkpoint_sha = None if arm == 'base' else config['checkpoint_sha']
        proof = engine.expanded_inference_proof
    else:
        checkpoint, checkpoint_sha = context_checkpoint(arm, trained, plan, native, training, ref_meta['voice_sha256'], sha)
        engine, proof = context_engine(checkpoint, native)
    if grounded_asr is not None and grounded_asr.name != config['asr_revision']:
        raise ValueError('Use the pinned offline speech model for the connected native replay')
    rows, features = [], {}
    with torch.inference_mode():
        engine.reset()
        engine.set_persona(INSTRUCTIONS, voice)
        for _ in range(3):
            engine.step(np.zeros(FRAME, dtype=np.float32))
        torch.cuda.synchronize()
        if grounded_asr is not None:
            rows = asyncio.run(connected_cases(engine, cases, clips, grounded_asr, voice, INSTRUCTIONS,
                                               seed_all, output, sha))
        for case in cases if grounded_asr is None else ():
            ident = case['id']
            src = np.frombuffer(clips[ident], dtype='<i2').astype(np.float32) / 32768
            response_seconds = 6 if probe_data is None else 8
            audio = np.pad(src, (0, (-len(src)) % FRAME + response_seconds * RATE))
            out = np.zeros_like(audio)
            seed_all(42)
            engine.reset()
            engine.set_persona(INSTRUCTIONS, voice)
            tokens, ret_frames, elapsed, completed = [], [], [], []
            release_frame = None
            if capture_probe:
                voiced = np.flatnonzero(np.sqrt(np.mean(audio.reshape(-1, FRAME) ** 2, axis=1)) >= LEVEL)
                if not len(voiced):
                    raise ValueError('Expected a voiced native replay fixture')
                release_frame = int(voiced[-1]) + 1
                if probe_data is not None:
                    release_frame = max(release_frame, (case['last_word_sample'] + FRAME - 1) // FRAME)
            onset_result = {}
            clock = monotonic()
            with observer(engine, release_frame, capture_probe) as readout:
                for index, start in enumerate(range(0, len(audio), FRAME)):
                    if probe_data is None:
                        sleep(max(0., clock + index * PERIOD - monotonic()))
                    before = monotonic()
                    if readout is not None:
                        readout.input_frame = index
                    frame = engine.step(audio[start:start + FRAME].copy())
                    pcm = frame['agent_pcm']
                    if pcm is not None:
                        if pcm.shape != (FRAME,) or not np.isfinite(pcm).all():
                            raise ValueError('Invalid native PCM frame')
                        out[start:start + FRAME] = pcm
                    arrived = monotonic()
                    elapsed.append((arrived - before) * 1000)
                    completed.append(arrived - clock)
                    tokens.append(frame['text_token'])
                    if frame['is_ret']:
                        ret_frames.append(index)
                    if readout is not None:
                        readout.observe_token(frame['text_token'])
                if readout is not None:
                    onset_result = readout.result()
                    if readout.feature is not None and probe_data is None:
                        features[ident] = readout.feature
            wave = output / f'{ident}.wav'
            sf.write(wave, np.column_stack((audio, out)), RATE, subtype='FLOAT')
            row = dict(id=ident, route=case['route'], native_ret_frames=ret_frames,
                       text_tokens_decoded=engine.decode_text(tokens), audio_sha=sha(wave),
                       prompt_pcm_sha=hashlib.sha256(clips[ident]).hexdigest())
            if probe_data is None:
                row.update(compare_timeline(audio, out, elapsed, completed))
            else:
                active = np.flatnonzero(np.sqrt(np.mean(out.reshape(-1, FRAME) ** 2, axis=1)) >= LEVEL)
                first_signal = int(active[0]) if len(active) else None
                eligible = eligible_read_point(onset_result, release_frame, first_signal, ret_frames)
                row.update(fold=case['fold'], group=case['group'], user_release_frame=release_frame,
                           first_assistant_signal_frame=first_signal, eligible_read_point=eligible)
                if eligible:
                    features[ident] = readout.feature
            if capture_probe:
                row['probe_onset'] = onset_result
            rows.append(row)
            print(f'{arm} {len(rows)}/{len(cases)} {ident}', flush=True)
    result = dict(arm=arm, job=os.environ['SLURM_JOB_ID'], input_audit_sha=audit_sha,
                  checkpoint_sha=checkpoint_sha,
                  voice_sha=ref_meta['voice_sha256'], optimizer_updates=0, forced_dispatch=False,
                  backend_connected=grounded_asr is not None, engine=proof, rows=rows)
    if grounded_asr is not None:
        result.update(external_api_calls=0, backend='scoped_local_register', asr_revision=grounded_asr.name,
                      physical_audio_scored=False, spoken_receipt_correctness_scored=False)
    if probe_data is not None:
        path = output / 'probe-features.pt'
        torch.save(dict(case_roster_sha=probe_proof['cases_sha256'], checkpoint_sha=checkpoint_sha,
                        input_audit_sha=audit_sha, features=features), path)
        result['probe'] = dict(**probe_proof, captured=len(features), sha256=sha(path),
                               timing_interpretable_as_uninstrumented=False, answer_correctness_scored=False,
                               paced=False, training_admitted=False)
    elif capture_probe:
        path = output / 'probe-heldout.pt'
        torch.save(dict(fold='heldout', arm=arm, input_roster_sha=config['inputs_sha'], features=features), path)
        result['probe'] = dict(fold='heldout', fit_allowed=False, captured=len(features),
                               sha256=sha(path), timing_interpretable_as_uninstrumented=False)
    with (output / 'result.json').open('x') as report:
        json.dump(result, report, indent=2)
        report.write('\n')
