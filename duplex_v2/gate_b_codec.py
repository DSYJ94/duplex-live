"""Compile audited Gate B scenes with the published Context Spanning layout."""
from collections import Counter
from hashlib import sha256
import json
import subprocess
import sys

if __package__:
    from .gate_b_audio import NATIVE_FRAME, native_pcm, write_rows
else:
    from gate_b_audio import NATIVE_FRAME, native_pcm, write_rows


def receipt_schedule(row, segments, text_codes=None, text_pad=3):
    from evals.recovery_worker import lookup_receipts

    by_turn = {piece['turn']: piece for piece in segments}
    pending, delivered = {}, {}
    requests, spans = [], []
    user_end = 0
    for turn in row['events']:
        if turn['role'] == 'user':
            user_end = by_turn[turn['turn']]['end_sample']
        action = turn.get('action')
        if action in ('delegate', 'redirect'):
            call = turn['call']
            task = call['task_id']
            if task in pending or task in delivered:
                raise ValueError('Repeated native request identity')
            expected_tool = 'lookup_record' if action == 'delegate' else 'replace_lookup'
            if call['tool'] != expected_tool:
                raise ValueError('Native request action does not match its record operation')
            # The word interleaver may lead the acoustic acknowledgement by a frame.
            first = (user_end + NATIVE_FRAME - 1) // NATIVE_FRAME
            if requests:
                first = max(first, requests[-1] + 1)
            last = by_turn[turn['turn']]['start_sample'] // NATIVE_FRAME - 1
            request = next((frame for frame in range(last, first - 1, -1)
                            if text_codes is None or text_codes[frame] == text_pad), None)
            if request is None:
                raise ValueError(f'Native request needs an unused frame after the user turn in {row["id"]}')
            requests.append(request)
            pending[task] = call
        if action == 'readout':
            task = turn['task_id']
            expected = delivered.pop(task, None)
            if expected != turn['revision']:
                raise ValueError('Readout lacks an earlier verified receipt for this revision')

        if turn['role'] != 'tool':
            continue
        receipt = turn['receipt']
        task, operation = receipt['task_id'], receipt['tool']
        call = pending.pop(task, None)
        if not call or call['revision'] != receipt['revision']:
            raise ValueError('Tool receipt is stale or lacks a matching request')
        if operation == 'cancel_lookup' and receipt.get('cancelled') is True:
            reference = 'The pending lookup has been cancelled.'
        else:
            if operation != call['tool']:
                raise ValueError('Receipt operation differs from its request')
            if operation == 'replace_lookup':
                cancellation = receipt['cancellation']
                targets = cancellation['receipts']
                if (cancellation.get('cancelled') is not True
                        or sorted(item['task_id'] for item in targets) != sorted(call['retire'])):
                    raise ValueError('Replacement receipt lacks its atomic retirement')
                for target in targets:
                    retired = pending.pop(target['task_id'], None)
                    if not retired or retired['revision'] != target['revision'] or target.get('cancelled') is not True:
                        raise ValueError('Replacement retires an absent or superseded request')
            result, = lookup_receipts([receipt])
            if (result['project'], result['field']) != (call['project'], call['field']):
                raise ValueError('Worker returned a different record')
            if result.get('executed') is True and result.get('read_only') is True:
                reference = 'The {field} for {project} is {value}.'.format(**result)
                delivered[task] = result['revision']
            elif result.get('executed') is False and result.get('reason') == 'missing_record':
                reference = 'No verified value is available from the register.'
            else:
                raise ValueError('Worker result has no recognised verification status')
        sample = turn['sample']
        arrival = (sample + NATIVE_FRAME - 1) // NATIVE_FRAME
        if not 0 <= arrival < row['frames'] or (spans and arrival <= spans[-1]['inject_frame']):
            raise ValueError('Receipt has no unique time on the native codec clock')
        spans.append(dict(inject_frame=arrival, reference=reference))
    if pending or delivered:
        raise ValueError('Every requested scene operation needs a terminal receipt and readout where applicable')
    return requests, spans


def compile_inputs(assembled, native, output, plan_sha, pin):
    """Use the pinned codec and author sequence assembly on one allocated GH200."""
    import os
    from pathlib import Path
    import torch
    from evals.native_control_cache import runtime, source_pins, frame_duration
    from evals.recovery_encode import native_word_timing

    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise ValueError('Expected one assigned Slurm GPU for the batched codec export')
    summary = json.loads((native / 'summary.json').read_text())
    manifest = (native / 'native-input.jsonl').read_bytes()
    originals = (assembled / 'audio.jsonl').read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines()]
    if (summary['plan_sha256'] != plan_sha or summary['audio_sha256'] != sha256(originals).hexdigest()
            or summary['covered'] != 500 or summary['rejected'] != 0 or len(rows) != 500
            or not summary['all_word_clocks_present'] or any(row['fold'] != 'TRAIN' for row in rows)):
        raise ValueError('All 500 original scenes need independent word clocks for this Gate B run')
    inputs = {row['id']: row for row in map(json.loads, originals.splitlines())}
    if {row['id'] for row in rows} != inputs.keys() or len(inputs) != 500:
        raise ValueError('Native scene and original audio inventories differ')

    root = Path(pin['project_root'])
    codec, interleaver, context = [root / path for path in pin['source_paths']]
    model = root / pin['model_path']
    voice_path = root / pin['voice_path']
    voice_report = json.loads(voice_path.with_name('capture.json').read_text())
    if (subprocess.check_output(['git', '-C', str(context), 'rev-parse', 'HEAD'], text=True).strip() != pin['context_commit']
            or subprocess.check_output(['git', '-C', str(context), 'status', '--porcelain'], text=True).strip()
            or voice_report['reference_source_sha256'] != pin['voice_source_sha256']
            or sha256(voice_path.read_bytes()).hexdigest() != voice_report['voice_sha256']):
        raise ValueError('The pinned Context Spanning source or fixed British voice changed')
    sources = source_pins(codec, interleaver, model)
    mimi, spm, builder = runtime(codec, interleaver, model)
    sys.path.insert(0, str(context))
    from contextspan.model.sequence_convention import RET_TOKEN_ID, TEXT_PAD, assemble_training_sequence, persona_prefix

    voice = torch.load(voice_path, weights_only=True, map_location='cpu')['codes']
    prefix = persona_prefix(voice_report['instructions'], voice, spm)
    output.mkdir(exist_ok=False)
    counts = Counter()

    def encode_rows():
        for row in rows:
            scene = inputs[row['id']]
            events = [{key: value for key, value in event.items() if key != 'causal_frame'}
                      for event in row['events']]
            if row['wav_sha256'] != scene['wav_sha256'] or events != scene['events']:
                raise ValueError('Native codec did not receive the bound PCM and scene events')
            signal = native_pcm(assembled, row)
            frame_count = row['frames']
            with torch.inference_mode():
                wave = torch.as_tensor(signal.T.copy(), device='cuda')[:, None]
                audio = mimi.encode(wave).cpu()
                text = builder.prepare_item(row['alignments'], frame_duration(frame_count)).cpu()
            if audio.shape != (2, 8, frame_count) or text.shape != (1, 1, frame_count):
                raise ValueError('Native speech and text did not preserve the audited frame count')
            tokens = text[0, 0].tolist()
            timing = native_word_timing(tokens, row['alignments'], spm.encode, 12.5)
            requests, spans = receipt_schedule(row, scene['segments'], tokens, TEXT_PAD)
            # The encoder returns an inference tensor, while this step authors supervision.
            text = text.clone()
            text[0, 0, requests] = RET_TOKEN_ID
            clean = torch.cat((text[0], audio.reshape(16, frame_count)))
            codes, text_mask, audio_mask = assemble_training_sequence(clean, torch.ones(frame_count, dtype=torch.bool), spans, spm)
            padding = torch.zeros(prefix.shape[1], dtype=torch.bool)
            packed = dict(codes=torch.cat((prefix, codes), dim=1), text_mask=torch.cat((padding, text_mask)),
                          audio_mask=torch.cat((padding, audio_mask)))
            path = output / f'{row["id"]}.pt'
            torch.save(packed, path)
            counts.update(scenes=1, request_tokens=len(requests), receipt_spans=len(spans))
            yield dict(id=row['id'], path=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                       frames=codes.shape[1] + prefix.shape[1], request_tokens=len(requests),
                       text_targets=int(packed['text_mask'].sum()), audio_targets=int(packed['audio_mask'].sum()),
                       waveform_sha256=row['wav_sha256'], timing=timing)

    inventory = output / 'codes.jsonl'
    write_rows(inventory, encode_rows())
    report = dict(**counts, input_sha256=sha256(manifest).hexdigest(), frame_rate=12.5,
                  plan_sha256=plan_sha, codes_sha256=sha256(inventory.read_bytes()).hexdigest(),
                  source_pins=sources, context_commit=pin['context_commit'], voice_sha256=voice_report['voice_sha256'],
                  optimizer_updates=0)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
