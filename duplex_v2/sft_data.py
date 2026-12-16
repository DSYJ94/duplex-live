"""Prepare supervised Qwen dialogue targets from the reviewed curriculum."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isfinite
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import BACKCHANNEL, MAX_HOLD_MS, WAIT, action_token_ids, request_sha256, turn_request
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.providers import register_contract
from duplex_v2.retention import file_hash, masked_counts, masked_examples, pinned_tokenizer, prompt_key


CALLS = {'delegate': 'lookup_record', 'redirect': 'replace_lookup', 'cancel': 'cancel_lookup'}
TERMINAL = {'readout', 'unavailable'}


def compile_foreground_turn(tokenizer, *, text, pause_ms, target, history=(), state='idle', pending=None,
                            prosody=None, s1_micro_tools=False, natural_persona=False):
    """Use the serving generation prompt verbatim and supervise only the next decision."""
    request = turn_request(text, pause_ms=pause_ms, history=history, state=state, pending=pending,
                           prosody=prosody, s1_micro_tools=s1_micro_tools, natural_persona=natural_persona)
    if target['role'] != 'assistant':
        raise ValueError('A foreground target must be an assistant decision')
    content = target.get('content', '').strip()
    calls = target.get('tool_calls', ())
    definitions = {item['function']['name']: item['function']['parameters'] for item in request['tools']}
    if calls:
        if len(calls) != 1 or calls[0].get('type') != 'function':
            raise ValueError('A tool target requires one function call')
        call = calls[0]['function']
        if not content and call.get('name') != 'stay_silent':
            raise ValueError('A tool target requires one function call and a spoken bridge')
        arguments = call['arguments']
        if (call['name'] not in definitions or not isinstance(arguments, dict)
                or set(arguments) != set(definitions[call['name']]['required'])
                or any(not isinstance(value, str) or not value.strip() for value in arguments.values())):
            raise ValueError('Target call does not match the scoped foreground schema')
    if ((not content and not (calls and calls[0]['function']['name'] == 'stay_silent'))
            or WAIT in content and (content != WAIT or calls)
            or BACKCHANNEL in content and (not content.startswith(BACKCHANNEL)
                                           or not content[len(BACKCHANNEL):].strip()
                                           or content.count(BACKCHANNEL) != 1 or calls)):
        raise ValueError('Invalid foreground action target')
    if content == WAIT and pause_ms == MAX_HOLD_MS:
        raise ValueError('A wait target cannot extend the hold limit')
    messages = request['messages']
    template = dict(tools=request['tools'], tokenize=False, **request['chat_template_kwargs'])
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **template)
    complete = tokenizer.apply_chat_template([*messages, target], add_generation_prompt=False, **template)
    if not complete.startswith(prompt):
        raise ValueError('Assistant target changed the serving prompt prefix')
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    if not prefix:
        raise ValueError('Empty foreground serving prefix')
    markers = action_token_ids(tokenizer)
    if content == WAIT:
        completion = [markers[WAIT]]
    else:
        completion = tokenizer.encode(complete[len(prompt):].removesuffix('\n'), add_special_tokens=False)
        if not completion or (content.startswith(BACKCHANNEL) and completion[0] != markers[BACKCHANNEL]):
            raise ValueError('Foreground action did not occupy the first generated token')
    return dict(input_ids=prefix + completion, assistant_positions=list(range(len(prefix), len(prefix) + len(completion))),
                foreground_request_sha256=request_sha256(request))


def projection_contract():
    return register_contract()


def call_identity(call):
    return tuple(call[key] for key in ('task_id', 'revision', 'project', 'field'))


def project_scene(scene, system):
    messages = [system]
    current = result = retired = None
    cancelling = False
    for turn in scene['turns']:
        if turn['role'] == 'user':
            messages.append(dict(role='user', content=turn['text']))
        elif turn['role'] == 'tool':
            receipt = turn['receipt']
            if current is None or result is not None:
                raise ValueError('Receipt without a pending lookup')
            if (receipt.get('cancelled') is True) != cancelling:
                raise ValueError('Receipt contradicts the pending cancellation state')
            if cancelling:
                if (receipt['task_id'], receipt['revision']) != current[:2]:
                    raise ValueError('Cancellation targets a different lookup')
                content = dict(status='cancelled')
                cancelling = False
            else:
                settled = receipt.get('lookup', receipt)
                if call_identity(settled) != current:
                    raise ValueError('Receipt targets a different lookup')
                if retired is not None:
                    cancelled = receipt.get('cancellation', {}).get('receipts', [])
                    if (len(cancelled) != 1 or cancelled[0].get('cancelled') is not True
                            or (cancelled[0]['task_id'], cancelled[0]['revision']) != retired):
                        raise ValueError('Replacement receipt did not retire the old lookup')
                    retired = None
                task, revision, project, field = current
                if settled['executed'] is True:
                    value = settled['value']
                    if scene['records'].get(project, {}).get(field) != value:
                        raise ValueError('Receipt value differs from the verified record')
                    result = ('readout', task, revision, value)
                    content = dict(status='verified', project=project, field=field, value=value)
                elif settled['executed'] is False and settled['reason'] == 'missing_record':
                    if field in scene['records'].get(project, {}):
                        raise ValueError('Unavailable receipt refers to an existing field')
                    result = ('unavailable',)
                    content = dict(status='unavailable', project=project, field=field)
                else:
                    raise ValueError('Unsupported register receipt')
            current = None
            messages.append(dict(role='tool', content=json.dumps(content, sort_keys=True)))
        elif turn['role'] == 'assistant':
            action = turn['action']
            if action == 'wait' and not turn['text']:
                continue
            if action in CALLS:
                call = turn['call']
                if call['tool'] != CALLS[action] or result is not None or retired is not None or cancelling:
                    raise ValueError('Unexpected register action')
                if action == 'cancel':
                    if current is None or call['task_id'] != current[0]:
                        raise ValueError('Cancellation targets a different lookup')
                    cancelling = True
                    arguments = dict(project=current[2], field=current[3])
                else:
                    if (action == 'delegate' and current is not None
                            or action == 'redirect' and (current is None or call['retire'] != [current[0]])):
                        raise ValueError('Unexpected pending lookup before dispatch')
                    if action == 'redirect':
                        if call['task_id'] == current[0] or (call['project'], call['field']) == current[2:]:
                            raise ValueError('Replacement must identify a different lookup')
                        retired = current[:2]
                    current = call_identity(call)
                    arguments = {key: call[key] for key in ('project', 'field')}
                messages.append(dict(role='assistant', content='', tool_calls=[
                    dict(type='function', function=dict(name=CALLS[action], arguments=arguments))]))
                continue
            if action in TERMINAL:
                expected = (action, turn['task_id'], turn['revision'], turn['text']) if action == 'readout' else (action,)
                if current is not None or result != expected:
                    raise ValueError('Spoken result lacks its matching current receipt')
                result = None
            elif action not in {'answer', 'clarify', 'answer-start'}:
                raise ValueError('Unknown text supervision action')
            messages.append(dict(role='assistant', content=turn['text']))
        else:
            raise ValueError('Unknown curriculum role')
    if current is not None or result is not None or retired is not None:
        raise ValueError('Unclosed lookup at the end of the dialogue')
    return dict(id=scene['id'], category=scene['category'], messages=messages)


def export_text_targets(archive, model, output, expected_truth, expected_episodes, settings, model_pin):
    receipt = json.loads((archive / 'summary.json').read_bytes())
    review = 'human_ratings_sha256' if receipt.get('human_ratings_sha256') else 'automated_review_sha256'
    approvals = ('original_merge_sha256', 'qualitative_merge_sha256', review)
    if (receipt['truth_sha256'] != expected_truth or receipt['episodes'] != expected_episodes
            or receipt['training_admitted'] is not False
            or any(not re.fullmatch(r'[a-f0-9]{64}', receipt.get(key, '')) for key in approvals)):
        raise ValueError('Expected the composed, reviewed curriculum receipt')
    scenes = pinned_rows(archive / 'scenes.jsonl', receipt['scenes_sha256'])
    categories = Counter(scene['category'] for scene in scenes)
    expected_categories = dict(qa=expected_episodes * 3 // 10, clarify=expected_episodes // 5,
                               delegation=expected_episodes * 3 // 10, interaction=expected_episodes // 5)
    if (len(scenes) != expected_episodes or len({scene['id'] for scene in scenes}) != len(scenes)
            or any(scene['fold'] != 'train' for scene in scenes)
            or categories != expected_categories):
        raise ValueError('Expected the full balanced TRAIN curriculum')
    tokenizer, files = pinned_tokenizer(model, settings, model_pin)
    reserved = set(tokenizer.all_special_tokens) | {'<think>', '</think>', '<tool_call>', '</tool_call>',
                                                   '<tool_response>', '</tool_response>'}
    reserved.discard('')
    payloads = (json.dumps(scene['turns'], ensure_ascii=False) for scene in scenes)
    if any(any(marker in payload for marker in reserved) for payload in payloads):
        raise ValueError('Reserved chat markup in reviewed dialogue')

    system, tools = projection_contract()
    examples = [project_scene(scene, system) for scene in scenes]
    totals = defaultdict(Counter)
    for row, context, loss in masked_counts(tokenizer, examples, tools=tools):
        if context > settings['count_context_limit']:
            raise ValueError(f'Reviewed example exceeds the pinned context limit: {row["id"]}')
        totals[row['category']].update(episodes=1, context_tokens=context, assistant_loss_tokens=loss)
    tokens = sum(count['assistant_loss_tokens'] for count in totals.values())
    share = Fraction(str(settings['target_share']))
    output.mkdir(exist_ok=False)
    targets = output / 'targets.jsonl'
    write_rows(targets, examples)
    schema = output / 'tools.json'
    schema.write_text(json.dumps(tools, indent=2) + '\n')
    summary = dict(model=model_pin[0], revision=model_pin[1], tokenizer_files=files, truth_sha256=expected_truth,
                   scenes_sha256=receipt['scenes_sha256'],
                   compose_receipt_sha256=file_hash(archive / 'summary.json'), targets_sha256=file_hash(targets),
                   tools_sha256=file_hash(schema), by_category=totals, assistant_loss_tokens=tokens,
                   replay_target_loss_tokens=int(tokens * share / (1 - share)), training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def plan_batches(archive, output, world, epoch, settings):
    """Assign one complete epoch across ranks with equal backward-call counts."""
    if world not in settings['world_sizes'] or epoch < 0:
        raise ValueError('Expected a configured worker count and nonnegative epoch')
    manifest = archive / 'summary.json'
    source = json.loads(manifest.read_bytes())
    rows = pinned_rows(archive / 'examples.jsonl', source['examples_sha256'])
    if len(rows) != source['examples'] or len({row['id'] for row in rows}) != len(rows) or not rows:
        raise ValueError('Compiled example roster is empty, incomplete or repeated')
    weights = source['category_loss_weight']
    for row in rows:
        positions = row['assistant_positions']
        if (not positions or positions != sorted(set(positions)) or positions[0] <= 0
                or positions[-1] >= len(row['input_ids']) or row['pool'] not in {'curriculum', 'replay'}):
            raise ValueError('Invalid assistant targets in compiled examples')
    if any(not isfinite(weight) or weight <= 0 for weight in weights.values()):
        raise ValueError('Invalid curriculum loss weight')

    plan, totals = assign_batches(rows, weights, world, epoch, settings)
    output.mkdir(exist_ok=False)
    path = output / 'updates.jsonl'
    write_rows(path, plan)
    summary = dict(epoch=epoch, world_size=world, updates=len(plan), schedule=settings, **totals,
                   compiled_receipt_sha256=file_hash(manifest), updates_sha256=file_hash(path),
                   training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def assign_batches(rows, weights, world, epoch, settings):
    """Bucket validated examples and assign each optimizer update across the ranks."""
    micro_size = settings['examples_per_microbatch']
    micro_steps = settings['microbatches_per_update']
    token_limit = settings.get('max_padded_tokens_per_microbatch')
    if min(micro_size, micro_steps, settings['length_bucket_updates']) <= 0:
        raise ValueError('Batch and bucket sizes must be positive')
    if token_limit is not None and token_limit < 2:
        raise ValueError('The microbatch token limit must cover the two-token empty slot')
    examples_per_rank = micro_size * micro_steps
    update_size = world * examples_per_rank
    bucket_size = update_size * settings['length_bucket_updates']
    ordered = sorted(rows, key=lambda row: sha256(f'{settings["seed"]}|{epoch}|{row["id"]}'.encode()).digest())
    plan, totals = [], Counter()
    for start in range(0, len(ordered), bucket_size):
        bucket = sorted(ordered[start:start + bucket_size], key=lambda row: len(row['input_ids']))
        for begin in range(0, len(bucket), update_size):
            chunk = bucket[begin:begin + update_size]
            slot_size = micro_size
            if token_limit is not None:
                longest = len(chunk[-1]['input_ids'])
                largest = min(micro_size, token_limit // longest)
                if not largest:
                    raise ValueError('A training example exceeds the microbatch token limit')
                slot_size = max(size for size in range(1, largest + 1) if examples_per_rank % size == 0)
            ranks = [[] for _ in range(world)]
            for index in range(update_size // slot_size):
                offset = index * slot_size
                micro = chunk[offset:offset + slot_size]
                ranks[index % world].append([row['id'] for row in micro])
                if micro:
                    totals['padded_input_tokens'] += max(len(row['input_ids']) for row in micro) * len(micro)
                else:
                    totals['empty_microbatches'] += 1
            mass = fsum(len(row['assistant_positions']) * (weights[row['group']] if row['pool'] == 'curriculum' else 1.0)
                        for row in chunk)
            plan.append(dict(update=len(plan) + 1, rank_microbatches=ranks, examples=len(chunk), loss_weight=mass))
    if sum(row['examples'] for row in plan) != len(ordered):
        raise ValueError('Batch plan does not cover the compiled examples')
    totals['input_tokens'] = sum(len(row['input_ids']) for row in rows)
    return plan, totals


def compile_text_examples(targets, replay, mix_path, replay_index, model, output, settings, model_pin):
    """Tokenize the sealed mix and retain exact assistant positions for next-token training."""
    if output.exists():
        raise FileExistsError(output)
    tokenizer, files = pinned_tokenizer(model, settings, model_pin)
    target_summary = targets / 'summary.json'
    tools_path = targets / 'tools.json'
    target_receipt = json.loads(target_summary.read_bytes())
    mix = json.loads(mix_path.read_bytes())
    if (mix['reviewed_targets_receipt_sha256'] != file_hash(target_summary)
            or mix['reviewed_targets_sha256'] != target_receipt['targets_sha256']
            or file_hash(tools_path) != target_receipt['tools_sha256']
            or [mix['model'], mix['revision']] != list(model_pin)
            or mix['tokenizer_files'] != files or target_receipt['tokenizer_files'] != files
            or target_receipt['training_admitted'] is not False):
        raise ValueError('Training mix and reviewed target receipts differ')
    tools = json.loads(tools_path.read_bytes())
    curriculum = pinned_rows(targets / 'targets.jsonl', target_receipt['targets_sha256'])
    replay_rows = pinned_rows(replay / 'text-replay.jsonl', mix['text_replay_sha256'])
    index = pinned_rows(replay_index, mix['replay_index_sha256'])
    selected = {row['id']: row for row in index}
    examples = {row['id']: row for row in replay_rows}
    if (len(selected) != len(index) or len(index) != mix['selected_replay_rows']
            or len(examples) != len(replay_rows) or not selected.keys() <= examples.keys()
            or len({row['id'] for row in curriculum} | selected.keys()) != len(curriculum) + len(index)):
        raise ValueError('Training inputs contain missing or repeated examples')
    replay_rows = [examples[row['id']] for row in index]
    blocked = {prompt_key(message['content']) for row in curriculum for message in row['messages']
               if message['role'] == 'user'}
    if any(prompt_key(turn['text']) in blocked for row in replay_rows for turn in row['turns'] if turn['role'] == 'user'):
        raise ValueError('Selected replay overlaps the curriculum')

    curriculum_counts = defaultdict(Counter)
    replay_counts = Counter()

    def token_rows():
        for pool, rows, schema in (('curriculum', curriculum, tools), ('replay', replay_rows, None)):
            for row, ids, positions in masked_examples(tokenizer, rows, tools=schema):
                if len(ids) > settings['count_context_limit']:
                    raise ValueError(f'Training example exceeds context limit: {row["id"]}')
                if pool == 'curriculum':
                    group = row['category']
                    curriculum_counts[group].update(episodes=1, context_tokens=len(ids),
                                                    assistant_loss_tokens=len(positions))
                else:
                    group = row['source']
                    declared = selected[row['id']]
                    if (declared['source'], declared['context_tokens'], declared['assistant_loss_tokens']) != (
                            group, len(ids), len(positions)):
                        raise ValueError('Selected replay token counts differ from the index')
                    replay_counts[group] += len(positions)
                yield dict(id=row['id'], pool=pool, group=group, input_ids=ids, assistant_positions=positions)

    with TemporaryDirectory(prefix='.text-examples-', dir=output.parent) as work:
        stage = Path(work) / 'ready'
        stage.mkdir()
        tokens = stage / 'examples.jsonl'
        write_rows(tokens, token_rows())
        total = sum(row['assistant_loss_tokens'] for row in curriculum_counts.values())
        weights = {group: total * row['episodes'] / (len(curriculum) * row['assistant_loss_tokens'])
                   for group, row in curriculum_counts.items()}
        if (curriculum_counts != target_receipt['by_category'] or curriculum_counts != mix['curriculum_by_category']
                or total != mix['curriculum_assistant_loss_tokens']
                or weights != mix['category_loss_weight'] or sum(replay_counts.values()) != mix['selected_replay_loss_tokens']):
            raise ValueError('Compiled training token totals differ from the sealed mix')
        summary = dict(model=model_pin[0], revision=model_pin[1], training_admitted=False,
                       mix_sha256=file_hash(mix_path), examples_sha256=file_hash(tokens),
                       examples=len(curriculum) + len(index), category_loss_weight=weights,
                       curriculum_by_category=dict(curriculum_counts), replay_loss_tokens_by_source=dict(replay_counts))
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        stage.rename(output)
    print(json.dumps(summary), flush=True)


def admit_examples(compiled, targets, mixed, aligned, assembled, selection, studio, output, model_pin, expected_episodes,
                   *, gate_comparison, synthetic_manifest=None, text_only=False):
    """Admit reviewed examples for text SFT or for the speech-aligned curriculum."""
    compiled_path, target_path = compiled / 'summary.json', targets / 'summary.json'
    compiled_info, target_info, mix, decision = [
        json.loads(path.read_bytes()) for path in (compiled_path, target_path, mixed, selection)]
    comparison_digest = file_hash(gate_comparison) if gate_comparison.is_file() else None
    if (decision.get('selected_s1') != list(model_pin) or comparison_digest is None
            or decision.get('gate_comparison_sha256') != comparison_digest):
        raise ValueError('A selected S1 and sealed gate comparison are required')
    if (compiled_info['training_admitted'] is not False or [compiled_info['model'], compiled_info['revision']] != list(model_pin)
            or compiled_info['mix_sha256'] != file_hash(mixed)
            or mix['reviewed_targets_receipt_sha256'] != file_hash(target_path)
            or mix['reviewed_targets_sha256'] != target_info['targets_sha256']):
        raise ValueError('Compiled examples do not match the selected and reviewed text mix')
    target_rows = pinned_rows(targets / 'targets.jsonl', target_info['targets_sha256'])
    examples = pinned_rows(compiled / 'examples.jsonl', compiled_info['examples_sha256'])
    curriculum = {row['id']: row['group'] for row in examples if row['pool'] == 'curriculum'}
    if (len(target_rows) != expected_episodes or len(curriculum) != expected_episodes
            or len(examples) != compiled_info['examples'] or len({row['id'] for row in examples}) != len(examples)
            or curriculum != {row['id']: row['category'] for row in target_rows}):
        raise ValueError('Compiled examples must cover every reviewed curriculum target exactly once')
    voice_receipt = dict(modality='text') if text_only else {}
    if not text_only:
        aligned_path, assembly_path = aligned / 'summary.json', assembled / 'summary.json'
        alignment, assembly = [json.loads(path.read_bytes()) for path in (aligned_path, assembly_path)]
        provenance = assembled / 'speech_provenance.json'
        voice_sha = file_hash(provenance)
        if (assembly['requires_exact_ami_timing'] is not True or assembly['source_scenes_sha256'] != target_info['scenes_sha256']
                or alignment['plan_sha256'] != target_info['scenes_sha256']
                or alignment['audio_sha256'] != assembly['audio_sha256']
                or alignment['speech_provenance_sha256'] != voice_sha or assembly['speech_provenance_sha256'] != voice_sha):
            raise ValueError('Audio and text evidence refer to different scenes or speech provenance')
        voice = json.loads(provenance.read_bytes())
        if (studio is None) == (synthetic_manifest is None):
            raise ValueError('Choose exactly one assistant voice source path')
        catalog = None
        if synthetic_manifest is not None:
            from duplex_v2.curriculum_voice import synthetic_sources

            digest = file_hash(synthetic_manifest)
            if any(record.get('synthetic_assistant_sources_sha256') != digest for record in (decision, voice)):
                raise ValueError('Training voice must match the selected synthetic source manifest')
            sources = synthetic_sources(json.loads(synthetic_manifest.read_bytes()))
            catalog_rows = pinned_rows(assembled / 'clips.jsonl', voice['clip_catalog_sha256'])
            catalog = {row['clip_id']: row for row in catalog_rows}
            if (len(catalog_rows) != len(catalog)
                    or any(not isinstance(row.get('synthetic_source_id'), str)
                           or row['synthetic_source_id'] not in sources
                           for row in catalog_rows if row.get('role') == 'assistant')):
                raise ValueError('Combined catalog contains an invalid synthetic assistant source')
            voice_receipt = dict(synthetic_assistant_sources_sha256=digest,
                                 clip_catalog_sha256=voice['clip_catalog_sha256'])
        else:
            keys = ('assistant_voice_reference_sha256', 'assistant_voice_permission_sha256')
            studio_path = studio / 'summary.json'
            reference = json.loads(studio_path.read_bytes())
            if (voice.get('synthetic_assistant_sources_sha256')
                    or reference.get('schema') != 'duplex-v2-studio-reference-v1'
                    or file_hash(studio / 'reference.wav') != reference.get(keys[0])
                    or any(not re.fullmatch(r'[a-f0-9]{64}', voice.get(key, ''))
                           or decision.get(key) != voice[key] or reference.get(key) != voice[key] for key in keys)):
                raise ValueError('Training voice must match the recorded reference and permission')
            voice_receipt = dict(studio_reference_receipt_sha256=file_hash(studio_path))
        accepted = pinned_rows(aligned / 'native-input.jsonl', alignment['native_input_sha256'])
        rejected = pinned_rows(aligned / 'rejected.jsonl', alignment['rejected_sha256'])
        audio_rows = pinned_rows(assembled / 'audio.jsonl', assembly['audio_sha256'])
        audio_by_id = {row['id']: row for row in audio_rows}
        aligned_ids = {row['id'] for row in accepted}
        if (alignment['scenes'] != expected_episodes or alignment['covered'] != expected_episodes
                or alignment['all_word_clocks_present'] is not True or rejected or len(accepted) != expected_episodes
                or len(audio_rows) != expected_episodes or audio_by_id.keys() != aligned_ids
                or len(aligned_ids) != expected_episodes or aligned_ids != curriculum.keys()):
            raise ValueError('Every curriculum example needs verified speech and exact AMI timing coverage')
        for row in accepted:
            audio = audio_by_id[row['id']]
            if row.get('fold') != 'TRAIN' or any(row.get(key) != audio[key] for key in ('wav', 'wav_sha256', 'samples')):
                raise ValueError('Aligned scene does not match its assembled TRAIN waveform')
            segments = {segment['turn']: segment for segment in audio['segments']}
            if catalog is not None:
                for segment in segments.values():
                    clip = catalog.get(segment.get('clip_id'))
                    if (clip is None or any(clip.get(key) != segment.get(key) for key in ('role', 'spoken_text'))
                            or clip['wav_sha256'] != segment.get('source_wav_sha256')):
                        raise ValueError('Assembled scene does not match its source clip catalog')
            covered_turns = set()
            for role in ('user', 'assistant'):
                last_end = 0
                words = row['words'].get(role)
                if not words:
                    raise ValueError('An admitted example is missing a speaker word clock')
                for word in words:
                    turn = word.get('turn')
                    segment = segments.get(turn)
                    start, end = word.get('start_sample'), word.get('end_sample')
                    if (type(turn) is not int or segment is None or segment['role'] != role
                            or not isinstance(word.get('text'), str) or not word['text'].strip()
                            or type(start) is not int or type(end) is not int
                            or not max(last_end, segment['start_sample']) <= start < end
                            <= min(segment['end_sample'], row['samples'])):
                        raise ValueError('An admitted word clock does not match its assembled speech segment')
                    covered_turns.add(turn)
                    last_end = end
            if len(segments) != len(audio['segments']) or covered_turns != segments.keys():
                raise ValueError('An admitted example is missing a speech turn word clock')
        voice_receipt.update(alignment_receipt_sha256=file_hash(aligned_path), speech_provenance_sha256=voice_sha)
    counts = Counter()
    for row in examples:
        counts[row['pool']] += len(row['assistant_positions'])
    if counts.keys() != {'curriculum', 'replay'} or sum(counts.values()) <= 0:
        raise ValueError('Expected real assistant targets from both training pools')
    share = Fraction(counts['replay'], sum(counts.values()))
    if (counts['curriculum'] != mix['curriculum_assistant_loss_tokens']
            or counts['replay'] != mix['selected_replay_loss_tokens'] or not Fraction(3, 10) <= share <= Fraction(1, 2)):
        raise ValueError('Admitted replay share must match the measured 30–50% token mix')
    receipt = dict(schema='duplex-v2-training-admission-v1', training_admitted=True, selected_s1=list(model_pin),
                   compiled_receipt_sha256=file_hash(compiled_path),
                   selection_receipt_sha256=file_hash(selection), gate_comparison_sha256=comparison_digest,
                   curriculum_episodes=expected_episodes, replay_token_share=float(share), **voice_receipt)
    with output.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
