"""Admit independently verified Gate C teacher episodes and mix pinned QA replay."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import BACKCHANNEL, WAIT, prepare_action_tokens, receipt_text
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.retention import file_hash, masked_examples, pinned_tokenizer, prompt_key, select_replay
from duplex_v2.sft_data import compile_foreground_turn


FROZEN = (
    ('c-text-arithmetic.ezWINO/result/text-stream.json',
     '2ca587339b26ec13db528353de6f7f2a769bafb838063e058b95073d3def0e4a', ('question',)),
    ('c-clarification.rgo8En/result/text-stream.json',
     '55c3ce9a8e5f49a9d4dcb3b80dc5da73a859d1180e92d60a0056b919d4c6fd9e', ('question',)),
    ('c-context-holdout.dK5vMb/cases.jsonl',
     '8afea67f46e4a530b51012e79d969a0abf4e76ffd34a45281891f214540893c8', ('first', 'followup')),
    ('c-register-confirm.r3myHJ/cases.jsonl',
     'e2be24487ec5b615436c9ce7154270341610fbda7847f3db851dbe9a53b028a7', ('question', 'followup', 'control')),
    ('c-model-register-replay.radylb/cases.jsonl',
     'f76dfb61d4be7a6caa8b6e706c225a3f3f5d1ec3ce8d9ad54b18726f1d0615a8', ('question', 'followup')),
)
MIX = {'pause': 25, 'clarify': 25, 'delegation': 30, 'context': 20}
TEACHERS = {'openai', 'gemini', 'dense-qwen'}
TOOL_STATES = {'lookup_record': 'register_pending', 'replace_lookup': 'register_pending',
               'delegate_task': 'task_pending', 'redirect_task': 'task_pending',
               'cancel_lookup': 'idle', 'cancel_task': 'idle'}
CHAT_MARKUP = re.compile(r'<\|[^>]*\|>|</?(?:tool_call|tool_response|think)>|\[pause_ms=', re.I)


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def frozen_prompt_keys(root):
    keys = set()
    for relative, digest, fields in FROZEN:
        path = root / relative
        if path.suffix == '.jsonl':
            rows = pinned_rows(path, digest)
        else:
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f'Frozen holdout bytes changed: {relative}')
            rows = json.loads(raw)
        for row in rows:
            for field in fields:
                if isinstance(row.get(field), str) and row[field].strip():
                    keys.add(prompt_key(row[field]))
    return keys


def overlap_checker(frozen):
    def shingles(key):
        words = key.split()
        return set(zip(words, words[1:], words[2:])) if len(words) >= 7 else set()

    inverted = defaultdict(set)
    fingerprints = {key: shingles(key) for key in frozen}
    for key, grams in fingerprints.items():
        for gram in grams:
            inverted[gram].add(key)

    def overlaps(key):
        if key in frozen:
            return True
        grams = shingles(key)
        candidates = set().union(*(inverted.get(gram, ()) for gram in grams))
        return any(5 * len(grams & fingerprints[item]) >= 4 * len(grams | fingerprints[item])
                   for item in candidates)

    return overlaps


def episode_rows(episode, tokenizer, limit):
    """Replay typed task transitions and compile only the corresponding assistant target."""
    state, pending = 'idle', None
    history = deque(maxlen=8)
    turns = episode['decisions']
    if not 2 <= len(turns) <= 12:
        raise ValueError('Expected a bounded multi-turn teacher episode')
    tracked = set()
    for number, turn in enumerate(turns):
        if turn.get('fresh_context'):
            if episode['category'] != 'clarify' or state != 'idle' or number != len(turns) - 1:
                raise ValueError('Only a standalone clarification control may reset dialogue history')
            history.clear()
        receipt = turn.get('receipt')
        if receipt is not None:
            if state == 'idle' or receipt.get('task') != pending:
                raise ValueError('Teacher receipt does not resolve the active task')
            text = receipt_text(receipt)
            request_state, request_pending = 'receipt', None
            state, pending = 'idle', None
            tracked.add('receipt')
        else:
            text = turn['text']
            request_state, request_pending = state, pending
        target = turn['target']
        content = target['content'].strip()
        plain = content.removeprefix(WAIT).removeprefix(BACKCHANNEL)
        if (CHAT_MARKUP.search(text) or CHAT_MARKUP.search(plain) or len(text) > 1600 or len(content) > 1600):
            raise ValueError('Teacher episode contains reserved markup or an oversized turn')
        row = compile_foreground_turn(tokenizer, text=text, pause_ms=turn['pause_ms'], target=target,
                                      history=list(history), state=request_state, pending=request_pending)
        if len(row['input_ids']) > limit:
            raise ValueError('Foreground target exceeds the pinned context limit')
        row.update(id=f"teacher:{episode['id']}:{number}", pool='curriculum', group=episode['category'])
        yield row
        if content == WAIT or content.startswith(BACKCHANNEL):
            tracked.add('wait')
            continue
        history.extend((dict(role='user', content=text), dict(role='assistant', content=content)))
        calls = target.get('tool_calls')
        if calls:
            function = calls[0]['function']
            name, args = function['name'], function['arguments']
            next_state = TOOL_STATES[name]
            next_pending = (f"{args['field']} of {args['project']}" if next_state == 'register_pending' else
                            args['goal'] if next_state == 'task_pending' else None)
            if (name == 'cancel_lookup' and f"{args['field']} of {args['project']}" != pending
                    or name in {'replace_lookup', 'redirect_task'} and next_pending == pending):
                raise ValueError('Teacher tool does not change or retire the exact active task')
            state, pending = next_state, next_pending
            tracked.add(name)
        elif receipt is None and state != 'idle':
            tracked.add('side_question')
    if state != 'idle':
        raise ValueError('Teacher episode ends with an unresolved task')
    if episode['category'] == 'pause' and ('wait' not in tracked or turns[-1]['target']['content'].startswith((WAIT, BACKCHANNEL))):
        raise ValueError('Pause episode needs both a hold and a completed reply')
    if episode['category'] == 'delegation' and not tracked.intersection({'lookup_record', 'delegate_task'}):
        raise ValueError('Delegation episode needs a checked task lifecycle')


def verified_user_keys(episode, review, witness):
    checks = witness['checks']
    indices = list(range(len(episode['decisions'])))
    verifier = review.get('verifier')
    if (episode.get('fold') != 'train' or episode.get('teacher') not in TEACHERS
            or not episode.get('teacher_model') or not re.fullmatch(r'[a-z0-9][a-z0-9-]{2,79}', episode['id'])
            or review.get('episode_sha256') != canonical_digest(episode)
            or not isinstance(verifier, str) or not verifier.strip()
            or verifier in (episode['teacher'], episode['teacher_model'])
            or review.get('accepted') is not True
            or review.get('checked_decisions') != indices
            or review.get('evidence_sha256') != canonical_digest(witness)
            or witness.get('verifier') != verifier
            or sorted({check['decision'] for check in checks}) != indices
            or any(check.get('expected') is None or check['expected'] != check.get('observed') for check in checks)):
        raise ValueError('Teacher episode lacks a matching independent verification record')
    return [prompt_key(turn['text']) for turn in episode['decisions'] if turn.get('receipt') is None]


def choose_teacher_episodes(episodes, reviews, evidence, overlaps, quotas):
    """Select a reproducible balanced roster without rewriting any teacher evidence."""
    groups = defaultdict(lambda: defaultdict(deque))
    rejected = Counter()
    for row in sorted(episodes, key=lambda item: canonical_digest(['selection-v1', item['id']])):
        identity = row['id']
        keys = verified_user_keys(row, reviews[identity], evidence[identity])
        if not keys or any(not key or overlaps(key) for key in keys):
            rejected['frozen_overlap_or_empty'] += 1
            continue
        groups[row['category']][row['domain']].append((identity, keys[0]))
    picked, openings = [], Counter()
    for group, quota in quotas.items():
        domains = groups[group]
        variants = deque(sorted(domains))
        selected = 0
        while variants and selected < quota:
            domain = variants.popleft()
            queue = domains[domain]
            identity, opening = queue.popleft()
            if queue:
                variants.append(domain)
            if openings[opening] >= 4:
                rejected['opening_cap'] += 1
                continue
            picked.append(identity)
            openings[opening] += 1
            selected += 1
        if selected != quota:
            raise ValueError(f'Teacher selection needs {quota - selected} more eligible {group} episodes')
    return picked, dict(rejected)


def compile_and_admit(bundle, replay, frozen_root, model, output, settings, model_pin):
    """Publish the exact token and admission receipts together after validating both pools."""
    manifest_path = bundle / 'summary.json'
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get('schema') != 'duplex-v2-foreground-teacher-v1':
        raise ValueError('Expected the sealed Gate C teacher bundle')
    episodes = pinned_rows(bundle / 'episodes.jsonl', manifest['episodes_sha256'])
    reviews = pinned_rows(bundle / 'verification.jsonl', manifest['verification_sha256'])
    witnesses = pinned_rows(bundle / 'verification-evidence.jsonl', manifest['evidence_sha256'])
    reviewed = {item['id']: item for item in reviews}
    evidence = {item['id']: item for item in witnesses}
    size = len(episodes)
    groups = Counter(episode['category'] for episode in episodes)
    if (not 3000 <= size <= 5000 or len({episode['id'] for episode in episodes}) != size
            or len(reviewed) != len(reviews) or reviewed.keys() != {episode['id'] for episode in episodes}
            or len(evidence) != len(witnesses) or evidence.keys() != reviewed.keys()
            or groups.keys() != MIX.keys()
            or any(abs(100 * groups[group] - percent * size) > 5 * size for group, percent in MIX.items())
            or len({episode['domain'] for episode in episodes}) < 50
            or len({episode['domain'] for episode in episodes if episode['category'] == 'delegation'}) < 50):
        raise ValueError('Teacher roster lacks the required episode volume, balance or domain diversity')
    tokenizer, tokenizer_files = pinned_tokenizer(model, settings, model_pin)
    config = json.loads((model / 'config.json').read_bytes())['text_config']
    contract = dict(version=1, action_tokens=prepare_action_tokens(tokenizer, config['vocab_size']))
    hits_holdout = overlap_checker(frozen_prompt_keys(frozen_root))
    teacher_rows, prompts = [], set()
    first_prompts = Counter()
    limit = settings['count_context_limit']
    for episode in episodes:
        utterances = verified_user_keys(episode, reviewed[episode['id']], evidence[episode['id']])
        if not utterances or any(not text or hits_holdout(text) for text in utterances):
            raise ValueError('Teacher prompt overlaps the frozen holdout or is empty')
        first_prompts[utterances[0]] += 1
        prompts.update(utterances)
        teacher_rows.extend(episode_rows(episode, tokenizer, limit))
    if max(first_prompts.values()) > 4:
        raise ValueError('Teacher corpus repeats an opening prompt more than four times')
    counts = defaultdict(Counter)
    for row in teacher_rows:
        counts[row['group']].update(examples=1, assistant_loss_tokens=len(row['assistant_positions']))
    curriculum_loss = sum(row['assistant_loss_tokens'] for row in counts.values())

    replay_summary = replay / 'summary.json'
    index = json.loads(replay_summary.read_bytes())
    source_rows = pinned_rows(replay / 'text-replay.jsonl', index['text_replay_sha256'])
    if (index['sources'] != settings['sources'] or index['admitted'] != Counter(row['source'] for row in source_rows)
            or len({row['id'] for row in source_rows}) != len(source_rows)):
        raise ValueError('Replay evidence differs from the pinned OASST1/GSM8K roster')
    eligible = []
    replay_overlap = overlap_checker(prompts)
    for row in source_rows:
        if any(CHAT_MARKUP.search(turn['text']) for turn in row['turns']):
            continue
        keys = [prompt_key(turn['text']) for turn in row['turns'] if turn['role'] == 'user']
        if keys and not any(hits_holdout(key) or replay_overlap(key) for key in keys):
            eligible.append(row)
    replay_rows = {}
    choices = []
    for row, tokens, positions in masked_examples(tokenizer, eligible):
        if len(tokens) > limit:
            continue
        key = f"replay:{row['id']}"
        replay_rows[key] = dict(id=key, pool='replay', group=row['source'], input_ids=tokens,
                                assistant_positions=positions)
        choices.append(dict(id=key, source=row['source'], assistant_loss_tokens=len(positions)))
    selected, allocation = select_replay(choices, round(2 * curriculum_loss / 3), manifest['episodes_sha256'])
    replay_loss = sum(row['assistant_loss_tokens'] for row in selected)
    replay_share = replay_loss / (replay_loss + curriculum_loss)
    if abs(replay_share - .4) > .002 or len({row['source'] for row in selected}) != 2:
        raise ValueError('Unable to match the 40% assistant-token replay target with both source datasets')

    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix='.gate-c-admission-') as work:
        staged = Path(work) / 'admitted'
        staged.mkdir()
        path = staged / 'examples.jsonl'
        write_rows(path, [*teacher_rows, *(replay_rows[item['id']] for item in selected)])
        weights = {key: curriculum_loss * row['examples'] / (len(teacher_rows) * row['assistant_loss_tokens'])
                   for key, row in counts.items()}
        summary = dict(model=model_pin[0], revision=model_pin[1], tokenizer_files=tokenizer_files,
                       foreground_contract=contract, examples=len(teacher_rows) + len(selected), examples_sha256=file_hash(path),
                       category_loss_weight=weights, curriculum_by_category=counts, curriculum_episodes=groups,
                       teacher_bundle_sha256=file_hash(manifest_path), replay_receipt_sha256=file_hash(replay_summary),
                       replay_allocation=allocation, replay_token_share=replay_share,
                       frozen_inputs={name: digest for name, digest, _ in FROZEN})
        compiled = staged / 'summary.json'
        compiled.write_text(json.dumps(summary, indent=2) + '\n')
        admission = dict(schema='duplex-v2-training-admission-v1', training_admitted=True, selected_s1=list(model_pin),
                         foreground_contract=contract, compiled_receipt_sha256=file_hash(compiled), modality='text',
                         replay_token_share=replay_share, curriculum_episodes=size)
        (staged / 'admission.json').write_text(json.dumps(admission, indent=2) + '\n')
        staged.rename(output)
