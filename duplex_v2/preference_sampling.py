"""Capture frozen SFT samples for the exact live S1 preference prefixes."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import aiohttp

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_contract import SCOPES, WAIT, foreground_model_payload, request_sha256, turn_request
from duplex_v2.launch import CONFIG, ready_server
from duplex_v2.recovery_sampling import EXPLORATION
from duplex_v2.retention import file_hash
from duplex_v2.sft_train import foreground_export_identity


def rehydrate_request(archived):
    """Rebuild live schema order after reading the sorted JSONL evidence."""
    system, *history, user = archived['messages']
    tag, text = user['content'].split('\n', 1)
    if not tag.startswith('[pause_ms=') or not tag.endswith(']'):
        raise ValueError('Archived preference request is missing its measured pause')
    scope = tuple(tool['function']['name'] for tool in archived['tools'])
    state, = (name for name, tools in SCOPES.items() if tuple(tool[0] for tool in tools) == scope)
    pending = None
    if state in {'register_pending', 'task_pending'}:
        pending = json.loads(system['content'].split('\nActive work: ', 1)[1].split('\n', 1)[0])
    request = turn_request(text, pause_ms=int(tag[len('[pause_ms='):-1]),
                           history=[dict(role=item['role'], content=item['content']) for item in history],
                           state=state, pending=pending)
    if request != archived:
        raise ValueError('Archived preference request differs from the deployed contract')
    return request


def sealed_prefixes(root):
    rows = []
    candidate_sha = None
    for lane in ('timing', 'semantic'):
        package = root / lane
        receipt = json.loads((package / 'summary.json').read_bytes())
        if candidate_sha is not None and candidate_sha != receipt['candidates_sha256']:
            raise ValueError('Preference prefix lanes refer to different challenge rosters')
        candidate_sha = receipt['candidates_sha256']
        items = pinned_rows(package / 'prefixes.jsonl', receipt['prefixes_sha256'])
        if len(items) != receipt['prefixes']:
            raise ValueError('Preference prefix count differs from its receipt')
        for item in items:
            request = rehydrate_request(item['request'])
            digest = request_sha256(request)
            if digest != item['prefix_sha256']:
                raise ValueError('Preference request differs from its live contract digest')
            slot = item['step'] if lane == 'semantic' else item['label']
            identity = f"{lane}:{item['scene_id']}:{slot}:{digest}"
            rows.append(dict(item, request=request, identity=identity, lane=lane))
    if len({row['identity'] for row in rows}) != len(rows):
        raise ValueError('Duplicate preference prefixes')
    return rows, candidate_sha


def capture_choice(response, *, exploration, wait_token):
    choice, = response['choices']
    prompt, suffix = response['prompt_token_ids'], choice['token_ids']
    if (not isinstance(prompt, list) or not prompt or not isinstance(suffix, list)
            or any(type(token) is not int or token < 0 for token in prompt + suffix)):
        raise ValueError('vLLM did not return complete prompt and completion token IDs')
    message = choice['message']
    behavior = (choice.get('logprobs') or {}).get('content') or []
    if exploration:
        if (len(behavior) != len(suffix) or any(item['token'] != f'token_id:{token}'
                or not math.isfinite(item['logprob']) or item['logprob'] > 0
                for item, token in zip(behavior, suffix, strict=True))):
            raise ValueError('Sampled log probabilities do not match the emitted token IDs')
    else:
        behavior = []
    if suffix and suffix[0] == wait_token:
        # The room commits a silent wait on its first complete action token.
        # Keep raw generation length for auditing, but train only that decision.
        effective = suffix[:1]
        behavior = behavior[:1]
        text, calls, finish = WAIT, [], 'runtime_wait'
    else:
        effective = suffix
        text, calls, finish = message.get('content') or '', message.get('tool_calls') or [], choice['finish_reason']
    return dict(prompt_token_ids=prompt, completion_token_ids=effective,
                behavior_logprobs=[item['logprob'] for item in behavior],
                raw_completion_count=len(suffix), text=text, tool_calls=calls, finish_reason=finish)


async def sample_prefixes(rows, endpoint, model, wait_token, ledger, *, samples, concurrency):
    if samples < 2 or concurrency < 1 or not rows:
        raise ValueError('Capture requires multiple exploratory samples for each nonempty partition')
    limit = asyncio.Semaphore(concurrency)
    totals = Counter()

    async def sample(session, prefix, number):
        payload = foreground_model_payload(model, prefix['request'])
        key = f"{prefix['identity']}:{number}"
        seed = int.from_bytes(sha256(key.encode()).digest()[:4], 'big')
        payload.update(stream=False, seed=seed, return_token_ids=True)
        if number:
            payload.update(EXPLORATION)
        for attempt in range(3):
            try:
                async with limit, session.post(endpoint, json=payload, allow_redirects=False) as response:
                    if response.status >= 400:
                        body = await response.text()
                        raise RuntimeError(f'vLLM {response.status} on {prefix["identity"]}: {body[:400]}')
                    response.raise_for_status()
                    data = await response.json()
                break
            except aiohttp.ServerDisconnectedError:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.2 * (attempt + 1))
        return dict(sample=number, seed=seed, **capture_choice(data, exploration=bool(number), wait_token=wait_token))

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        with ledger.open('x', encoding='utf-8', buffering=1) as output:
            for start in range(0, len(rows), concurrency):
                block = rows[start:start + concurrency]
                async with asyncio.TaskGroup() as group:
                    tasks = [[group.create_task(sample(session, prefix, number)) for number in range(samples + 1)]
                             for prefix in block]
                for prefix, group in zip(block, tasks, strict=True):
                    replies = [task.result() for task in group]
                    if any(row['prompt_token_ids'] != replies[0]['prompt_token_ids'] for row in replies):
                        raise ValueError('vLLM changed the prefix between samples of the same request')
                    signatures = {tuple(row['completion_token_ids']) for row in replies[1:]}
                    totals['groups_with_token_variation'] += len(signatures) > 1
                    totals['prefixes'] += 1
                    totals.update(row['finish_reason'] for row in replies)
                    output.write(json.dumps(dict(prefix, samples=replies), ensure_ascii=False) + '\n')
    return dict(totals)


def verify_shards(root, output, shard_count):
    """Publish a receipt only after every exact prefix has its complete sample group."""
    prefixes, candidates_sha = sealed_prefixes(root)
    shared = None
    counts = Counter()
    digests = {}
    for rank in range(shard_count):
        part = output / f'rank-{rank}'
        path = part / 'summary.json'
        receipt = json.loads(path.read_bytes())
        basis = {key: receipt[key] for key in ('model', 'job', 'exploratory_samples', 'candidates_sha256',
                                                'foreground_export_sha256', 'foreground_update', 'logprobs_mode')}
        if (receipt['rank'] != rank or receipt['shards'] != shard_count or basis['candidates_sha256'] != candidates_sha
                or shared is not None and shared != basis):
            raise ValueError('Rollout shards differ in their frozen policy or challenge roster')
        shared = basis
        rows = pinned_rows(part / 'samples.jsonl', receipt['samples_sha256'])
        expected = prefixes[rank::shard_count]
        if len(rows) != len(expected) or len(rows) != receipt['totals']['prefixes']:
            raise ValueError('Rollout shard omitted a preference prefix')
        for row, prefix in zip(rows, expected, strict=True):
            part_prefix = {key: value for key, value in row.items() if key != 'samples'}
            if (part_prefix != prefix or [item['sample'] for item in row['samples']] !=
                    list(range(shared['exploratory_samples'] + 1))):
                raise ValueError('Rollout group does not match its exact sealed prefix and sample slots')
        counts.update(receipt['totals'])
        digests[part.name] = file_hash(path)
    if shared is None or counts['prefixes'] != len(prefixes):
        raise ValueError('No complete rollout partitions')
    result = dict(**shared, counts=counts, shards=digests, scene_count=len({row['scene_id'] for row in prefixes}),
                  semantic_rewards_measured=False, preference_training_admitted=False)
    with (output / 'summary.json').open('x') as file:
        file.write(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('prefix_root', 'model', 'output'):
        parser.add_argument(path, type=Path)
    parser.add_argument('--update', type=int, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--verify-shards', action='store_true')
    args = parser.parse_args()
    if args.verify_shards:
        result = verify_shards(args.prefix_root, args.output, args.shards)
        print(json.dumps(result), flush=True)
        return
    if not 0 <= args.rank < args.shards or not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise ValueError('Expected one shard rank on a Slurm allocation')
    pin = CONFIG['assets']['C-s1']
    anchor = foreground_export_identity(args.model, pin)
    receipt = json.loads((args.model / 'export-receipt.json').read_bytes())
    tokens = receipt['identity']['foreground_contract']['action_tokens']
    if anchor['foreground_update'] != args.update or tokens.get(WAIT) != 248077:
        raise ValueError('The rollout needs the exact selected SFT export and action-token contract')
    prefixes, candidates_sha = sealed_prefixes(args.prefix_root)
    if args.shards > len(prefixes):
        raise ValueError('Cannot assign an empty rollout partition')
    rows = prefixes[args.rank::args.shards]
    model, port = 'duplex-preference-sparse', 18340 + args.rank
    args.output.mkdir(mode=0o700)
    command = ['vllm', 'serve', str(args.model), '--host', '127.0.0.1', '--port', str(port),
               '--served-model-name', model, '--max-model-len', '4096', '--language-model-only',
               '--enforce-eager', '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
               '--reasoning-parser', 'qwen3', '--logprobs-mode', 'processed_logprobs']
    ledger = args.output / 'samples.jsonl'
    with ready_server(command, port, args.output):
        endpoint = f'http://127.0.0.1:{port}/v1/chat/completions'
        totals = asyncio.run(sample_prefixes(rows, endpoint, model, tokens[WAIT], ledger,
                                             samples=args.samples, concurrency=args.concurrency))
    summary = dict(rank=args.rank, shards=args.shards, model=pin, candidates_sha256=candidates_sha,
                   job=os.environ['SLURM_JOB_ID'], exploratory_samples=args.samples,
                   samples_sha256=file_hash(ledger), logprobs_mode='processed_logprobs',
                   totals=totals, preference_training_admitted=False, **anchor)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
