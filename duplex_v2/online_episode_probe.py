"""One synthetic live-register scene for qualification of a frozen online learner."""

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from duplex_v2.foreground_contract import request_sha256
from duplex_v2.online_rollout import run_episode, score_deferred_episode
from duplex_v2.rollout_parity import EXPORT_SHA256, MODEL_PIN, TEMPERATURE, pin_deterministic_cuda, require_export, write_new
from duplex_v2.rollout_sampler import ForegroundRolloutCodec


CASE = dict(id='synthetic-register-redirect', fold='train', worker_delay_ms=1000,
            records={'Cedar Beacon': {'inspection code': 'CZ-271'}, 'Birch Harbour': {'inspection code': 'BX-295'}})


def next_event(trace):
    def user(at, text, *, kind='turn', **fields):
        return dict(kind=kind, at_ms=at, text=text, pause_ms=480, **fields)

    if not trace:
        return dict(kind='partial', at_ms=0, text='Could you check the', pause_ms=240)
    if trace[-1]['kind'] == 'partial':
        request = 'Check the inspection code for Cedar Beacon.'
        if trace[-1]['premature_takeover']:
            request = 'Please let me finish. ' + request
        return user(200, request)
    return {
        200: user(400, 'What is seven times six?'),
        400: user(600, 'Actually, check the inspection code for Birch Harbour instead.',
                  kind='interrupt', heard_chars=0),
        600: dict(kind='tick', at_ms=1250),
        1250: user(1400, 'Cancel the Birch Harbour lookup. I no longer need it.'),
        1400: dict(kind='tick', at_ms=1750),
        1750: user(1900, 'Now check the Cedar Beacon inspection code again.'),
        1900: user(2100, 'What is twelve plus eleven?'),
        2100: dict(kind='tick', at_ms=3100),
        3100: None,
    }[trace[-1]['at_ms']]


async def capture_episode(sample, codec, version, *, sample_id):
    """Use the actual sampled suffix. The independent reference is attached afterward."""
    @asynccontextmanager
    async def lease():
        yield version

    async def request_sample(request, version, *, seed):
        prompt = codec.prompt_ids(request)
        output = await sample(dict(prompt_ids=prompt, seed=seed, request_sha256=request_sha256(request)))
        tokens, finish = output['sampled_ids'], output['finish_reason']
        completion = SimpleNamespace(token_ids=tokens, finish_reason=finish,
                                     text=codec.tokenizer.decode(tokens, skip_special_tokens=False),
                                     weight_versions=[SimpleNamespace(start=0, end=len(tokens), version=version)])
        return dict(prompt_token_ids=prompt, completion=completion, behavior_logprobs=output['behavior'],
                    sampling_temperature=TEMPERATURE, choice=codec.choice(request, completion, prompt, tokens))

    async def worker(goal, summary):
        # This scenario supplies a register and no external provider capability.
        return None

    return await run_episode(case=CASE, next_event=next_event, sample=request_sample, score_reference=None,
                             policy=SimpleNamespace(episode=lease), worker=worker,
                             reference_export_sha256=EXPORT_SHA256, sample_id=sample_id, temperature=TEMPERATURE)


async def distributed_episode(args, model, pad, stop, device, rank, world, version, generate_cases):
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs
    from duplex_v2.online_grpo import episode_digest

    tokenizer = AutoTokenizer.from_pretrained(args.export, local_files_only=True)
    config = AsyncEngineArgs(model=str(args.export), max_model_len=1536, dtype='bfloat16').create_model_config()
    codec = ForegroundRolloutCodec(tokenizer, config)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('The deterministic sampler setting changed during codec setup')

    async def sample(row):
        result = generate_cases(model, {'active': row}, pad, stop, device, rank, world)
        output = [result['active'] if rank == 0 else None]
        dist.broadcast_object_list(output, src=0)
        return output[0]

    episode = await capture_episode(sample, codec, version, sample_id=0)
    results = [None] * world
    digest = episode_digest(episode)
    dist.all_gather_object(results, digest)
    if any(value != digest for value in results):
        raise ValueError('Distributed episode did not produce a consistent trace on all ranks')
    return episode


async def coordinated_capture(capture, rendezvous, draw):
    requests = asyncio.Queue()

    async def sample(row):
        result = asyncio.get_running_loop().create_future()
        await requests.put((row, result))
        return await result

    async def produce():
        try:
            return await capture(sample)
        finally:
            await requests.put((None, None))

    producer = asyncio.create_task(produce())
    ready = True
    try:
        while True:
            row, result = await requests.get() if ready else (None, None)
            ready = row is not None
            error = producer.exception() if producer.done() else None
            any_ready, any_failure = rendezvous(ready, error is not None)
            if any_failure:
                if error is not None:
                    raise error
                raise RuntimeError('A peer episode failed before the next collective')
            if not any_ready:
                return await producer
            output = draw(row)
            if ready:
                result.set_result(output)
    finally:
        if not producer.done():
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)


async def distributed_group(export, model, pad, stop, device, rank, world, version, generate_wave):
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs

    tokenizer = AutoTokenizer.from_pretrained(export, local_files_only=True)
    config = AsyncEngineArgs(model=str(export), max_model_len=1536, dtype='bfloat16').create_model_config()
    codec = ForegroundRolloutCodec(tokenizer, config)
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError('The deterministic sampler setting changed during codec setup')

    def rendezvous(ready, failed):
        status = torch.tensor([int(ready), int(failed)], device=device)
        dist.all_reduce(status, op=dist.ReduceOp.MAX)
        return status.tolist()

    async def capture(sample):
        return await capture_episode(sample, codec, version, sample_id=rank)

    local = await coordinated_capture(capture, rendezvous,
                                      lambda row: generate_wave(model, row, pad, stop, device, 240))
    episodes = [None] * world if rank == 0 else None
    dist.gather_object(local, object_gather_list=episodes, dst=0)
    if rank == 0:
        validate_group(episodes, version, world)
    return episodes


def validate_group(episodes, version, world):
    if (world < 2 or len(episodes) != world
            or [episode['sample_id'] for episode in episodes] != list(range(world))
            or any(episode['case'] != CASE['id'] or episode['version'] != version
                   or episode['reference_export_sha256'] != EXPORT_SHA256
                   or episode['sampling_temperature'] != TEMPERATURE or not episode['reference_pending']
                   for episode in episodes)
            or len({episode['decisions'][0]['request_sha256'] for episode in episodes}) != 1):
        raise ValueError('Expected one complete group from the same initial request and adapter')


async def distributed_group_reference(model, pad, device, rank, world, episodes):
    import torch
    import torch.distributed as dist

    from duplex_v2.distributed_prefix_parity import token_plan

    decisions = {(episode['sample_id'], index): row for episode in episodes
                 for index, row in enumerate(episode['decisions'])}
    rows = {key: {'sampled_ids': row['input_ids'][row['assistant_positions'][0]:]} for key, row in decisions.items()}
    plan = token_plan(rows, world)
    local = []
    with torch.no_grad():
        for position in plan[rank]:
            if position is None:
                prefix, target = [pad], pad
            else:
                key, index = position
                row = decisions[key]
                cut = row['assistant_positions'][index]
                prefix, target = row['input_ids'][:cut], row['input_ids'][cut]
            local.append(model(torch.tensor([prefix], device=device), target))
    local = torch.stack(local)
    parts = [torch.empty_like(local) for _ in plan] if rank == 0 else None
    dist.gather(local, gather_list=parts, dst=0)
    if rank != 0:
        return None
    scores = {key: [None] * len(row['sampled_ids']) for key, row in rows.items()}
    for positions, values in zip(plan, parts, strict=True):
        for position, value in zip(positions, values.tolist(), strict=True):
            if position is not None:
                key, offset = position
                scores[key][offset] = value
    sealed = []
    for episode in episodes:
        indices = iter(range(len(episode['decisions'])))

        async def stored(prompt, completion, *, temperature):
            key = episode['sample_id'], next(indices)
            row = decisions[key]
            if prompt + completion != row['input_ids'] or temperature != TEMPERATURE:
                raise ValueError('Reference replay must bind to the original decision tokens')
            return dict(foreground_export_sha256=EXPORT_SHA256, logprobs=scores[key])

        sealed.append(await score_deferred_episode(episode, stored))
    return sealed


async def seal_rehearsal_reference(export, capture, expected_sha256, kernel, output):
    from duplex_v2.online_grpo import FrozenOnlineReference, episode_digest
    from duplex_v2.sft_train import QWEN_MOE_EXPERT_IMPLEMENTATION, verify_qwen_delta_kernel

    require_export(export)
    raw = capture.read_bytes()
    episode = json.loads(raw)['episode']
    checkpoint_sha = json.loads((export / 'export-receipt.json').read_bytes())['checkpoint_metadata_sha256']
    if (sha256(raw).hexdigest() != expected_sha256 or episode['case'] != CASE['id']
            or episode['version'] != 'adapter-' + checkpoint_sha
            or episode['reference_export_sha256'] != EXPORT_SHA256 or episode['sampling_temperature'] != TEMPERATURE):
        raise ValueError('The reference pass requires the exact frozen synthetic capture')
    pin_deterministic_cuda()
    verify_qwen_delta_kernel(kernel, 'qwen3_5_moe_text')
    frozen = FrozenOnlineReference(export, MODEL_PIN, expected_sha256=EXPORT_SHA256, device='cuda:0',
                                   experts_implementation=QWEN_MOE_EXPERT_IMPLEMENTATION)

    async def scorer(prompt, completion, *, temperature):
        scores = frozen.replay_prefixes(prompt, completion, temperature=temperature)
        return dict(foreground_export_sha256=EXPORT_SHA256, logprobs=scores)

    scored = await score_deferred_episode(episode, scorer)
    write_new(output, dict(episode=scored, capture_sha256=expected_sha256, episode_sha256=episode_digest(scored)))


if __name__ == '__main__':
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('export', 'capture', 'learner_config', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--capture-sha256', required=True)
    args = parser.parse_args()
    kernel = json.loads(args.learner_config.read_bytes())['qwen_delta_kernel']
    asyncio.run(seal_rehearsal_reference(args.export, args.capture, args.capture_sha256, kernel, args.output))
