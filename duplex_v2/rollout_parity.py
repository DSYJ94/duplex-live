"""Frozen production-export comparison of native vLLM and reference token scores."""

import argparse
import asyncio
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean

from duplex_v2.foreground_contract import receipt_text, request_sha256, turn_request
from duplex_v2.online_grpo import MAX_LIMIT, P95_LIMIT
from duplex_v2.rollout_policy import tokens_for_version
from duplex_v2.rollout_sampler import ForegroundRolloutCodec, LearnerPathRolloutSampler, NativeRolloutSampler


MODEL_PIN = ('Qwen/Qwen3.6-35B-A3B', '345d467b117d1fd5eda9b879a5988de9ae5f47a7')
EXPORT_SHA256 = 'f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819'
TEMPERATURE = .7


def probes():
    pending = 'Cedar Beacon inspection code'
    receipt = receipt_text(dict(task=pending, status='verified', value='CZ-271'))
    return {
        'ordinary': turn_request('What is seventeen times three?', pause_ms=840),
        'hesitation': turn_request('Could you check the, um,', pause_ms=240),
        'lookup': turn_request('Check the inspection code for Cedar Beacon.', pause_ms=840),
        'redirect': turn_request('Actually, check Birch Harbour instead.', pause_ms=840,
                                 state='register_pending', pending=pending),
        'cancel': turn_request('Stop that lookup.', pause_ms=840, state='register_pending', pending=pending),
        'receipt': turn_request(receipt, pause_ms=840, state='receipt'),
    }


def require_export(export):
    if sha256((export / 'export-receipt.json').read_bytes()).hexdigest() != EXPORT_SHA256:
        raise ValueError('Parity requires the sealed bf16-pref-v9b export')


def write_new(path, result):
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    with path.open('x') as destination:
        destination.write(encoded)


def pin_deterministic_cuda():
    import torch

    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if workspace != ':4096:8' or torch.cuda.is_initialized():
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA for qualification')
    torch.use_deterministic_algorithms(True)


async def sample(export, directory):
    import vllm
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    args = AsyncEngineArgs(model=str(export), dtype='bfloat16', max_model_len=1536,
                           gpu_memory_utilization=.90, max_num_seqs=1, enforce_eager=True,
                           logprobs_mode='processed_logprobs', generation_config='vllm',
                           enable_prefix_caching=False, disable_log_stats=True)
    engine = AsyncLLM.from_engine_args(args)
    version = 'frozen-' + EXPORT_SHA256
    try:
        await engine.update_weight_version(version)
        if await engine.get_weight_version() != version:
            raise RuntimeError('vLLM did not acknowledge the sealed export label')
        sampler = NativeRolloutSampler(engine, temperature=TEMPERATURE)
        rows = {}
        for seed, (name, request) in enumerate(probes().items(), start=171):
            output = await sampler(request, version, seed=seed)
            tokens = tokens_for_version(output['completion'], version)
            rows[name] = dict(request_sha256=request_sha256(request), seed=seed, tokens=list(tokens),
                              prompt=output['prompt_token_ids'], behavior=output['behavior_logprobs'])
        write_new(directory / 'samples.json', dict(export_sha256=EXPORT_SHA256, version=version,
                                                   vllm=vllm.__version__, temperature=TEMPERATURE, rows=rows))
    finally:
        engine.shutdown()


async def learner_control(export, directory, kernel):
    import torch
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs
    from duplex_v2.online_grpo import FrozenOnlineReference
    from duplex_v2.sft_train import QWEN_MOE_EXPERT_IMPLEMENTATION, verify_qwen_delta_kernel

    verify_qwen_delta_kernel(kernel, 'qwen3_5_moe_text')
    model = FrozenOnlineReference(export, MODEL_PIN, expected_sha256=EXPORT_SHA256, device='cuda:0',
                                  experts_implementation=QWEN_MOE_EXPERT_IMPLEMENTATION)
    tokenizer = AutoTokenizer.from_pretrained(export, local_files_only=True)
    config = AsyncEngineArgs(model=str(export), max_model_len=1536, dtype='bfloat16').create_model_config()
    sampler = LearnerPathRolloutSampler(model, ForegroundRolloutCodec(tokenizer, config), temperature=TEMPERATURE)
    version = 'frozen-' + EXPORT_SHA256
    cases = {}
    for seed, (name, request) in enumerate(probes().items(), start=171):
        result = await sampler(request, version, seed=seed)
        prompt = result['prompt_token_ids']
        tokens = list(tokens_for_version(result['completion'], version))
        scores = await model(prompt, tokens, temperature=TEMPERATURE)
        behavior = result['behavior_logprobs']
        cases[name] = dict(difference(behavior, scores['logprobs']), prompt_ids=prompt, sampled_ids=tokens,
                           behavior=behavior, learner=scores['logprobs'], seed=seed, choice=result['choice'],
                           request_sha256=request_sha256(request))
    passed = all(row['p95'] <= P95_LIMIT and row['max'] <= MAX_LIMIT for row in cases.values())
    write_new(directory / 'learner-control.json', dict(passed=passed, export_sha256=EXPORT_SHA256,
              version=version, temperature=TEMPERATURE, learner_kernel=kernel,
              deterministic=torch.are_deterministic_algorithms_enabled(),
              cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              limits=dict(p95=P95_LIMIT, max=MAX_LIMIT), cases=cases))
    return passed


def difference(behavior, reference):
    if not behavior or len(behavior) != len(reference):
        raise ValueError('Behavior and reference scores must cover the same nonempty token set')
    if any(not math.isfinite(value) or value > 0 for value in [*behavior, *reference]):
        raise ValueError('Expected finite token log probabilities')
    errors = sorted(abs(left - right) for left, right in zip(behavior, reference, strict=True))
    return dict(tokens=len(errors), mean=mean(errors), p95=errors[math.ceil(.95 * len(errors)) - 1], max=errors[-1])


def verified_samples(path, expected_sha256=None):
    raw = path.read_bytes()
    samples = json.loads(raw)
    digest = sha256(raw).hexdigest()
    requests = probes()
    if (samples['export_sha256'] != EXPORT_SHA256 or samples['version'] != 'frozen-' + EXPORT_SHA256
            or samples['temperature'] != TEMPERATURE or samples['rows'].keys() != requests.keys()
            or (expected_sha256 is not None and digest != expected_sha256)):
        raise ValueError('Sample identity differs from the frozen parity probe')
    for seed, (name, request) in enumerate(requests.items(), start=171):
        row = samples['rows'][name]
        if (row['request_sha256'], row['seed']) != (request_sha256(request), seed):
            raise ValueError(f'Probe request or sampler seed changed for {name}')
    return samples, digest


async def compare(export, directory):
    import transformers
    from duplex_v2.online_grpo import FrozenOnlineReference

    samples, digest = verified_samples(directory / 'samples.json')
    reference = FrozenOnlineReference(export, MODEL_PIN, expected_sha256=EXPORT_SHA256, device='cuda:0')
    cases = {}
    for name, row in samples['rows'].items():
        scores = await reference(row['prompt'], row['tokens'], temperature=TEMPERATURE)
        if scores['foreground_export_sha256'] != EXPORT_SHA256:
            raise ValueError('Scores came from a different reference')
        cases[name] = difference(row['behavior'], scores['logprobs'])
    passed = all(row['p95'] <= P95_LIMIT and row['max'] <= MAX_LIMIT for row in cases.values())
    write_new(directory / 'parity.json', dict(passed=passed, export_sha256=EXPORT_SHA256,
              samples_sha256=digest, temperature=TEMPERATURE,
              vllm=samples['vllm'], transformers=transformers.__version__,
              limits=dict(p95=P95_LIMIT, max=MAX_LIMIT), cases=cases))
    return passed


async def diagnose(export, output, source, expected_sha256, learner_config):
    from importlib import metadata
    from duplex_v2.online_grpo import FrozenOnlineReference
    from duplex_v2.sft_train import QWEN_MOE_EXPERT_IMPLEMENTATION, verify_qwen_delta_kernel

    samples, digest = verified_samples(source, expected_sha256)
    experts = None
    if learner_config:
        verify_qwen_delta_kernel(learner_config, 'qwen3_5_moe_text')
        experts = QWEN_MOE_EXPERT_IMPLEMENTATION
    reference = FrozenOnlineReference(export, MODEL_PIN, expected_sha256=EXPORT_SHA256, device='cuda:0',
                                      experts_implementation=experts)
    cases = {}
    for name, row in samples['rows'].items():
        scores = {}
        for mode in ('whole', 'cached'):
            receipt = await reference(row['prompt'], row['tokens'], temperature=TEMPERATURE, cached=mode == 'cached')
            values = receipt['logprobs']
            metrics = difference(row['behavior'], values)
            signed = [value - behavior for value, behavior in zip(values, row['behavior'], strict=True)]
            worst = max(range(len(signed)), key=lambda index: abs(signed[index]))
            scores[mode] = dict(metrics=metrics, reference=values, worst_index=worst,
                                worst_token=row['tokens'][worst], worst_signed_nats=signed[worst])
        scores['path_difference'] = difference(scores['whole']['reference'], scores['cached']['reference'])
        cases[name] = scores
    write_new(output, dict(export_sha256=EXPORT_SHA256, samples_sha256=digest, temperature=TEMPERATURE,
                           torch=metadata.version('torch'), transformers=metadata.version('transformers'),
                           learner_kernel=learner_config, experts_implementation=experts, cases=cases))


async def replay_prefixes(export, output, source, expected_sha256, learner_config):
    import torch

    from duplex_v2.online_grpo import FrozenOnlineReference
    from duplex_v2.sft_train import QWEN_MOE_EXPERT_IMPLEMENTATION, verify_qwen_delta_kernel

    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    original = json.loads(raw)
    requests = probes()
    if (digest != expected_sha256 or original['export_sha256'] != EXPORT_SHA256
            or original['version'] != 'frozen-' + EXPORT_SHA256 or original['temperature'] != TEMPERATURE
            or original['cases'].keys() != requests.keys() or original['learner_kernel'] != learner_config):
        raise ValueError('Expected the pinned learner-path sample receipt')
    verify_qwen_delta_kernel(learner_config, 'qwen3_5_moe_text')
    model = FrozenOnlineReference(export, MODEL_PIN, expected_sha256=EXPORT_SHA256, device='cuda:0',
                                  experts_implementation=QWEN_MOE_EXPERT_IMPLEMENTATION)
    cases = {}
    for seed, (name, request) in enumerate(requests.items(), start=171):
        row = original['cases'][name]
        prompt, tokens = row['prompt_ids'], row['sampled_ids']
        if (row['seed'], row['request_sha256'], row['tokens']) != (seed, request_sha256(request), len(tokens)):
            raise ValueError(f'Learner-path source case differs for {name}')
        exact = model.replay_prefixes(prompt, tokens, temperature=TEMPERATURE)
        whole = (await model(prompt, tokens, temperature=TEMPERATURE))['logprobs']
        end_width = len(prompt) + len(tokens)
        bucket_width = 256 * math.ceil((len(prompt) + 240) / 256)
        end_scores = model.replay_prefixes(prompt, tokens, temperature=TEMPERATURE, width=end_width)
        bucket_scores = model.replay_prefixes(prompt, tokens, temperature=TEMPERATURE, width=bucket_width)
        cases[name] = dict(exact=difference(row['behavior'], exact), whole=difference(row['behavior'], whole),
                           original_whole=difference(row['learner'], whole),
                           sequence_width=dict(width=end_width, versus_whole=difference(whole, end_scores),
                                               versus_exact=difference(exact, end_scores)),
                           fixed_bucket=dict(width=bucket_width, versus_whole=difference(whole, bucket_scores),
                                             versus_exact=difference(exact, bucket_scores)),
                           logprobs=dict(exact=exact, whole=whole, sequence_width=end_scores, fixed_bucket=bucket_scores))
    passed = {variant: all(row[variant]['p95'] <= P95_LIMIT and row[variant]['max'] <= MAX_LIMIT
                           for row in cases.values()) for variant in ('exact', 'whole')}
    write_new(output, dict(exact_prefix_passed=passed['exact'], whole_sequence_passed=passed['whole'],
                           export_sha256=EXPORT_SHA256, learner_samples_sha256=digest,
                           deterministic=torch.are_deterministic_algorithms_enabled(),
                           cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                           temperature=TEMPERATURE, limits=dict(p95=P95_LIMIT, max=MAX_LIMIT), cases=cases))
    return passed['exact']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('sample', 'compare', 'diagnose', 'learner-control', 'prefix-replay'))
    parser.add_argument('export', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--samples', type=Path)
    parser.add_argument('--samples-sha256')
    parser.add_argument('--learner-config', type=Path)
    parser.add_argument('--deterministic', action='store_true', help='Pin the deterministic CUDA diagnostic path')
    args = parser.parse_args()
    require_export(args.export)
    if args.deterministic:
        if args.stage not in {'learner-control', 'prefix-replay'}:
            parser.error('--deterministic applies to the learner-path controls')
        pin_deterministic_cuda()
    if args.stage == 'sample':
        asyncio.run(sample(args.export, args.directory))
    elif args.stage == 'learner-control':
        if not args.learner_config:
            parser.error('learner-control requires the pinned learner kernel configuration')
        kernel = json.loads(args.learner_config.read_bytes())['qwen_delta_kernel']
        if not asyncio.run(learner_control(args.export, args.directory, kernel)):
            parser.exit(1, 'Learner-path sampler and batched scorer exceeded parity limits\n')
    elif args.stage == 'diagnose':
        if not args.samples or not args.samples_sha256:
            parser.error('diagnose requires the original samples and their SHA-256')
        config = json.loads(args.learner_config.read_bytes())['qwen_delta_kernel'] if args.learner_config else None
        name = 'learner' if config else 'serving'
        asyncio.run(diagnose(args.export, args.directory / f'diagnose-{name}.json',
                             args.samples, args.samples_sha256, config))
    elif args.stage == 'prefix-replay':
        if not args.samples or not args.samples_sha256 or not args.learner_config:
            parser.error('prefix-replay requires the original learner-path receipt, its SHA-256 and the kernel config')
        kernel = json.loads(args.learner_config.read_bytes())['qwen_delta_kernel']
        if not asyncio.run(replay_prefixes(args.export, args.directory / 'prefix-replay.json',
                                           args.samples, args.samples_sha256, kernel)):
            parser.exit(1, 'Exact prefix replay exceeded parity limits\n')
    elif not asyncio.run(compare(args.export, args.directory)):
        parser.exit(1, 'Frozen behavior and reference scores exceeded parity limits\n')


if __name__ == '__main__':
    main()
