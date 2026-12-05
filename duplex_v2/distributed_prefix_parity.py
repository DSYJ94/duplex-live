"""Generate or score the sealed causal-prefix probe on FSDP2 with zero optimizer updates."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import monotonic

from duplex_v2.online_grpo import MAX_LIMIT, ONLINE_KL_WEIGHT, P95_LIMIT, prefix_logprobs
from duplex_v2.recovery_loss import clipped_terms
from duplex_v2.rollout_parity import (EXPORT_SHA256, MODEL_PIN, TEMPERATURE, difference, pin_deterministic_cuda,
                                      probes, request_sha256, require_export, write_new)
from duplex_v2.sft_train import foreground_export_identity, prepare_qwen, sft_adapter_reference, verify_qwen_delta_kernel


def token_plan(cases, world):
    positions = [(name, index) for name, row in cases.items() for index in range(len(row['sampled_ids']))]
    if not positions or world < 1:
        raise ValueError('Distributed prefix scoring needs at least one token and rank')
    positions.extend([None] * (-len(positions) % world))
    return [positions[rank::world] for rank in range(world)]


def verified_cases(path, expected_sha256, kernel, *, checkpoint_sha256=None):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    expected = probes()
    version = ('adapter-' + checkpoint_sha256) if checkpoint_sha256 else ('frozen-' + EXPORT_SHA256)
    if (sha256(raw).hexdigest() != expected_sha256 or receipt['export_sha256'] != EXPORT_SHA256
            or receipt['version'] != version or receipt['temperature'] != TEMPERATURE
            or receipt['learner_kernel'] != kernel or receipt['cases'].keys() != expected.keys()):
        raise ValueError('Distributed parity requires the original sealed learner-path cases')
    for seed, (name, request) in enumerate(expected.items(), start=171):
        row = receipt['cases'][name]
        if (row['seed'], row['request_sha256']) != (seed, request_sha256(request)):
            raise ValueError(f'Learner-path case identity changed for {name}')
    return receipt['cases']


def generate_wave(model, row, pad, stop, device, max_tokens):
    """Give every rank the same forward slots as cases finish at different times."""
    import torch
    import torch.distributed as dist

    dummy = torch.tensor([[pad]], device=device)
    tokens, scores = [], []
    active = row is not None
    finish = 'length'
    ids = torch.tensor([row['prompt_ids']], device=device) if active else dummy
    generator = torch.Generator(device=device).manual_seed(row['seed']) if active else None
    with torch.no_grad():
        for _ in range(max_tokens):
            logprobs = model(ids if active else dummy)
            if active:
                token = torch.multinomial(logprobs.exp(), 1, generator=generator)
                selected = token.item()
                tokens.append(selected)
                scores.append(logprobs.gather(-1, token).item())
                ids = torch.cat((ids, token), dim=1)
                if selected in stop:
                    active, finish = False, 'stop'
            pending = torch.tensor(int(active), device=device)
            dist.all_reduce(pending, op=dist.ReduceOp.MAX)
            if not pending.item():
                break
    if row is not None:
        return dict(row, tokens=len(tokens), sampled_ids=tokens, behavior=scores, finish_reason=finish)
    return None


def generate_cases(model, cases, pad, stop, device, rank, world, *, max_tokens=240):
    import torch.distributed as dist

    names = list(cases)
    names.extend([None] * (-len(names) % world))
    results = {}
    for name in names[rank::world]:
        row = generate_wave(model, cases.get(name), pad, stop, device, max_tokens)
        if name is not None:
            results[name] = row
    shards = [None] * world if rank == 0 else None
    dist.gather_object(results, object_gather_list=shards, dst=0)
    if rank == 0:
        combined = {key: row for shard in shards for key, row in shard.items()}
        if combined.keys() != cases.keys():
            raise RuntimeError('Distributed generation lost a probe case')
        return combined
    return None


def verified_reference(path, expected_sha256, samples_sha256, cases):
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if (sha256(raw).hexdigest() != expected_sha256 or receipt['export_sha256'] != EXPORT_SHA256
            or receipt['scores_role'] != 'frozen_reference' or receipt['checkpoint'] is not None
            or receipt['samples_sha256'] != samples_sha256 or receipt['scores'].keys() != cases.keys()):
        raise ValueError('The rehearsal needs an independently loaded frozen reference for these samples')
    for name, row in cases.items():
        difference(row['behavior'], receipt['scores'][name])
    return receipt['scores']


def rehearsal_terms(score, behavior, reference, advantage, tokens, cases):
    objective, kl, _ = clipped_terms(score, score.new_tensor(behavior), score.new_tensor(advantage),
                                     .2, ONLINE_KL_WEIGHT, reference=score.new_tensor(reference))
    denominator = tokens * cases
    return objective / denominator, kl / denominator


def trainable_shard_digest(parameters):
    digest = sha256()
    for name, parameter in parameters.items():
        value = parameter.to_local().detach().cpu().contiguous()
        digest.update(name.encode() + b'\0')
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def run(args):
    import faulthandler
    import torch
    import torch.distributed as dist
    from duplex_v2.sft_lora import load_sft_adapter

    rank, world, local_rank = (int(os.environ[key]) for key in ('SLURM_PROCID', 'SLURM_NTASKS', 'SLURM_LOCALID'))
    if args.backward_reference:
        faulthandler.dump_traceback_later(120, repeat=True)
    kernel = json.loads(args.learner_config.read_bytes())['qwen_delta_kernel']
    require_export(args.export)
    receipt = json.loads((args.export / 'export-receipt.json').read_bytes())
    checkpoint_sha256 = receipt['checkpoint_metadata_sha256']
    episodes = None
    if args.episode_reference:
        from duplex_v2.online_episode_probe import validate_group

        raw = args.samples.read_bytes()
        if sha256(raw).hexdigest() != args.samples_sha256:
            raise ValueError('The deferred rollout group digest changed')
        episodes = json.loads(raw)['episodes']
        validate_group(episodes, 'adapter-' + checkpoint_sha256, world)
    else:
        cases = verified_cases(args.samples, args.samples_sha256, kernel,
                               checkpoint_sha256=checkpoint_sha256 if args.adapter_samples else None)
    references = (verified_reference(args.backward_reference, args.reference_sha256, args.samples_sha256, cases)
                  if args.backward_reference else None)
    pin_deterministic_cuda()
    verify_qwen_delta_kernel(kernel, 'qwen3_5_moe_text')
    repo, revision = MODEL_PIN
    if args.snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision):
        raise ValueError('Distributed probe requires the exact cached Qwen foundation')
    device = torch.device('cuda', 0 if torch.cuda.device_count() == 1 else local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', rank=rank, world_size=world, device_id=device, timeout=timedelta(minutes=8))
    torch.manual_seed(171)

    class LearnerProbe(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.language_model = core

        def forward(self, ids, token=None):
            scores = prefix_logprobs(self.language_model, ids, TEMPERATURE)
            return scores if token is None else scores[0, token].clone()

    try:
        checkpoint = args.checkpoint
        adapter = None
        if checkpoint is not None:
            reference = sft_adapter_reference(checkpoint, args.export, foreground_export_identity(args.export, MODEL_PIN))
            adapter = {key: reference['lora'][key] for key in ('rank', 'action_rows')}
        elif rank == 0:
            if foreground_export_identity(args.export, MODEL_PIN, verify_weights=True)['foreground_export_sha256'] != EXPORT_SHA256:
                raise ValueError('The merged export changed during shard verification')
        dist.barrier()
        model, pad = prepare_qwen(args.snapshot, device, world, load_base=True, objective=LearnerProbe,
                                  activation_checkpointing=references is not None,
                                  weights_export=None if checkpoint is not None else args.export, lora=adapter)
        if references is not None:
            print(f'Rank {rank} loaded the distributed base with activation checkpointing', flush=True)
        if checkpoint is not None:
            load_sft_adapter(model, checkpoint, args.export, adapter, MODEL_PIN)
        model.train(references is not None)
        if args.generate:
            generation = json.loads((args.export / 'generation_config.json').read_bytes())
            if sha256((args.export / 'generation_config.json').read_bytes()).hexdigest() != receipt['files']['generation_config.json']:
                raise ValueError('The sampling stop-token configuration changed')
            stop = generation['eos_token_id']
            stop = {stop} if isinstance(stop, int) else set(stop)
            if not stop:
                raise ValueError('Distributed generation needs the sealed stop tokens')
            started = monotonic()
            if args.episode_capture:
                import asyncio
                from duplex_v2.online_episode_probe import distributed_episode

                episode = asyncio.run(distributed_episode(args, model, pad, stop, device, rank, world,
                                                          'adapter-' + checkpoint_sha256, generate_cases))
                if rank == 0:
                    write_new(args.output, dict(episode=episode, elapsed_seconds=monotonic() - started, ranks=world))
                return
            if args.episode_group:
                import asyncio
                from duplex_v2.online_episode_probe import distributed_group

                episodes = asyncio.run(distributed_group(args.export, model, pad, stop, device, rank, world,
                                                          'adapter-' + checkpoint_sha256, generate_wave))
                if rank == 0:
                    write_new(args.output, dict(episodes=episodes, elapsed_seconds=monotonic() - started, ranks=world))
                return
            generated = generate_cases(model, cases, pad, stop, device, rank, world)
            if rank == 0:
                write_new(args.output, dict(version='adapter-' + checkpoint_sha256, export_sha256=EXPORT_SHA256,
                          checkpoint=checkpoint.name, temperature=TEMPERATURE, learner_kernel=kernel, ranks=world,
                          prompts_sha256=args.samples_sha256, elapsed_seconds=monotonic() - started, cases=generated))
            return
        if episodes is not None:
            import asyncio
            from duplex_v2.online_episode_probe import distributed_group_reference
            from duplex_v2.online_grpo import episode_digest

            started = monotonic()
            scored = asyncio.run(distributed_group_reference(model, pad, device, rank, world, episodes))
            if rank == 0:
                write_new(args.output, dict(episodes=scored, capture_sha256=args.samples_sha256,
                          episode_sha256=[episode_digest(episode) for episode in scored],
                          ranks=world, elapsed_seconds=monotonic() - started))
            return
        plan = token_plan(cases, world)
        rank_scores = []
        gradients = None
        if references is not None:
            parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
            print(f'Rank {rank} loaded the sealed adapter', flush=True)
            before = trainable_shard_digest(parameters)
            totals = torch.zeros(2, device=device, dtype=torch.float64)
            # Signed, balanced synthetic advantages exercise the loss without claiming an independent grade.
            advantages = {name: (-1. if index % 2 else 1.) for index, name in enumerate(sorted(cases))}
            print(f'Rank {rank} hashed its trainable shards', flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()
        started = monotonic()
        with torch.set_grad_enabled(references is not None):
            for slot, position in enumerate(plan[rank]):
                if position is None:
                    ids, token = [pad], pad
                else:
                    name, index = position
                    row = cases[name]
                    ids = row['prompt_ids'] + row['sampled_ids'][:index]
                    token = row['sampled_ids'][index]
                if references is not None:
                    model.set_requires_gradient_sync(args.sync_every_slot or slot + 1 == len(plan[rank]))
                score = model(torch.tensor([ids], device=device), token)
                rank_scores.append(score.detach())
                if references is not None:
                    if position is None:
                        loss = score * 0.
                    else:
                        loss, kl = rehearsal_terms(score, row['behavior'][index], references[name][index],
                                                   advantages[name], len(row['sampled_ids']), len(cases))
                        totals += torch.stack((loss.detach(), kl.detach()))
                    (world * loss).backward()
                    if rank == 0 and (slot + 1 in (1, len(plan[rank]))):
                        print(f'Backward slot {slot + 1} of {len(plan[rank])} completed', flush=True)
        elapsed = torch.tensor([0., torch.cuda.max_memory_reserved(device)], dtype=torch.float64, device=device)
        local_scores = torch.stack(rank_scores)
        all_scores = [torch.empty_like(local_scores) for _ in plan] if rank == 0 else None
        dist.gather(local_scores, gather_list=all_scores, dst=0)
        elapsed[0] = monotonic() - started
        dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX)
        if references is not None:
            dist.reduce(totals, dst=0)
            after = trainable_shard_digest(parameters)
            grads = [value.grad.to_local() for value in parameters.values() if value.grad is not None]
            squares = torch.nn.utils.get_total_norm(grads).to(device=device, dtype=torch.float64).square()
            dist.reduce(squares, dst=0)
            shards = [None] * world if rank == 0 else None
            local = dict(before_sha256=before, after_sha256=after, gradient_tensors=len(grads))
            dist.gather_object(local, object_gather_list=shards, dst=0)
            if rank == 0:
                norm = math.sqrt(squares.item())
                loss, kl = totals.tolist()
                gradients = dict(loss=loss, sampled_kl=kl, norm=norm, expected_tensors=len(parameters), shards=shards,
                                 synced_every_slot=args.sync_every_slot,
                                 passed=(all(math.isfinite(value) for value in (loss, kl, norm)) and norm > 0
                                         and all(row['before_sha256'] == row['after_sha256']
                                                 and row['gradient_tensors'] == len(parameters) for row in shards)))
        if rank == 0:
            scores = {name: [0.] * len(row['sampled_ids']) for name, row in cases.items()}
            for positions, values in zip(plan, all_scores, strict=True):
                for position, score in zip(positions, values.tolist(), strict=True):
                    if position is not None:
                        name, index = position
                        scores[name][index] = score
            metrics = {name: difference(row['behavior'], scores[name]) for name, row in cases.items()}
            passed = all(row['p95'] <= P95_LIMIT and row['max'] <= MAX_LIMIT for row in metrics.values())
            if gradients is not None:
                passed = passed and gradients['passed']
            write_new(args.output, dict(passed=passed, checkpoint=checkpoint.name if checkpoint else None,
                      export_sha256=EXPORT_SHA256, samples_sha256=args.samples_sha256, ranks=world,
                      scores_role='frozen_reference' if args.adapter_samples and not checkpoint else 'parity_probe',
                      elapsed_seconds=elapsed[0].item(), max_reserved_bytes=int(elapsed[1].item()),
                      gradient_rehearsal=gradients, reference_sha256=args.reference_sha256,
                      limits=dict(p95=P95_LIMIT, max=MAX_LIMIT), metrics=metrics, scores=scores))
            print(f'{args.output.name} parity passed = {passed}', flush=True)
    except Exception:
        if args.backward_reference:
            import traceback

            traceback.print_exc()
        raise
    finally:
        if args.backward_reference:
            faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('snapshot', 'export', 'samples', 'learner_config', 'output'):
        parser.add_argument(path, type=Path)
    parser.add_argument('--samples-sha256', required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--backward-reference', type=Path)
    parser.add_argument('--reference-sha256')
    parser.add_argument('--sync-every-slot', action='store_true')
    episode = parser.add_mutually_exclusive_group()
    episode.add_argument('--episode-capture', action='store_true')
    episode.add_argument('--episode-group', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate', action='store_true')
    mode.add_argument('--adapter-samples', action='store_true')
    mode.add_argument('--episode-reference', action='store_true')
    args = parser.parse_args()
    if args.generate and args.checkpoint is None:
        parser.error('--generate requires the sealed adapter checkpoint')
    if (args.episode_capture or args.episode_group) and not args.generate:
        parser.error('Episode capture requires frozen adapter generation')
    if args.episode_reference and args.checkpoint:
        parser.error('Episode reference scoring requires the merged frozen export without an adapter')
    if args.backward_reference and not (args.adapter_samples and args.checkpoint and args.reference_sha256):
        parser.error('The backward rehearsal requires adapter samples, the sealed adapter and a hashed reference receipt')
    run(args)


if __name__ == '__main__':
    main()
