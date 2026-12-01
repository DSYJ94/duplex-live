"""Run one recovery pass on scored continuations from the frozen Gate C SFT policy."""
import argparse
from collections import defaultdict
from functools import partial
import json
import math
import os
from pathlib import Path
import signal
import time

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.recovery_batches import build
from duplex_v2.recovery_loss import batch_tensors, qwen_recovery_loss, train_update
from duplex_v2.recovery_sampling import EXPLORATION
from duplex_v2.retention import file_hash
from duplex_v2.sft_train import (foreground_export_identity, prepare_qwen, restore_update_checkpoint,
                                 save_update_checkpoint, verify_qwen_delta_kernel)


def update_plan(rollouts, world, groups_per_update):
    """Keep every comparison group together and run matching FSDP forward slots."""
    if world < 1 or groups_per_update < 1:
        raise ValueError('Recovery update plan requires positive rank and group counts')
    by_prefix = defaultdict(list)
    for row in rollouts:
        by_prefix[row['scene_id'], row['prefix_sha256']].append(row)
    groups = [rows for _, rows in sorted(by_prefix.items())]
    plan = []
    for start in range(0, len(groups), groups_per_update):
        rows = [row for group in groups[start:start + groups_per_update] for row in group]
        slots = (len(rows) + world - 1) // world
        rows += [None] * (world * slots - len(rows))
        plan.append([[[] if row is None else [row] for row in rows[rank::world]] for rank in range(world)])
    return plan


def check_behavior(model, updates, pad, device, rollout_count):
    import torch
    import torch.distributed as dist

    totals = torch.zeros(2, device=device, dtype=torch.float32)
    rank = dist.get_rank()
    with torch.no_grad():
        for update in updates:
            for rollouts in update[rank]:
                _, metrics = model(*batch_tensors(rollouts, pad, device))
                totals += metrics
    dist.all_reduce(totals)
    kl, drift = (totals / rollout_count).tolist()
    return dict(approximate_kl=kl, absolute_logprob_drift=drift, checked_rollouts=rollout_count)


def run(args, config):
    import torch
    import torch.distributed as dist

    pin = config['assets']['C-s1']
    repo, revision = pin
    if args.snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision):
        raise ValueError('Recovery requires the exact cached sparse model config')
    epoch_one = foreground_export_identity(args.sft_export, pin, verify_weights=args.rank == 0)
    source = json.loads((args.samples / 'summary.json').read_bytes())
    if (epoch_one['foreground_update'] != 359 or source.get('logprobs_mode') != 'processed_logprobs'
            or any(source.get(key) != value for key, value in epoch_one.items())):
        raise ValueError('Recovery rollouts must match the exact Gate C SFT export and sampling policy')
    rows = pinned_rows(args.samples / 'continuations.jsonl', source['continuations_sha256'])
    reviews = [json.loads(line) for line in args.reviews.read_bytes().splitlines()] if args.reviews else []
    rollouts, counts = build(rows, prefix_count=source['prefixes'], samples_per_prefix=source['samples_per_prefix'],
                             reviews=reviews)
    if not rollouts:
        raise ValueError('No fully scored recovery group with different outcomes')
    updates = update_plan(rollouts, args.world, args.groups_per_update)
    model_type = json.loads((args.snapshot / 'config.json').read_bytes())['text_config']['model_type']
    verify_qwen_delta_kernel(config['qwen_delta_kernel'], model_type)

    device = torch.device('cuda', 0 if torch.cuda.device_count() == 1 else args.local_rank)
    torch.cuda.set_device(device)
    warned = False

    def timeout_warning(_number, _frame):
        nonlocal warned
        warned = True

    previous = signal.signal(signal.SIGUSR1, timeout_warning)
    try:
        dist.init_process_group('nccl', rank=args.rank, world_size=args.world, device_id=device)
        torch.manual_seed(281126 + args.rank)
        objective = partial(qwen_recovery_loss, temperature=EXPLORATION['temperature'],
                            clip=args.clip, kl_weight=args.kl_weight)
        model, pad = prepare_qwen(args.snapshot, device, args.world, load_base=args.resume is None,
                                  activation_checkpointing=True, objective=objective, weights_export=args.sft_export)
        model.eval()
        identity = dict(model=pin, config_sha256=file_hash(args.snapshot / 'config.json'),
                        continuations_sha256=source['continuations_sha256'],
                        review_sha256=file_hash(args.reviews) if args.reviews else None,
                        learning_rate=args.lr, clip=args.clip, kl_weight=args.kl_weight,
                        groups_per_update=args.groups_per_update, parity_limit=args.parity_limit,
                        **epoch_one)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(updates))
        if args.resume:
            parity = json.loads((args.resume.parent / 'behavior-parity.json').read_bytes())
            if parity.get('passed') is not True or parity.get('checked_rollouts') != len(rollouts):
                raise ValueError('Recovery checkpoint is missing its original served-policy parity result')
            completed = restore_update_checkpoint(args.resume, model, optimizer, scheduler, identity, device)
        else:
            completed = 0
            parity = check_behavior(model, updates, pad, device, len(rollouts))
            parity['mean_drift_limit'] = args.parity_limit
            parity['passed'] = (math.isfinite(parity['approximate_kl'])
                                and 0 <= parity['absolute_logprob_drift'] <= args.parity_limit)
        if completed >= len(updates):
            raise ValueError('There are no remaining updates in this recovery plan')
        if args.rank == 0:
            args.output.mkdir()
            (args.output / 'run.json').write_text(json.dumps(dict(identity=identity, plan_updates=len(updates),
                                                                  start_update=completed, **counts)) + '\n')
            (args.output / 'behavior-parity.json').write_text(json.dumps(parity) + '\n')
        dist.barrier()
        if not parity['passed']:
            raise ValueError('Frozen trainer probabilities differ from served behavior before any update')
        if args.check_only:
            return

        for completed, update in enumerate(updates[completed:], completed + 1):
            start = time.monotonic()
            metrics = train_update(model, optimizer, update, pad, device)
            scheduler.step()
            stop = torch.tensor(int(warned), dtype=torch.int32, device=device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if args.rank == 0:
                with (args.output / 'metrics.jsonl').open('a') as log:
                    log.write(json.dumps(dict(update=completed, seconds=time.monotonic() - start, **metrics)) + '\n')
            if completed == len(updates) or stop.item():
                checkpoint = save_update_checkpoint(args.output, model, optimizer, scheduler, identity,
                                                    completed, int(os.environ['SLURM_JOB_ID']), device)
                if args.rank == 0:
                    (args.output / 'training-exit.json').write_text(json.dumps(dict(
                        status='complete' if completed == len(updates) else 'checkpointed_for_wall_time',
                        completed_updates=completed, planned_updates=len(updates), checkpoint=checkpoint.name)) + '\n')
                dist.barrier()
                if completed != len(updates):
                    raise SystemExit(75)
                break
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        signal.signal(signal.SIGUSR1, previous)


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('samples', 'snapshot', 'sft_export', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--clip', type=float, default=.2)
    parser.add_argument('--kl-weight', type=float, default=.05)
    parser.add_argument('--parity-limit', type=float, default=.1)
    parser.add_argument('--groups-per-update', type=int, default=4)
    args = parser.parse_args()
    if args.resume and args.check_only:
        parser.error('Behavior parity is measured before the first recovery update')
    if not all(os.environ.get(key) for key in ('SLURM_JOB_ID', 'MASTER_ADDR', 'MASTER_PORT',
                                               'SLURM_PROCID', 'SLURM_LOCALID')):
        parser.error('Run the recovery driver in an allocated Slurm GPU job')
    args.world = int(os.environ.get('SLURM_STEP_NUM_TASKS') or os.environ['SLURM_NTASKS'])
    args.rank, args.local_rank = (int(os.environ[key]) for key in ('SLURM_PROCID', 'SLURM_LOCALID'))
    if args.world not in (8, 16) or not 0 < args.lr or not 0 < args.parity_limit <= .2:
        parser.error('Expected eight or sixteen ranks and bounded probability parity')
    run(args, CONFIG)


if __name__ == '__main__':
    main()
