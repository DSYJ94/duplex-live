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
                                 save_update_checkpoint, sft_adapter_reference, verify_qwen_delta_kernel)


def update_plan(rollouts, world, groups_per_update):
    """Keep every comparison group together and run matching FSDP forward slots."""
    if world < 1 or groups_per_update < 1:
        raise ValueError('Recovery update plan requires positive rank and group counts')
    by_prefix = defaultdict(list)
    for row in rollouts:
        by_prefix[row['scene_id'], row['prefix_sha256'], row.get('prefix_identity', '')].append(row)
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

    labels = sorted({row.get('label', 'recovery') for update in updates
                     for batches in update for rollouts in batches for row in rollouts})
    indices = {label: index for index, label in enumerate(labels)}
    totals = torch.zeros((len(labels), 3), device=device, dtype=torch.float32)
    rank = dist.get_rank()
    with torch.no_grad():
        for update in updates:
            for rollouts in update[rank]:
                _, metrics = model(*batch_tensors(rollouts, pad, device))
                if rollouts:
                    index = indices[rollouts[0].get('label', 'recovery')]
                    totals[index, :2] += metrics
                    totals[index, 2] += 1
    dist.all_reduce(totals)
    if int(totals[:, 2].sum().item()) != rollout_count:
        raise ValueError('Frozen policy parity did not check every rollout')
    kl, drift = (totals.sum(0)[:2] / rollout_count).tolist()
    by_action = {label: dict(approximate_kl=values[0] / values[2],
                             absolute_logprob_drift=values[1] / values[2], checked_rollouts=int(values[2]))
                 for label, values in zip(labels, totals.tolist(), strict=True)}
    return dict(approximate_kl=kl, absolute_logprob_drift=drift, checked_rollouts=rollout_count, by_action=by_action)


def verify_snapshot(snapshot, pin):
    repo, revision = pin
    if snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision):
        raise ValueError('Recovery requires the exact cached sparse model config')


def preference_inputs(args, anchor):
    from duplex_v2.preference_admission import admitted_inputs

    reference = sft_adapter_reference(args.sft_adapter, args.sft_export, anchor)
    if reference['config_sha256'] != file_hash(args.snapshot / 'config.json'):
        raise ValueError('Preference base config differs from the admitted SFT run')
    rollouts, counts = admitted_inputs(args.samples, args.preference_admission, anchor)
    return rollouts, counts, reference


def preflight(args, config):
    """Verify preference lineage and size the distributed pass without model loads."""
    pin = config['assets']['C-s1']
    verify_snapshot(args.snapshot, pin)
    anchor = foreground_export_identity(args.sft_export, pin)
    rollouts, counts, reference = preference_inputs(args, anchor)
    updates = update_plan(rollouts, args.preflight_world, args.groups_per_update)
    slots = sum(len(update[0]) for update in updates)
    receipt = dict(schema='duplex-v2-preference-training-preflight-v1', **anchor,
                   admission_sha256=file_hash(args.preference_admission), rollouts_sha256=counts['rollouts_sha256'],
                   lora_rank=reference['lora']['rank'], rank_count=args.preflight_world,
                   groups_per_update=args.groups_per_update, planned_updates=len(updates),
                   rollouts=len(rollouts), padded_forward_slots_per_rank=slots,
                   max_sequence_tokens=max(len(decision['input_ids']) for row in rollouts
                                           for decision in row['decisions']),
                   distributed_parity_verified=False)
    with args.output.open('x') as out:
        out.write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


def run(args, config):
    import torch
    import torch.distributed as dist

    pin = config['assets']['C-s1']
    verify_snapshot(args.snapshot, pin)
    epoch_one = foreground_export_identity(args.sft_export, pin, verify_weights=args.rank == 0)
    lora = None
    if args.sft_adapter is not None:
        rollouts, counts, reference = preference_inputs(args, epoch_one)
        installed = reference['lora']
        lora = dict(rank=installed['rank'], action_rows=installed['action_rows'])
        lineage = dict(preference_admission_sha256=file_hash(args.preference_admission),
                       rollouts_sha256=counts['rollouts_sha256'], foreground_contract=reference['foreground_contract'])
    else:
        source = json.loads((args.samples / 'summary.json').read_bytes())
        if (epoch_one['foreground_update'] != 359 or source.get('logprobs_mode') != 'processed_logprobs'
                or any(source.get(key) != value for key, value in epoch_one.items())):
            raise ValueError('Recovery rollouts must match the exact Gate C SFT export and sampling policy')
        rows = pinned_rows(args.samples / 'continuations.jsonl', source['continuations_sha256'])
        reviews = [json.loads(line) for line in args.reviews.read_bytes().splitlines()] if args.reviews else []
        rollouts, counts = build(rows, prefix_count=source['prefixes'], samples_per_prefix=source['samples_per_prefix'],
                                 reviews=reviews)
        lineage = dict(continuations_sha256=source['continuations_sha256'],
                       review_sha256=file_hash(args.reviews) if args.reviews else None)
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
        model, pad = prepare_qwen(args.snapshot, device, args.world, load_base=lora is not None or args.resume is None,
                                  activation_checkpointing=True, objective=objective,
                                  weights_export=args.sft_export if lora is None else None, lora=lora)
        if lora is not None:
            from duplex_v2.sft_lora import load_sft_adapter

            if lora != installed:
                raise ValueError('Preference optimiser changed the trained adapter inventory')
            if args.resume is None:
                load_sft_adapter(model, args.sft_adapter, args.sft_export, lora, pin)
            lineage['lora'] = lora
        model.eval()
        identity = dict(model=pin, config_sha256=file_hash(args.snapshot / 'config.json'),
                        learning_rate=args.lr, clip=args.clip, kl_weight=args.kl_weight,
                        groups_per_update=args.groups_per_update, parity_limit=args.parity_limit,
                        **epoch_one, **lineage)
        params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if lora is not None and sum(parameter.numel() for parameter in params) != lora['trainable_parameters']:
            raise ValueError('Preference optimiser includes weights outside the SFT adapter')
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(updates))
        if args.resume:
            parity = json.loads((args.resume.parent / 'behavior-parity.json').read_bytes())
            if (parity.get('passed') is not True or parity.get('checked_rollouts') != len(rollouts)
                    or lora is not None and parity.get('admission_sha256') != lineage['preference_admission_sha256']):
                raise ValueError('Recovery checkpoint is missing its original served-policy parity result')
            completed = restore_update_checkpoint(args.resume, model, optimizer, scheduler, identity, device)
        else:
            completed = 0
            parity = check_behavior(model, updates, pad, device, len(rollouts))
            parity['mean_drift_limit'] = args.parity_limit
            if lora is not None:
                parity['admission_sha256'] = lineage['preference_admission_sha256']
            checks = [parity, *parity['by_action'].values()] if lora is not None else [parity]
            parity['passed'] = all(math.isfinite(row['approximate_kl'])
                                   and 0 <= row['absolute_logprob_drift'] <= args.parity_limit for row in checks)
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
            finished = completed == len(updates) or bool(stop.item())
            if finished or lora is not None and completed % 20 == 0:
                checkpoint = save_update_checkpoint(args.output, model, optimizer, scheduler, identity,
                                                    completed, int(os.environ['SLURM_JOB_ID']), device)
            if finished:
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
    parser.add_argument('--sft-adapter', type=Path)
    parser.add_argument('--preference-admission', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--preflight-world', type=int, choices=(4, 8),
                        help='Write a CPU metadata and batch-plan receipt for this GPU rank count')
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--clip', type=float, default=.2)
    parser.add_argument('--kl-weight', type=float, default=.05)
    parser.add_argument('--parity-limit', type=float, default=.1)
    parser.add_argument('--groups-per-update', type=int, default=4)
    args = parser.parse_args()
    if args.resume and args.check_only:
        parser.error('Behavior parity is measured before the first recovery update')
    if (args.sft_adapter is None) != (args.preference_admission is None) or args.sft_adapter and args.reviews:
        parser.error('Adapter preference runs need an SFT checkpoint and sealed admission')
    if args.preflight_world is not None:
        if args.sft_adapter is None or args.resume or args.check_only:
            parser.error('Preference preflight requires fresh admitted adapter inputs')
        preflight(args, CONFIG)
        return
    if not all(os.environ.get(key) for key in ('SLURM_JOB_ID', 'MASTER_ADDR', 'MASTER_PORT',
                                               'SLURM_PROCID', 'SLURM_LOCALID')):
        parser.error('Run the recovery driver in an allocated Slurm GPU job')
    args.world = int(os.environ.get('SLURM_STEP_NUM_TASKS') or os.environ['SLURM_NTASKS'])
    args.rank, args.local_rank = (int(os.environ[key]) for key in ('SLURM_PROCID', 'SLURM_LOCALID'))
    worlds = (4, 8) if args.sft_adapter else (8, 16)
    if args.world not in worlds or not 0 < args.lr or not 0 < args.parity_limit <= .2:
        parser.error('Invalid worker count, learning rate or probability parity bound')
    run(args, CONFIG)


if __name__ == '__main__':
    main()
