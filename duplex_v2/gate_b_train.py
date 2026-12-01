"""Run the clean PersonaPlex Gate B on the admitted Context Spanning scenes."""
from contextlib import nullcontext
from functools import partial
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic


def rank_batches(rows, world, rank, accumulation, seed):
    if not 0 <= rank < world or accumulation < 1 or not rows or len(rows) % (world * accumulation):
        raise ValueError('Use equal complete optimizer batches on every rank')
    shuffled = list(rows)
    Random(seed).shuffle(shuffled)
    local = shuffled[rank::world]
    return [local[start:start + accumulation] for start in range(0, len(local), accumulation)]


def admitted(archive, plan, context, limit):
    report = json.loads((archive / 'summary.json').read_text())
    raw = (archive / 'codes.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (report['codes_sha256'] != sha256(raw).hexdigest() or report['plan_sha256'] != plan
            or report['context_commit'] != context or report['frame_rate'] != 12.5
            or report['optimizer_updates'] != 0 or len(rows) != 500 or report['scenes'] != 500
            or len({row['id'] for row in rows}) != 500 or report['receipt_spans'] != 150
            or report['request_tokens'] != 180 or sum(row['request_tokens'] for row in rows) != 180):
        raise ValueError('Clean training requires the complete pinned Gate B codec export')
    for row in rows:
        if (row['path'] != f"{row['id']}.pt" or Path(row['path']).name != row['path']
                or not 1 <= row['frames'] <= limit or min(row['text_targets'], row['audio_targets']) < 1
                or max(row['text_targets'], row['audio_targets']) > row['frames']):
            raise ValueError('A native scene has an invalid file, mask or Flash context length')
    return rows, report


def load_scene(archive, row, device, ret):
    import torch

    raw = (archive / row['path']).read_bytes()
    if sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(f"Native code digest differs for {row['id']}")
    scene = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
    codes, text, audio = (scene[key] for key in ('codes', 'text_mask', 'audio_mask'))
    if (codes.dtype != torch.long or codes.shape != (17, row['frames'])
            or text.dtype != torch.bool or audio.dtype != torch.bool
            or text.shape != (row['frames'],) or audio.shape != text.shape
            or int(text.sum()) != row['text_targets'] or int(audio.sum()) != row['audio_targets']
            or int((text & (codes[0] == ret)).sum()) != row['request_tokens']):
        raise ValueError(f"Native code layout differs for {row['id']}")
    return (tensor[None].to(device) for tensor in (codes, text, audio))


def objective(output, codes, text_mask, audio_mask, ret, pad, config):
    import torch
    from torch.nn.functional import cross_entropy

    keep = output.text_mask[:, 0] & text_mask
    labels = codes[:, 0][keep]
    logits = output.text_logits[:, 0][keep].float()
    weights = torch.ones_like(labels, dtype=torch.float32)
    weights[labels == ret] = config['ret_weight']
    weights[labels == pad] = config['timeline_weight']
    text = (cross_entropy(logits, labels, reduction='none') * weights).sum() / weights.sum()

    # forward_train has already undone the codec delay. The remaining heads predict user audio.
    assistant = output.mask[:, :8] & audio_mask[:, None]
    acoustic = []
    for head in range(8):
        valid = assistant[:, head]
        acoustic.append(cross_entropy(output.logits[:, head][valid].float(), codes[:, head + 1][valid]))
    audio = (acoustic[0] + 0.02 * sum(acoustic[1:])) / 1.14
    loss = text + config['audio_weight'] * audio
    return loss, torch.stack((loss.detach(), text.detach(), audio.detach()))


def architecture(kwargs):
    import torch
    from contextspan.moshi.models.lm import LMModel

    return LMModel(device='meta', dtype=torch.bfloat16, **dict(kwargs, dep_q=16))


def model_state(checkpoint, kwargs):
    import torch

    released = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    original = released['model']
    state = {key.replace('._orig_mod.', '.'): tensor for key, tensor in original.items()}
    if len(original) != len(state) or 'linears.15.weight' not in state or 'linears.16.weight' in state:
        raise ValueError('Expected the full 16-head Context Spanning release')
    model = architecture(kwargs)
    model.load_state_dict(state, strict=True, assign=True)
    return model


def implementation(native):
    source = Path(native['project_root']) / native['source_paths'][2]
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != native['context_commit'] or subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain']):
        raise ValueError('Expected the clean pinned Context Spanning implementation')
    sys.path.insert(0, str(source))
    return commit


def save_milestone(out, model, optimizer, scheduler, progress, rank):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    epoch = progress['epoch']
    pending = out / f'.epoch-{epoch:02d}.incomplete'
    if rank == 0:
        pending.mkdir()
    dist.barrier()
    weights, optim = get_state_dict(model, optimizer)
    dcp.save({'model': weights, 'optimizer': optim}, checkpoint_id=pending / 'sharded')
    torch.save({'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}, pending / f'rng-{rank:02d}.pt')
    dist.barrier()
    if rank == 0:
        (pending / 'progress.json').write_text(json.dumps(dict(progress, scheduler=scheduler.state_dict())) + '\n')
        pending.rename(out / f'epoch-{epoch:02d}')
    dist.barrier()


def inference_state(shards, model):
    import torch.distributed.checkpoint as dcp

    reader = dcp.FileSystemReader(shards)
    weights = model.state_dict()
    master = {f'lm.{key}': value for key, value in weights.items()}
    inventory = {key.removeprefix('model.') for key in reader.read_metadata().state_dict_metadata
                 if key.startswith('model.')}
    if inventory != master.keys():
        raise ValueError('Sharded checkpoint model differs from the pinned LM')
    dcp.load({'model': master}, storage_reader=reader, no_dist=True)
    return weights


def export_for_inference(archive, out, native, config):
    import torch

    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Export the native weights on Isambard in a CPU allocation')
    commit = implementation(native)
    from contextspan.moshi.models.loaders import _lm_kwargs

    progress = json.loads((archive / 'progress.json').read_text())
    final_update = 500 * config['epochs'] // (config['accumulation'] * config['world'])
    if (progress['context_commit'] != commit or progress['config'] != config or not progress.get('plan_sha256')
            or progress['optimizer_updates'] != final_update or progress['epoch'] != config['epochs']):
        raise ValueError('Expected an immutable completed Gate B training milestone')
    out.mkdir(exist_ok=False)
    weights = inference_state(archive / 'sharded', architecture(_lm_kwargs).to_empty(device='cpu'))
    pending = out / 'model.pt.incomplete'
    torch.save({'model': weights}, pending)
    with pending.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    pending.rename(out / 'model.pt')
    report = dict(source=str(archive), optimizer_updates=final_update, context_commit=commit,
                  plan_sha256=progress['plan_sha256'],
                  codes_sha256=progress['codes_sha256'], voice_sha256=progress['voice_sha256'],
                  model_sha256=digest, dtype='bfloat16')
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def run(archive, out, plan, native, config):
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.nn import Module
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    if not os.environ.get('SLURM_JOB_ID') or int(os.environ.get('WORLD_SIZE', 0)) != config['world']:
        raise ValueError('Use torchrun under the bounded four-GH200 allocation')
    local = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    checkpoint = Path(native['project_root']) / config['checkpoint']
    commit = implementation(native)
    from contextspan.model.sequence_convention import RET_TOKEN_ID, TEXT_PAD
    from contextspan.moshi.models.loaders import _lm_kwargs
    from contextspan.moshi.modules.transformer import StreamingTransformerLayer

    rows, corpus = admitted(archive, plan, commit, _lm_kwargs['context'])
    dist.init_process_group('nccl', device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if rank == 0:
            with checkpoint.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
            if digest != config['checkpoint_sha256']:
                raise ValueError('The Context Spanning checkpoint digest differs')
            out.mkdir(exist_ok=False)
        dist.barrier()
        torch.manual_seed(config['seed'] + rank)

        class WholeScene(Module):
            def __init__(self):
                super().__init__()
                self.lm = model_state(checkpoint, _lm_kwargs).to(dtype=torch.float32).train()

            def forward(self, codes, text_mask, audio_mask):
                return objective(self.lm.forward_train(codes), codes, text_mask, audio_mask,
                                 RET_TOKEN_ID, TEXT_PAD, config)

        model = FSDP(WholeScene(), device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD,
                     use_orig_params=True, limit_all_gathers=True,
                     mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                     auto_wrap_policy=partial(transformer_auto_wrap_policy,
                                              transformer_layer_cls={StreamingTransformerLayer}))
        optimizer = AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'], fused=True)
        accumulation, epochs = config['accumulation'], config['epochs']
        updates_per_epoch = len(rows) // (world * accumulation)
        scheduler = CosineAnnealingLR(optimizer, T_max=updates_per_epoch * epochs, eta_min=config['min_lr'])
        progress = dict(config=config, context_commit=commit, plan_sha256=plan, codes_sha256=corpus['codes_sha256'],
                        voice_sha256=corpus['voice_sha256'], world=world, optimizer_updates=0)
        for epoch in range(1, epochs + 1):
            for batch in rank_batches(rows, world, rank, accumulation, config['seed'] + epoch):
                started = monotonic()
                optimizer.zero_grad(set_to_none=True)
                totals = torch.zeros(4, device=device)
                for index, row in enumerate(batch):
                    data = load_scene(archive, row, device, RET_TOKEN_ID)
                    sync = model.no_sync() if index + 1 < accumulation else nullcontext()
                    with sync, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        loss, metrics = model(*data)
                        (loss / accumulation).backward()
                    totals[:3] += metrics
                    totals[3] += row['frames']
                dist.all_reduce(totals)
                norm = model.clip_grad_norm_(config['grad_clip'])
                if not torch.isfinite(norm) or not torch.isfinite(totals).all():
                    raise FloatingPointError('Non-finite clean training step before optimizer update')
                lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                progress['optimizer_updates'] += 1
                if rank == 0:
                    total, text, audio = (totals[:3] / (world * accumulation)).tolist()
                    print(json.dumps(dict(update=progress['optimizer_updates'], lr=lr, loss=total, text=text,
                                          audio=audio, grad_norm=float(norm), frames=int(totals[3]),
                                          step_seconds=round(monotonic() - started, 3))), flush=True)
        progress['epoch'] = epochs
        save_milestone(out, model, optimizer, scheduler, progress, rank)
    finally:
        dist.destroy_process_group()
