"""Pack a promoted LoRA with its lossless BF16 export and verify a fresh restore."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2 import bf16_delta
from duplex_v2.retention import file_hash
from duplex_v2.sft_train import foreground_export_identity


def extract_adapter(checkpoint, export, pin):
    import torch
    import torch.distributed.checkpoint as dcp

    from duplex_v2.sft_lora import adapter_merge_plan

    identity = foreground_export_identity(export, pin)
    receipt = json.loads((export / 'export-receipt.json').read_bytes())
    progress_path = checkpoint / 'progress.json'
    progress = json.loads(progress_path.read_bytes())
    storage = checkpoint / 'sharded'
    update = identity['foreground_update']
    if (progress['schema'] != 1 or progress['identity'] != receipt['identity']
            or progress['completed_updates'] != update or checkpoint.name != f'update-{update:06d}'
            or receipt['checkpoint_progress_sha256'] != file_hash(progress_path)
            or receipt['checkpoint_metadata_sha256'] != file_hash(storage / '.metadata')):
        raise ValueError('Adapter checkpoint is not the source of this BF16 export')
    lora = receipt['identity']['lora']
    expected = {name for pair in adapter_merge_plan(lora).values() for name in pair}
    reader = dcp.FileSystemReader(storage)
    prefix = 'model.language_model.'
    saved = {key.removeprefix(prefix): row for key, row in reader.read_metadata().state_dict_metadata.items()
             if key.startswith('model.')}
    if (set(saved) != expected or any(row.properties.dtype != torch.float32 for row in saved.values())
            or sum(row.size.numel() for row in saved.values()) != lora['trainable_parameters']):
        raise ValueError('Published checkpoint does not contain the exact FP32 adapter inventory')
    tensors = {'language_model.' + name: torch.empty(row.size, dtype=torch.float32) for name, row in saved.items()}
    dcp.load({'model': tensors}, storage_reader=reader, no_dist=True)
    return {name.removeprefix('language_model.'): value for name, value in tensors.items()}


def _bf16_max_ulp(actual, wanted):
    import torch

    if actual.shape != wanted.shape or actual.dtype != wanted.dtype:
        raise ValueError('Merged tensor shape or dtype changed')
    if not torch.isfinite(actual).all() or not torch.isfinite(wanted).all():
        raise ValueError('Merged tensor contains non-finite values')
    a16 = actual.view(torch.int16).to(torch.int32) & 0xFFFF
    w16 = wanted.view(torch.int16).to(torch.int32) & 0xFFFF
    a_ord = torch.where((a16 & 0x8000) != 0, 0x8000 - (a16 & 0x7FFF), a16 + 0x8000)
    w_ord = torch.where((w16 & 0x8000) != 0, 0x8000 - (w16 & 0x7FFF), w16 + 0x8000)
    return int((a_ord - w_ord).abs().max().item())


def verify_merge(adapter, base, export, pin, *, max_ulp=0):
    """Check every adapted BF16 tensor against an independent merge from the compact adapter."""
    from safetensors import safe_open
    import torch

    from duplex_v2.sft_lora import adapter_merge_plan, merge_adapter_weight

    identity = foreground_export_identity(export, pin, verify_weights=True)
    lora = json.loads((export / 'export-receipt.json').read_bytes())['identity']['lora']
    merges = adapter_merge_plan(lora)
    base_tensors = bf16_delta.base_index(base, pin)
    index = json.loads((export / 'model.safetensors.index.json').read_bytes())['weight_map']
    with ExitStack() as stack:
        adapter_file = stack.enter_context(safe_open(adapter, framework='pt', device='cpu'))
        names = {name for pair in merges.values() for name in pair}
        if set(adapter_file.keys()) != names or adapter_file.metadata() != {'format': 'pt'}:
            raise ValueError('Compact adapter tensor inventory changed')
        tensors = {name: adapter_file.get_tensor(name) for name in names}
        if (any(value.dtype != torch.float32 for value in tensors.values())
                or sum(value.numel() for value in tensors.values()) != lora['trainable_parameters']):
            raise ValueError('Unexpected compact adapter dtype or parameter count')
        readers = {}
        observed_max_ulp = 0
        for name, components in merges.items():
            original = name.replace('model.', 'model.language_model.', 1) if name.startswith('model.') else name
            original_path, *_ = base_tensors[original]
            candidate_path = export / index[name]
            for path in (original_path, candidate_path):
                if path not in readers:
                    readers[path] = stack.enter_context(safe_open(path, framework='pt', device='cpu'))
            source = readers[original_path].get_tensor(original)
            # The action-row merge mutates its input. Do not mutate a mapped source.
            if len(components) == 1:
                source = source.clone()
            actual = merge_adapter_weight(source, [tensors[key] for key in components], lora)
            wanted = readers[candidate_path].get_tensor(name)
            if actual.dtype != wanted.dtype:
                raise ValueError(f'Compact adapter does not reproduce exact export tensor {name}')
            if max_ulp > 0 and actual.dtype == torch.bfloat16:
                ulp = _bf16_max_ulp(actual, wanted)
                observed_max_ulp = max(observed_max_ulp, ulp)
                if ulp > max_ulp:
                    raise ValueError(f'Compact adapter exceeds {max_ulp} BF16 ULP on {name} (ulp={ulp})')
            elif not torch.equal(actual, wanted):
                raise ValueError(f'Compact adapter does not reproduce exact export tensor {name}')
    result = dict(**identity, verified_merge_tensors=len(merges))
    if max_ulp > 0:
        result['max_merge_ulp'] = observed_max_ulp
    return result


def pack(checkpoint, export, promotion, base, output, pin):
    from safetensors.torch import save_file

    identity = foreground_export_identity(export, pin)
    promotion_bytes = promotion.read_bytes()
    report = json.loads(promotion_bytes)
    if report.get('automatic_gates_passed') is not True or report.get('candidate') != identity:
        raise ValueError('Pack only the exact candidate that passed all automated gates')
    adapter = extract_adapter(checkpoint, export, pin)
    with bf16_delta.staging(output) as staged:
        path = staged / 'adapter.safetensors'
        save_file(adapter, path, metadata={'format': 'pt'})
        merged = verify_merge(path, base, export, pin)
        delta = bf16_delta.convert('pack', export, base, staged / 'bf16-delta', pin)
        (staged / 'promotion.json').write_bytes(promotion_bytes)
        result = dict(schema='duplex-v2-adapter-milestone-v1', **merged,
                      promotion_sha256=sha256(promotion_bytes).hexdigest(), adapter_sha256=file_hash(path),
                      delta_bytes=delta['bytes'], delta_sha256=file_hash(staged / 'bf16-delta/delta.json'))
        (staged / 'milestone.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def restore(bundle, base, output, pin):
    receipt_path = bundle / 'milestone.json'
    receipt = json.loads(receipt_path.read_bytes())
    adapter = bundle / 'adapter.safetensors'
    delta = bundle / 'bf16-delta'
    if (receipt.get('schema') != 'duplex-v2-adapter-milestone-v1'
            or file_hash(adapter) != receipt['adapter_sha256']
            or file_hash(bundle / 'promotion.json') != receipt['promotion_sha256'] or
            file_hash(delta / 'delta.json') != receipt['delta_sha256']):
        raise ValueError('Recovered milestone differs from its published adapter and delta')
    with bf16_delta.staging(output) as staged:
        bf16_delta.convert('restore', delta, base, staged / 'export', pin)
        merged = verify_merge(adapter, base, staged / 'export', pin, max_ulp=1)
        if any(receipt.get(key) != value for key, value in merged.items() if key != 'max_merge_ulp'):
            raise ValueError('Recovered export does not match the promoted adapter milestone')
        promotion = json.loads((bundle / 'promotion.json').read_bytes())
        identity = {key: merged[key] for key in ('foreground_export_sha256', 'foreground_update')}
        if promotion.get('automatic_gates_passed') is not True or promotion.get('candidate') != identity:
            raise ValueError('Recovered export lacks its promotion evidence')
        result = dict(**merged, milestone_sha256=file_hash(receipt_path),
                      adapter_sha256=receipt['adapter_sha256'], bit_exact=True)
        (staged / 'restore.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    writer = commands.add_parser('pack')
    for name in ('checkpoint', 'export', 'promotion', 'base', 'output'):
        writer.add_argument(name, type=Path)
    reader = commands.add_parser('restore')
    for name in ('bundle', 'base', 'output'):
        reader.add_argument(name, type=Path)
    args = parser.parse_args()
    pin = CONFIG['assets']['C-s1']
    result = (pack(args.checkpoint, args.export, args.promotion, args.base, args.output, pin)
              if args.mode == 'pack' else restore(args.bundle, args.base, args.output, pin))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
