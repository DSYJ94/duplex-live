"""Publish the Gate C adapter as canonical BF16 rollout weight updates."""

import argparse
import json
from pathlib import Path

from duplex_v2.retention import file_hash


def rollout_weight_updates(lora, trainable, frozen_weight):
    """Yield vLLM checkpoint-format updates in identical order on every trainer rank.

    The frozen weight reader must always use the original foundation, including when
    the rollout model already has an earlier adapter merged into it.
    """
    import torch
    from torch.distributed.tensor import DTensor

    from duplex_v2.sft_lora import adapter_merge_plan, merge_adapter_weight

    plan = adapter_merge_plan(lora)
    expected = {'language_model.' + name for sources in plan.values() for name in sources}
    if (trainable.keys() != expected
            or any(value.dtype != torch.float32 for value in trainable.values())
            or sum(value.numel() for value in trainable.values()) != lora['trainable_parameters']):
        raise ValueError('Rollout update needs the full FP32 trainer adapter, including the action rows')

    def materialize(value):
        value = value.detach()
        return value.full_tensor() if isinstance(value, DTensor) else value

    for name, sources in sorted(plan.items()):
        with torch.no_grad():
            base = materialize(frozen_weight(name))
            if base.dtype != torch.bfloat16:
                raise ValueError(f'Expected the frozen BF16 foundation weight for {name}')
            deltas = [materialize(trainable['language_model.' + key]).to(base.device) for key in sources]
            # The sparse action merge changes its destination in place.
            result = merge_adapter_weight(base.clone() if len(deltas) == 1 else base, deltas, lora)
        yield name, result


def checkpoint_inventory(checkpoint, export, model_pin):
    """Check the exact checkpoint's adapter metadata against its sealed served export."""
    import torch
    from torch.distributed.checkpoint import FileSystemReader

    from duplex_v2.sft_lora import adapter_merge_plan
    from duplex_v2.sft_train import foreground_export_identity, sft_adapter_reference

    identity = foreground_export_identity(export, model_pin)
    reference = sft_adapter_reference(checkpoint, export, identity)
    lora = reference['lora']
    plan = adapter_merge_plan(lora)
    storage = checkpoint / 'sharded'
    metadata = FileSystemReader(storage).read_metadata().state_dict_metadata
    prefix = 'model.language_model.'
    saved = {key.removeprefix(prefix): value for key, value in metadata.items() if key.startswith('model.')}
    expected = {key for sources in plan.values() for key in sources}
    if (saved.keys() != expected
            or any(value.properties.dtype != torch.float32 for value in saved.values())
            or sum(value.size.numel() for value in saved.values()) != lora['trainable_parameters']):
        raise ValueError('Checkpoint does not contain the exact FP32 rollout adapter inventory')
    index_path = export / 'model.safetensors.index.json'
    config_path = export / 'config.json'
    export_receipt = json.loads((export / 'export-receipt.json').read_bytes())
    if (file_hash(index_path) != export_receipt['files'][index_path.name]
            or file_hash(config_path) != export_receipt['files'][config_path.name]
            or not plan.keys() <= json.loads(index_path.read_bytes())['weight_map'].keys()):
        raise ValueError('Rollout weight targets do not match the sealed standalone export')
    config = json.loads(config_path.read_bytes())
    if config.get('tie_word_embeddings') is not False:
        raise ValueError('Rollout action deltas need untied input and output weights')
    target_elements = 0
    for sources in plan.values():
        if len(sources) == 1:
            if tuple(saved[sources[0]].size) != (len(lora['action_rows']), config['hidden_size']):
                raise ValueError('Action delta shape differs from the exported model')
            target_elements += config['vocab_size'] * config['hidden_size']
        else:
            a, b = (saved[key].size for key in sources)
            if len(a) != 2 or len(b) != 2 or a[0] != lora['rank'] or b[1] != lora['rank']:
                raise ValueError('Projection adapter shape differs from the published rank')
            target_elements += b[0] * a[1]

    return dict(**identity, checkpoint_metadata_sha256=file_hash(storage / '.metadata'),
                trainable_parameters=lora['trainable_parameters'], trainable_tensors=len(saved),
                target_weights=len(plan), router_weights=len(lora['router_weights']), action_rows=lora['action_rows'],
                checkpoint_format_bf16_bytes=target_elements * 2,
                checkpoint_format_targets=sorted(plan))


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = checkpoint_inventory(args.checkpoint, args.export, CONFIG['assets']['C-s1'])
    with args.output.open('x') as output:
        output.write(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
