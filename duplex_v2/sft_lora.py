"""Gate C decoder LoRA and sparse deltas for the two foreground action rows."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class ActionEmbedding(nn.Module):
    def __init__(self, base, rows):
        super().__init__()
        self.base = base
        self.rows = rows
        self.action_delta = nn.Parameter(base.weight.new_zeros((len(rows), base.embedding_dim)))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids):
        values = self.base(ids)
        row_numbers = ids - self.rows[0]
        selected = (row_numbers >= 0) & (row_numbers < len(self.rows))
        delta = F.embedding(row_numbers.clamp(0, len(self.rows) - 1), self.action_delta)
        return values + torch.where(selected.unsqueeze(-1), delta.to(values.dtype), 0)


class ActionOutput(nn.Module):
    def __init__(self, base, rows):
        super().__init__()
        self.base = base
        self.rows = rows
        self.action_delta = nn.Parameter(base.weight.new_zeros((len(rows), base.in_features)))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        logits = self.base(hidden)
        start = self.rows[0]
        logits[..., start:start + len(self.rows)] += F.linear(hidden, self.action_delta).to(logits.dtype)
        return logits


def install_qwen_lora(core, rank, action_rows):
    """Adapt all decoder Linear modules and the packed router weight in each layer."""
    from peft import LoraConfig, inject_adapter_in_model

    embedding, head = core.get_input_embeddings(), core.get_output_embeddings()
    rows = tuple(action_rows)
    if (not 16 <= rank <= 32 or len(rows) != 2 or rows[1] != rows[0] + 1 or rows[0] < 0
            or rows[-1] >= min(embedding.num_embeddings, head.out_features)
            or embedding.weight is head.weight or core.config.tie_word_embeddings
            or head.bias is not None or core.config.model_type != 'qwen3_5_moe_text'):
        raise ValueError('Expected untied Qwen MoE action rows and a Gate C LoRA rank')
    linear = [name for name, module in core.named_modules()
              if name.startswith('model.layers.') and isinstance(module, nn.Linear)]
    router = [name for name, param in core.named_parameters()
              if name.startswith('model.layers.') and name.endswith('.mlp.gate.weight') and param.ndim == 2]
    if not linear or len(router) != len(core.model.layers):
        raise ValueError('Expected all Qwen MoE decoder projections and a router per layer')

    # Explicit names exclude the output head and retain the pinned packed expert kernels.
    config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=linear, target_parameters=router,
                        bias='none', lora_dropout=0)
    if inject_adapter_in_model(config, core) is not core:
        raise ValueError('Unexpected adapter injection wrapper')
    core.set_input_embeddings(ActionEmbedding(embedding, rows))
    core.set_output_embeddings(ActionOutput(head, rows))
    trainable = {name: param for name, param in core.named_parameters() if param.requires_grad}
    receipt = dict(rank=rank, alpha=2 * rank, action_rows=list(rows), linear_modules=linear, router_weights=router,
                   trainable_parameters=sum(parameter.numel() for parameter in trainable.values()))
    expected = {param for names in adapter_merge_plan(receipt).values() for param in names}
    if trainable.keys() != expected:
        raise ValueError('Trainable inventory differs from the planned adapter and action rows')
    return receipt


def initialise_qwen_lora(core):
    """Restore no-op initialisation after meta/FSDP materialisation."""
    for name, parameter in core.named_parameters():
        if not parameter.requires_grad:
            continue
        if '.lora_A.' in name:
            bound = 1 / sqrt(parameter.shape[-1])
            nn.init.uniform_(parameter, -bound, bound)
        elif '.lora_B.' in name or name.endswith('.action_delta'):
            nn.init.zeros_(parameter)
        else:
            raise ValueError(f'Unexpected trainable parameter: {name}')


def load_sft_adapter(model, checkpoint, export, installed, model_pin):
    """Start preference updates from the exact served SFT adapter with fresh optimiser state."""
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict

    from duplex_v2.sft_train import foreground_export_identity, sft_adapter_reference

    anchor = foreground_export_identity(export, model_pin)
    data = checkpoint / 'sharded'
    reference = sft_adapter_reference(checkpoint, export, anchor)
    if installed != reference['lora']:
        raise ValueError('Installed LoRA differs from the frozen SFT adapter')

    options = StateDictOptions(ignore_frozen_params=True, strict=False)
    expected = {'language_model.' + name for pair in adapter_merge_plan(installed).values() for name in pair}
    weights = get_model_state_dict(model, options=options)
    reader = dcp.FileSystemReader(data)
    metadata = reader.read_metadata().state_dict_metadata
    saved = {key.removeprefix('model.'): value for key, value in metadata.items() if key.startswith('model.')}
    if (not expected or weights.keys() != expected or saved.keys() != expected
            or any(value.properties.dtype != torch.float32 or value.size != weights[key].shape
                   or weights[key].dtype != torch.float32 for key, value in saved.items())):
        raise ValueError('SFT checkpoint and preference model adapter inventories differ')
    dcp.load({'model': weights}, storage_reader=reader)
    set_model_state_dict(model, weights, options=options)
    return anchor


def merge_action_rows(weight, delta, rows):
    """Merge only action rows into a fresh BF16 shard tensor."""
    start, stop = rows[0], rows[-1] + 1
    if (len(rows) != 2 or stop - start != len(rows) or start < 0 or stop > weight.shape[0]
            or delta.shape != weight[start:stop].shape):
        raise ValueError('Action delta and export rows differ')
    with torch.no_grad():
        weight[start:stop].copy_(weight[start:stop].float() + delta.float())
    return weight


def adapter_merge_plan(lora):
    """Map canonical Qwen weights to their checkpoint adapter tensor names."""
    modules = [*lora['linear_modules'], *(key.removesuffix('.weight') for key in lora['router_weights'])]
    if (len(set(modules)) != len(modules) or not modules
            or any(not name.startswith('model.layers.') for name in modules)
            or not 16 <= lora['rank'] <= 32 or lora['alpha'] != 2 * lora['rank']):
        raise ValueError('Invalid foreground adapter merge inventory')
    pairs = {f'{name}.weight': (f'{name}.lora_A.default.weight', f'{name}.lora_B.default.weight')
             for name in modules}
    return dict(pairs, **{'model.embed_tokens.weight': ('model.embed_tokens.action_delta',),
                          'lm_head.weight': ('lm_head.action_delta',)})


def merge_adapter_weight(base, deltas, lora):
    if len(deltas) == 1:
        return merge_action_rows(base, deltas[0], lora['action_rows'])
    a, b = deltas
    rank = lora['rank']
    if base.ndim != 2 or a.shape != (rank, base.shape[1]) or b.shape != (base.shape[0], rank):
        raise ValueError('Adapter matrix shapes differ from the pinned Qwen projection')
    return torch.addmm(base.float(), b.float(), a.float(), alpha=lora['alpha'] / rank).to(base.dtype)
