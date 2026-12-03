"""Load a sealed epoch and run weighted assistant-only Qwen optimizer updates."""
from collections import Counter
from importlib import import_module, metadata
from inspect import getclosurevars, getsourcefile, unwrap
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.retention import file_hash


GH200_DENSE_BF16_FLOPS = 990_000_000_000_000
QWEN_MOE_EXPERT_IMPLEMENTATION = 'grouped_mm'


def verify_qwen_delta_kernel(expected, model_type):
    """Verify the Transformers dispatch used by the selected training architecture."""
    module = {'qwen3_5_text': 'qwen3_5', 'qwen3_5_moe_text': 'qwen3_5_moe'}.get(model_type)
    if module is None:
        raise ValueError('The selected architecture has no qualified Qwen Gated DeltaNet path')
    modeling = import_module(f'transformers.models.{module}.modeling_{module}')

    versions = {}
    for package in expected['versions']:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    if versions != expected['versions']:
        raise ValueError(f'Qwen attention runtime differs from the qualified versions: {versions}')
    dispatch = modeling.torch_chunk_gated_delta_rule
    while dispatch is not None:
        implementation = getclosurevars(dispatch).nonlocals.get('implementation')
        if implementation is not None:
            module = f'{implementation.__module__}.{implementation.__name__}'
            source = getsourcefile(unwrap(implementation))
            if (module == expected['implementation'] and source is not None
                    and file_hash(Path(source)) == expected['source_sha256']):
                return
            break
        dispatch = getattr(dispatch, '__wrapped__', None)
    raise ValueError(f'{model_type} did not select the qualified fused Gated DeltaNet kernel')


def epoch_inputs(archive, plan, world, model_pin):
    """Verify the compiled data, coverage and loss denominators before training."""
    receipt_path = archive / 'summary.json'
    receipt = json.loads(receipt_path.read_bytes())
    schedule = json.loads((plan / 'summary.json').read_bytes())
    if (schedule['compiled_receipt_sha256'] != file_hash(receipt_path) or schedule['world_size'] != world
            or [receipt['model'], receipt['revision']] != list(model_pin)):
        raise ValueError('Epoch plan does not match the compiled data, model or worker count')
    rows = pinned_rows(archive / 'examples.jsonl', receipt['examples_sha256'])
    by_id = {row['id']: row for row in rows}
    if not rows or len(by_id) != len(rows) or len(rows) != receipt['examples']:
        raise ValueError('Compiled training examples are incomplete or repeated')
    weights = receipt['category_loss_weight']
    updates = pinned_rows(plan / 'updates.jsonl', schedule['updates_sha256'])
    steps = schedule['schedule']['microbatches_per_update']
    micro_size = schedule['schedule']['examples_per_microbatch']
    token_limit = schedule['schedule'].get('max_padded_tokens_per_microbatch')
    if (not updates or len(updates) != schedule['updates'] or steps < 1 or micro_size < 1
            or token_limit is not None and (type(token_limit) is not int or token_limit < 2)):
        raise ValueError('Invalid optimizer schedule')
    observed = Counter()
    for index, update in enumerate(updates, 1):
        ranks = update['rank_microbatches']
        if update['update'] != index or len(ranks) != world:
            raise ValueError('Invalid optimizer update layout')
        update_steps = len(ranks[0])
        examples_per_rank = steps * micro_size
        if (not update_steps or any(len(rank) != update_steps for rank in ranks)
                or token_limit is None and update_steps != steps
                or update_steps < steps or examples_per_rank % update_steps
                or any(len(batch) > examples_per_rank // update_steps for rank in ranks for batch in rank)):
            raise ValueError('Invalid optimizer update layout')
        identifiers = [identifier for rank in ranks for batch in rank for identifier in batch]
        if len(identifiers) != update['examples'] or not identifiers or not set(identifiers) <= by_id.keys():
            raise ValueError('Invalid examples in optimizer update')
        if token_limit is not None and any(len(batch) * max(len(by_id[key]['input_ids']) for key in batch) > token_limit
                                           for rank in ranks for batch in rank if batch):
            raise ValueError('Optimizer microbatch exceeds the padded token limit')
        observed.update(identifiers)
        mass = math.fsum(len(by_id[key]['assistant_positions']) * loss_weight(by_id[key], weights) for key in identifiers)
        if mass <= 0 or not math.isclose(update['loss_weight'], mass, rel_tol=1e-12):
            raise ValueError('Optimizer loss denominator differs from compiled targets')
    if observed.keys() != by_id.keys() or any(count != 1 for count in observed.values()):
        raise ValueError('Epoch must assign each example exactly once')
    return by_id, updates, weights


def loss_weight(row, weights):
    weight = weights[row['group']] if row['pool'] == 'curriculum' else 1.0
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('Every real example requires a finite positive loss weight')
    return weight


def update_token_counts(update, examples):
    input_tokens = target_tokens = tensor_tokens = causal_pairs = 0
    for rank in update['rank_microbatches']:
        for batch in rank:
            rows = [examples[key] for key in batch]
            lengths = [len(row['input_ids']) for row in rows]
            input_tokens += sum(lengths)
            causal_pairs += sum(length * (length + 1) // 2 for length in lengths)
            target_tokens += sum(len(row['assistant_positions']) for row in rows)
            tensor_tokens += len(rows) * max(lengths) if rows else 2
    return dict(input_tokens=input_tokens, assistant_target_tokens=target_tokens, tensor_tokens=tensor_tokens,
                causal_pairs=causal_pairs)


def dense_training_flops(counts, decoder_matrix_parameters, head_parameters, attention_width_sum):
    """Count useful projections and causal attention, excluding padding and recomputation."""
    return (6 * decoder_matrix_parameters * counts['input_tokens']
            + 6 * head_parameters * counts['assistant_target_tokens']
            + 12 * attention_width_sum * counts['causal_pairs'])


def qwen_flop_profile(core):
    """Count per-token decoder matrix parameters, including only active routed experts."""
    config = core.config
    if config.model_type not in {'qwen3_5_text', 'qwen3_5_moe_text'}:
        return None
    layers = [(name, parameter) for name, parameter in core.named_parameters() if name.startswith('model.layers.')]
    matrices = sum(parameter.numel() for _, parameter in layers if parameter.ndim == 2)
    if config.model_type == 'qwen3_5_moe_text':
        experts = [parameter for name, parameter in layers
                   if name.endswith(('.mlp.experts.gate_up_proj', '.mlp.experts.down_proj'))]
        if (len(experts) != 2 * len(config.layer_types)
                or not 0 < config.num_experts_per_tok <= config.num_experts
                or any(parameter.ndim != 3 or parameter.shape[0] != config.num_experts for parameter in experts)):
            raise ValueError('Unexpected Qwen MoE expert layout for the FLOP estimate')
        matrices += sum(parameter.numel() // config.num_experts for parameter in experts) * config.num_experts_per_tok
    return dict(decoder_matrix_parameters=matrices, head_parameters=core.lm_head.weight.numel(),
                attention_width_sum=(config.layer_types.count('full_attention')
                                     * config.num_attention_heads * config.head_dim))


def batch_tensors(rows, weights, pad, device):
    """Right-pad independent dialogues and give an empty slot a zero-loss forward."""
    import torch

    if not rows:
        ids = torch.full((1, 2), pad, dtype=torch.long, device=device)
        return ids, torch.ones_like(ids), torch.zeros_like(ids, dtype=torch.float32)
    width = max(len(row['input_ids']) for row in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    supervised = torch.zeros_like(ids, dtype=torch.float32)
    for index, row in enumerate(rows):
        size = len(row['input_ids'])
        ids[index, :size] = torch.tensor(row['input_ids'], dtype=torch.long)
        attention[index, :size] = 1
        supervised[index, row['assistant_positions']] = loss_weight(row, weights)
    return ids.to(device), attention.to(device), supervised.to(device)


def qwen_assistant_loss(language_model):
    import torch
    from torch.nn import functional as F

    class AssistantLoss(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.language_model = model

        def forward(self, ids, attention, weights):
            keep = weights[:, 1:] > 0
            features = self.language_model.model(input_ids=ids, attention_mask=attention,
                                                use_cache=False).last_hidden_state
            logits = self.language_model.lm_head(features[:, :-1][keep])
            labels = ids[:, 1:][keep]
            losses = F.cross_entropy(logits.float(), labels, reduction='none')
            return (losses * weights[:, 1:][keep]).sum()

    return AssistantLoss(language_model)


def train_update(model, optimizer, update, examples, weights, pad, device, rank):
    """Perform an FSDP update using the same global denominator on every worker."""
    import torch
    import torch.distributed as dist

    ranks = update['rank_microbatches']
    batches = ranks[rank]
    denominator = update['loss_weight']
    total = torch.zeros((), dtype=torch.float32, device=device)
    optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(batches):
        # At 16 ranks keep decoder gradients sharded after each microbatch.
        # The root still defers its small embedding and output-head reduction.
        model.set_requires_gradient_sync(index == len(batches) - 1, recurse=len(ranks) != 16)
        args = batch_tensors([examples[key] for key in batch], weights, pad, device)
        loss = model(*args)
        total += loss.detach()
        (loss * (len(ranks) / denominator)).backward()
    # FSDP2 has reduce-scattered these gradients onto disjoint parameter shards.
    # Measure the shards without materializing full gradients or modifying them.
    gradients = [parameter.grad.to_local() for parameter in model.parameters()
                 if parameter.grad is not None]
    local_norm = torch.nn.utils.get_total_norm(gradients).to(device=device, dtype=torch.float32)
    metrics = torch.stack((total, local_norm.square()))
    dist.all_reduce(metrics)
    loss, norm_squared = metrics.tolist()
    if not math.isfinite(loss):
        raise FloatingPointError('Non-finite global training loss')
    if not math.isfinite(norm_squared):
        raise FloatingPointError('Non-finite global gradient norm')
    optimizer.step()
    return loss / denominator, math.sqrt(norm_squared)


def save_update_checkpoint(output, model, optimizer, scheduler, identity, completed_updates, attempt, device):
    """Publish a full optimizer boundary once every rank has written its state."""
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    if completed_updates < 1 or attempt < 0:
        raise ValueError('Checkpoint requires a completed update and nonnegative attempt')
    rank, world = dist.get_rank(), dist.get_world_size()
    checkpoint = output / f'update-{completed_updates:06d}'
    pending = output / f'.{checkpoint.name}-{attempt}.incomplete'
    setup = [None]
    if rank == 0:
        try:
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
            pending.mkdir()
        except OSError as error:
            setup[0] = str(error)
    dist.broadcast_object_list(setup, src=0, device=device)
    if setup[0] is not None:
        raise OSError(setup[0])
    options = StateDictOptions(ignore_frozen_params=True, strict=False) if identity.get('lora') else None
    weights, moments = get_state_dict(model, optimizer, options=options)
    dcp.save(dict(model=weights, optimizer=moments), checkpoint_id=pending / 'sharded')
    rng = dict(cpu=torch.get_rng_state())
    if device.type == 'cuda':
        rng['cuda'] = torch.cuda.get_rng_state(device)
    torch.save(rng, pending / f'rng-{rank:02d}.pt')
    dist.barrier()
    if rank == 0:
        metadata = dict(schema=1, world=world, identity=identity, completed_updates=completed_updates,
                        scheduler=scheduler.state_dict(), device_type=device.type)
        (pending / 'progress.json').write_text(json.dumps(metadata, sort_keys=True) + '\n')
        pending.rename(checkpoint)
    dist.barrier()
    return checkpoint


def restore_update_checkpoint(checkpoint, model, optimizer, scheduler, identity, device):
    """Restore state and return the committed update cursor on the same lineage."""
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

    if checkpoint.name.endswith('.incomplete'):
        raise ValueError('Only published optimizer checkpoints can be restored')
    metadata = json.loads((checkpoint / 'progress.json').read_bytes())
    rank, world = dist.get_rank(), dist.get_world_size()
    completed = metadata['completed_updates']
    if (metadata['schema'] != 1 or completed < 1 or checkpoint.name != f'update-{completed:06d}'
            or metadata['world'] != world or metadata['identity'] != identity or metadata['device_type'] != device.type
            or not (checkpoint / 'sharded/.metadata').is_file()
            or {path.name for path in checkpoint.glob('rng-*.pt')} != {f'rng-{index:02d}.pt' for index in range(world)}):
        raise ValueError('Checkpoint does not match the run lineage and complete rank inventory')
    options = StateDictOptions(ignore_frozen_params=True, strict=False) if identity.get('lora') else None
    weights, moments = get_state_dict(model, optimizer, options=options)
    state = dict(model=weights, optimizer=moments)
    dcp.load(state, checkpoint_id=checkpoint / 'sharded')
    set_state_dict(model, optimizer, model_state_dict=state['model'], optim_state_dict=state['optimizer'],
                   options=options)
    scheduler.load_state_dict(metadata['scheduler'])
    rng = torch.load(checkpoint / f'rng-{rank:02d}.pt', map_location='cpu', weights_only=True)
    torch.set_rng_state(rng['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(rng['cuda'], device)
    return completed


def validate_training_admission(archive, admission, model_pin):
    receipt = json.loads(admission.read_bytes())
    if (receipt.get('schema') != 'duplex-v2-training-admission-v1'
            or receipt.get('training_admitted') is not True or receipt.get('selected_s1') != list(model_pin)
            or receipt.get('compiled_receipt_sha256') != file_hash(archive / 'summary.json')):
        raise ValueError('Training requires an admitted corpus and selected S1 for the exact compiled examples')


def export_foreground(checkpoint, snapshot, output, model_pin):
    """Export a published optimizer checkpoint as a standalone BF16 text model."""
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open
    from safetensors.torch import save_file

    if output.exists():
        raise FileExistsError(output)
    progress_path = checkpoint / 'progress.json'
    progress = json.loads(progress_path.read_bytes())
    identity = progress['identity']
    completed = progress['completed_updates']
    repo, revision = model_pin
    if (progress['schema'] != 1 or completed < 1 or checkpoint.name != f'update-{completed:06d}'
            or identity['model'] != list(model_pin) or identity['config_sha256'] != file_hash(snapshot / 'config.json')
            or snapshot.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision)
            or {path.name for path in checkpoint.glob('rng-*.pt')} !=
            {f'rng-{rank:02d}.pt' for rank in range(progress['world'])}):
        raise ValueError('Expected a published checkpoint matching the pinned foreground snapshot')

    config = json.loads((snapshot / 'config.json').read_bytes())['text_config']
    architecture = {'qwen3_5_text': 'Qwen3_5ForCausalLM',
                    'qwen3_5_moe_text': 'Qwen3_5MoeForCausalLM'}.get(config['model_type'])
    if architecture is None:
        raise ValueError('Unsupported foreground export architecture')
    config.update(architectures=[architecture], dtype='bfloat16')
    weight_map = json.loads((snapshot / 'model.safetensors.index.json').read_bytes())['weight_map']
    source_groups = {}
    for key, shard in weight_map.items():
        if key.startswith('model.language_model.') or key == 'lm_head.weight':
            if '/' in shard or '\\' in shard or not shard.endswith('.safetensors'):
                raise ValueError('Invalid source shard name')
            source_groups.setdefault(shard, []).append(key)
    reader = dcp.FileSystemReader(checkpoint / 'sharded')
    metadata = reader.read_metadata().state_dict_metadata
    names = {key: key.replace('model.language_model.', 'model.', 1) for keys in source_groups.values() for key in keys}
    lora = identity.get('lora')
    if lora is None:
        expected = {'model.language_model.' + name for name in names.values()}
    else:
        from duplex_v2.sft_lora import adapter_merge_plan, merge_adapter_weight

        merged_targets = adapter_merge_plan(lora)
        if not merged_targets.keys() <= set(names.values()):
            raise ValueError('Adapter plans to merge tensors outside the pinned Qwen inventory')
        keys = {key for pair in merged_targets.values() for key in pair}
        expected = {'model.language_model.' + key for key in keys}
    if not expected or expected != {key for key in metadata if key.startswith('model.')}:
        raise ValueError('Checkpoint text tensor inventory differs from the pinned snapshot')
    if lora is not None:
        saved = {key: metadata['model.language_model.' + key] for key in keys}
        if (any(row.properties.dtype != torch.float32 for row in saved.values())
                or sum(row.size.numel() for row in saved.values()) != lora['trainable_parameters']):
            raise ValueError('Adapter checkpoint has an unexpected dtype or parameter count')
        tensors = {'language_model.' + key: torch.empty(row.size, dtype=torch.float32) for key, row in saved.items()}
        dcp.load({'model': tensors}, storage_reader=reader, no_dist=True)
        adapter = {key: tensors['language_model.' + key] for key in saved}

    with TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}-') as temporary:
        staged = Path(temporary) / 'model'
        staged.mkdir()
        exported, inventory, total_bytes = {}, {}, 0
        for index, (source_name, keys) in enumerate(sorted(source_groups.items()), 1):
            tensors = {}
            with safe_open(snapshot / source_name, framework='pt', device='cpu') as source:
                for key in keys:
                    name = names[key]
                    if lora is not None:
                        value = source.get_tensor(key)
                        if value.dtype != torch.bfloat16:
                            raise ValueError(f'Base Qwen tensor {name} differs from its pinned BF16 dtype')
                        deltas = [adapter[item] for item in merged_targets.get(name, ())]
                        tensors['language_model.' + name] = merge_adapter_weight(value, deltas, lora) if deltas else value
                        continue
                    saved = metadata['model.language_model.' + name]
                    original = source.get_slice(key)
                    if list(saved.size) != original.get_shape() or saved.properties.dtype != torch.float32:
                        raise ValueError(f'Checkpoint tensor shape or master dtype differs for {name}')
                    tensors['language_model.' + name] = torch.empty(saved.size, dtype=torch.float32)
            if lora is None:
                dcp.load({'model': tensors}, storage_reader=reader, no_dist=True)
            shard = f'model-{index:05d}-of-{len(source_groups):05d}.safetensors'
            weights = {key.removeprefix('language_model.'): tensor.to(torch.bfloat16)
                       for key, tensor in tensors.items()}
            save_file(weights, staged / shard, metadata={'format': 'pt'})
            total_bytes += sum(tensor.nbytes for tensor in weights.values())
            exported.update(dict.fromkeys(weights, shard))
            inventory[shard] = file_hash(staged / shard)
        for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json'):
            copyfile(snapshot / name, staged / name)
            inventory[name] = file_hash(staged / name)
        if lora is not None:
            from transformers import AutoTokenizer
            from duplex_v2.foreground_contract import prepare_action_tokens, action_token_ids

            tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
            action_tokens = prepare_action_tokens(tokenizer, config['vocab_size'])
            if action_tokens != identity['foreground_contract']['action_tokens']:
                raise ValueError('The export action tokenizer differs from the admitted training contract')
            augmented = Path(temporary) / 'tokenizer'
            tokenizer.save_pretrained(augmented)
            for name in ('tokenizer.json', 'tokenizer_config.json'):
                copyfile(augmented / name, staged / name)
                inventory[name] = file_hash(staged / name)
            reloaded = AutoTokenizer.from_pretrained(staged, local_files_only=True)
            if (action_token_ids(reloaded) != action_tokens
                    or json.loads(reloaded.backend_tokenizer.to_str()) !=
                    json.loads(tokenizer.backend_tokenizer.to_str())):
                raise ValueError('Saved action tokenizer did not preserve the trained embedding rows')
        (staged / 'config.json').write_text(json.dumps(config, sort_keys=True) + '\n')
        (staged / 'model.safetensors.index.json').write_text(
            json.dumps(dict(metadata={'total_size': total_bytes}, weight_map=exported), sort_keys=True) + '\n')
        for name in ('config.json', 'model.safetensors.index.json'):
            inventory[name] = file_hash(staged / name)
        receipt = dict(schema='duplex-v2-foreground-export-v1', identity=identity, completed_updates=completed,
                       checkpoint_progress_sha256=file_hash(progress_path),
                       checkpoint_metadata_sha256=file_hash(checkpoint / 'sharded/.metadata'), files=inventory)
        (staged / 'export-receipt.json').write_text(json.dumps(receipt, sort_keys=True) + '\n')
        staged.rename(output)


def foreground_export_identity(model, model_pin, *, verify_weights=False):
    path = model / 'export-receipt.json'
    receipt = json.loads(path.read_bytes())
    if (receipt['schema'] != 'duplex-v2-foreground-export-v1' or receipt['identity']['model'] != list(model_pin)
            or type(receipt['completed_updates']) is not int or receipt['completed_updates'] < 1):
        raise ValueError('Foreground export targets a different foundation or training lineage')
    if verify_weights:
        files = receipt['files']
        index_name = 'model.safetensors.index.json'
        index = json.loads((model / index_name).read_bytes())
        shards = set(index['weight_map'].values())
        required = {index_name, 'config.json', 'tokenizer.json', 'tokenizer_config.json',
                    'chat_template.jinja', 'generation_config.json'}
        if (not shards or shards != {entry.name for entry in model.glob('*.safetensors')}
                or set(files) != required | shards
                or any(file_hash(model / name) != digest for name, digest in files.items())):
            raise ValueError('Foreground export files differ from their sealed inventory')
    return dict(foreground_export_sha256=file_hash(path), foreground_update=receipt['completed_updates'])


def sft_adapter_reference(checkpoint, export, anchor):
    """Bind the published SFT checkpoint metadata to its serving export."""
    receipt = json.loads((export / 'export-receipt.json').read_bytes())
    progress_path = checkpoint / 'progress.json'
    progress = json.loads(progress_path.read_bytes())
    updates = anchor['foreground_update']
    if (checkpoint.name != f'update-{updates:06d}' or progress.get('schema') != 1
            or progress.get('completed_updates') != updates or receipt['identity'] != progress['identity']
            or not progress['identity'].get('lora')
            or receipt['checkpoint_progress_sha256'] != file_hash(progress_path)
            or receipt['checkpoint_metadata_sha256'] != file_hash(checkpoint / 'sharded/.metadata')):
        raise ValueError('Expected the SFT adapter that produced the frozen reference export')
    return progress['identity']


def prepare_qwen(snapshot, device, world, *, load_base, activation_checkpointing=False,
                 objective=qwen_assistant_loss, weights_export=None, lora=None):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).text_config
    config._attn_implementation = 'sdpa'
    if device.type == 'cuda' and config.model_type == 'qwen3_5_moe_text':
        # An explicit choice makes Transformers reject an unsupported GPU instead of using eager experts.
        config._experts_implementation = QWEN_MOE_EXPERT_IMPLEMENTATION
    with torch.device('meta'):
        core = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
        aliases_by_name = None
        if lora is not None:
            from duplex_v2.sft_lora import install_qwen_lora

            original = {id(parameter): name for name, parameter in core.named_parameters()}
            installed = install_qwen_lora(core, lora['rank'], lora['action_rows'])
            lora.update(installed)
            aliases_by_name = {name: original[id(parameter)] for name, parameter in core.named_parameters()
                               if not parameter.requires_grad}
            if set(aliases_by_name.values()) != set(original.values()):
                raise ValueError('LoRA changed the frozen Qwen tensor inventory')
    model = objective(core)
    mesh = init_device_mesh(device.type, (world,))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    if activation_checkpointing:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        for index, layer in enumerate(core.model.layers):
            core.model.layers[index] = checkpoint_wrapper(layer)
    for layer in core.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    model.to_empty(device=device)
    # These rotary buffers are configured values and are absent from the weights.
    if set(dict(core.named_buffers())) != {'model.rotary_emb.inv_freq', 'model.rotary_emb.original_inv_freq'}:
        raise ValueError('Unexpected nonpersistent Qwen state on the text model')
    with torch.device(device):
        core.model.rotary_emb = type(core.model.rotary_emb)(config)
    if load_base:
        reader = dcp.HuggingFaceStorageReader(path=snapshot if weights_export is None else weights_export)
        metadata = reader.read_metadata().state_dict_metadata
        state = core.state_dict()
        canonical = state if aliases_by_name is None else {alias: state[key] for key, alias in aliases_by_name.items()}
        aliases = {key.replace('model.', 'model.language_model.', 1) if key.startswith('model.') else key: value
                   for key, value in canonical.items()}
        text_keys = {key for key in metadata if key.startswith(('model.language_model.', 'lm_head.'))}
        if weights_export is not None:
            # Standalone exports already use the unprefixed causal model inventory.
            aliases, text_keys = canonical, set(metadata)
        if (aliases.keys() != text_keys or any(value.shape != metadata[key].size
                or metadata[key].properties.dtype != torch.bfloat16 for key, value in aliases.items())):
            raise ValueError('Qwen checkpoint language tensor inventory does not match the text model')
        dcp.load(aliases, storage_reader=reader)
    if lora is not None:
        from duplex_v2.sft_lora import initialise_qwen_lora

        initialise_qwen_lora(core)
    return model, config.eos_token_id


def run_epoch(model, optimizer, scheduler, updates, examples, weights, pad, device, *,
              completed, output, identity, attempt, checkpoint_every, warned, profile=None, profile_kind='dense'):
    """Finish an optimizer boundary together and leave an exact resumable checkpoint on warning."""
    import time
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    is_cuda = device.type == 'cuda'
    model.train()
    for update in updates[completed:]:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        loss, gradient_norm = train_update(model, optimizer, update, examples, weights, pad, device, rank)
        scheduler.step()
        completed = update['update']
        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        # This reduction runs outside the measured update and includes every rank's peak.
        allocated = torch.cuda.max_memory_allocated(device) if is_cuda else 0
        reserved = torch.cuda.max_memory_reserved(device) if is_cuda else 0
        telemetry = torch.tensor([elapsed, allocated, reserved, warned()], dtype=torch.float64, device=device)
        dist.all_reduce(telemetry, op=dist.ReduceOp.MAX)
        elapsed, allocated, reserved, stop = telemetry.tolist()
        if rank == 0:
            counts = update_token_counts(update, examples)
            row = dict(update=completed, loss=loss, gradient_norm=gradient_norm, seconds=elapsed,
                       next_lr=optimizer.param_groups[0]['lr'], **counts,
                       max_rank_cuda_allocated_bytes=int(allocated), max_rank_cuda_reserved_bytes=int(reserved),
                       input_tokens_per_second=counts['input_tokens'] / elapsed)
            if profile is not None:
                useful_flops = dense_training_flops(counts, **profile)
                row.update({f'{profile_kind}_useful_flops': useful_flops,
                            f'{profile_kind}_mfu_estimate': useful_flops / (elapsed * world * GH200_DENSE_BF16_FLOPS)})
            with (output / 'metrics.jsonl').open('a') as log:
                log.write(json.dumps(row) + '\n')
        final = completed == len(updates)
        if final or stop or (checkpoint_every is not None and completed % checkpoint_every == 0):
            checkpoint = save_update_checkpoint(output, model, optimizer, scheduler, identity, completed, attempt, device)
        if final or stop:
            exit_error = [None]
            if rank == 0:
                outcome = dict(status='complete' if final else 'checkpointed_for_wall_time',
                               completed_updates=completed, planned_updates=len(updates), checkpoint=checkpoint.name)
                try:
                    (output / 'training-exit.json').write_text(json.dumps(outcome) + '\n')
                except OSError as error:
                    exit_error[0] = str(error)
            # No worker may exit with status 75 before rank zero has published the cursor.
            dist.broadcast_object_list(exit_error, src=0, device=device)
            if exit_error[0] is not None:
                raise OSError(exit_error[0])
            return not final


def sft_optimizer_groups(model, settings, *, action_lr=None):
    if action_lr is None:
        return [param for param in model.parameters() if param.requires_grad]
    base, actions = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (actions if name.endswith('.action_delta') else base).append(param)
    if not base or not actions:
        raise ValueError('Action learning rate requires both adapter and action_delta parameters')
    return [
        dict(params=base, lr=settings['learning_rate'], weight_decay=settings['weight_decay']),
        dict(params=actions, lr=action_lr, weight_decay=0.0),
    ]


def run_slurm(archive, plan, admission, snapshot, output, model_pin, settings, *, resume=None, checkpoint_every=None,
              activation_checkpointing=False, delta_kernel=None, lora_rank=None, action_lr=None):
    """Train the selected model for the sealed epoch from a bounded Slurm allocation."""
    validate_training_admission(archive, admission, model_pin)
    if not all(os.environ.get(key) for key in ('SLURM_JOB_ID', 'MASTER_ADDR', 'MASTER_PORT')):
        raise ValueError('Qwen training requires a Slurm allocation and rendezvous address')
    model_name, revision = model_pin
    if snapshot.resolve().parts[-3:] != ('models--' + model_name.replace('/', '--'), 'snapshots', revision):
        raise ValueError('Expected the pinned Qwen checkpoint in the shared cache')
    rank = int(os.environ['SLURM_PROCID'])
    world = int(os.environ.get('SLURM_STEP_NUM_TASKS') or os.environ['SLURM_NTASKS'])
    if world not in settings['world_sizes'] or checkpoint_every is not None and checkpoint_every < 1:
        raise ValueError('Invalid worker count or checkpoint interval for the SFT run')
    examples, updates, weights = epoch_inputs(archive, plan, world, model_pin)
    lora = None
    if lora_rank is not None:
        from duplex_v2.foreground_contract import BACKCHANNEL, WAIT

        data = json.loads((archive / 'summary.json').read_bytes())
        admitted = json.loads(admission.read_bytes())
        contract = data.get('foreground_contract')
        if not (type(contract) is dict and contract == admitted.get('foreground_contract')
                and contract.get('version') == 1 and contract.get('action_tokens') ==
                {WAIT: 248077, BACKCHANNEL: 248078} and world in (4, 8) and 16 <= lora_rank <= 32
                and 2e-5 <= settings['learning_rate'] <= 5e-5):
            raise ValueError('LoRA requires the admitted shared foreground contract, 4–8 GPUs and the pinned LR band')
        lora = dict(rank=lora_rank, action_rows=[248077, 248078])
    if action_lr is not None:
        if lora_rank is None or not 0 < action_lr <= 1e-2:
            raise ValueError('Action learning rate requires LoRA SFT and a bounded positive step size')
        settings = dict(settings, action_learning_rate=action_lr)
    identity = dict(model=list(model_pin), config_sha256=file_hash(snapshot / 'config.json'),
                    admission_sha256=file_hash(admission), plan_sha256=file_hash(plan / 'summary.json'),
                    training_settings=settings)
    if world == 16:
        identity['gradient_accumulation'] = 'root_no_sync_with_sharded_decoder_gradients'
    model_type = json.loads((snapshot / 'config.json').read_bytes())['text_config']['model_type']
    if model_type == 'qwen3_5_moe_text':
        identity['expert_implementation'] = QWEN_MOE_EXPERT_IMPLEMENTATION
    if activation_checkpointing:
        identity['activation_checkpointing'] = True
    if delta_kernel is not None:
        verify_qwen_delta_kernel(delta_kernel, model_type)
        identity['moe_kernel' if model_type == 'qwen3_5_moe_text' else 'dense_kernel'] = delta_kernel
    import signal
    import torch
    import torch.distributed as dist

    local = 0 if torch.cuda.device_count() == 1 else int(os.environ['SLURM_LOCALID'])
    device = torch.device('cuda', local)
    torch.cuda.set_device(device)
    wall_time_warning = False

    def request_wall_time_checkpoint(_signal, _frame):
        nonlocal wall_time_warning
        wall_time_warning = True

    previous_handler = signal.signal(signal.SIGUSR1, request_wall_time_checkpoint)
    try:
        dist.init_process_group('nccl', rank=rank, world_size=world, device_id=device)
        torch.manual_seed(settings['seed'] + (rank if lora is None else 0))
        model, pad = prepare_qwen(snapshot, device, world, load_base=lora is not None or resume is None,
                                  activation_checkpointing=activation_checkpointing, lora=lora)
        if lora is not None:
            identity['lora'] = lora
            identity['foreground_contract'] = contract
            torch.manual_seed(settings['seed'] + rank)
        core = model.language_model
        gpu = torch.cuda.get_device_name(device)
        profile = qwen_flop_profile(core) if 'GH200' in gpu else None
        profile_kind = 'moe' if core.config.model_type == 'qwen3_5_moe_text' else 'dense'
        optimizer = torch.optim.AdamW(sft_optimizer_groups(model, settings, action_lr=action_lr),
                                      lr=settings['learning_rate'],
                                      weight_decay=settings['weight_decay'], fused=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(updates))
        completed = restore_update_checkpoint(resume, model, optimizer, scheduler, identity, device) if resume else 0
        if completed >= len(updates):
            raise ValueError('There are no remaining optimizer updates')
        error = [None]
        if rank == 0:
            try:
                output.mkdir(exist_ok=False)
                (output / 'run.json').write_text(json.dumps(dict(
                    identity=identity, start_update=completed, gpu=gpu,
                    **{f'{profile_kind}_flop_profile': profile},
                    dense_bf16_peak_flops_per_gpu=GH200_DENSE_BF16_FLOPS if profile is not None else None,
                )) + '\n')
            except OSError as failure:
                error[0] = str(failure)
        dist.broadcast_object_list(error, src=0, device=device)
        if error[0] is not None:
            raise OSError(error[0])
        paused = run_epoch(model, optimizer, scheduler, updates, examples, weights, pad, device,
                           completed=completed, output=output, identity=identity, attempt=int(os.environ['SLURM_JOB_ID']),
                           checkpoint_every=checkpoint_every, warned=lambda: wall_time_warning,
                           profile=profile, profile_kind=profile_kind)
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            signal.signal(signal.SIGUSR1, previous_handler)
    if paused:
        raise SystemExit(75)
