"""Reward recovery tokens and anchor the policy to its frozen SFT behavior."""


def clipped_terms(current, behavior, advantage, clip, kl_weight, *, reference=None):
    """Return per-token objective, sampled KL estimate and behavior drift."""
    log_ratio = current - behavior.detach()
    ratio = log_ratio.exp()
    weighted = advantage.detach()
    surrogate = (ratio * weighted).minimum(ratio.clamp(1.0 - clip, 1.0 + clip) * weighted)
    # Offline recovery keeps its historical behavior anchor. Online GRPO uses
    # GRPO's k3 reference-to-current likelihood ratio on the sampled tokens.
    kl_log_ratio = log_ratio if reference is None else reference.detach() - current
    divergence = (kl_log_ratio.expm1() - kl_log_ratio).clamp_min(0)
    return -surrogate + kl_weight * divergence, divergence, log_ratio.abs()


def batch_tensors(rollouts, pad, device, *, include_reference=False):
    """Build one row per resumed decision, with equal total weight per rollout."""
    import torch

    decisions = [(decision, rollout) for rollout in rollouts for decision in rollout['decisions']]
    width = max((len(decision['input_ids']) for decision, _ in decisions), default=2)
    shape = max(len(decisions), 1), width
    ids = torch.full(shape, pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    weight = torch.zeros_like(ids, dtype=torch.float32)
    advantage = torch.zeros_like(weight)
    behavior = torch.zeros_like(weight)
    reference = torch.zeros_like(weight) if include_reference else None
    if not decisions:
        attention.fill_(1)
    for index, (decision, rollout) in enumerate(decisions):
        row_ids = decision['input_ids']
        positions = decision['assistant_positions']
        if (not positions or positions[0] < 1 or positions != list(range(positions[0], len(row_ids)))
                or len(positions) != len(decision['behavior_logprobs'])):
            raise ValueError('Recovery loss requires the exact contiguous sampled suffix')
        ids[index, :len(row_ids)] = torch.as_tensor(row_ids)
        attention[index, :len(row_ids)] = 1
        weight[index, positions] = 1.0 / rollout['completion_tokens']
        advantage[index, positions] = rollout['advantage']
        behavior[index, positions] = torch.as_tensor(decision['behavior_logprobs'])
        if reference is not None:
            if len(decision['reference_logprobs']) != len(positions):
                raise ValueError('Reference probabilities must cover the same sampled suffix')
            reference[index, positions] = torch.as_tensor(decision['reference_logprobs'])
    tensors = (ids, attention, weight, advantage, behavior)
    return tuple(tensor.to(device) for tensor in (tensors if reference is None else (*tensors, reference)))


def tempered_logits(language_model, ids, attention, keep, temperature):
    features = language_model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
    return language_model.lm_head(features[keep]).float() / temperature


def sampled_logprobs(language_model, ids, attention, keep, temperature):
    """Score the marked suffix using the same tempered distribution for actor and reference."""
    from torch.nn import functional as F

    predictors = F.pad(keep, (0, 1), value=False)
    logits = tempered_logits(language_model, ids, attention, predictors, temperature)
    return -F.cross_entropy(logits, ids[:, 1:][keep], reduction='none')


def qwen_recovery_loss(language_model, *, temperature, clip, kl_weight, require_reference=False):
    """Project only sampled completion positions through the Qwen output head."""
    import torch

    if not 0 < temperature or not 0 < clip < 1 or not 0 < kl_weight:
        raise ValueError('Recovery training requires a tempered policy, clipping and an SFT anchor')

    class RecoveryLoss(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.language_model = model

        def forward(self, ids, attention, weight, advantage, behavior, reference=None, *, behavior_drift_only=False):
            if require_reference and reference is None:
                raise ValueError('The online policy requires frozen-reference probabilities')
            keep = weight[:, 1:] > 0
            current = sampled_logprobs(self.language_model, ids, attention, keep, temperature)
            if behavior_drift_only:
                return (current - behavior[:, 1:][keep]).abs().detach()
            scale = weight[:, 1:][keep]
            objective, kl, drift = clipped_terms(current, behavior[:, 1:][keep], advantage[:, 1:][keep],
                                                 clip, kl_weight, reference=None if reference is None
                                                 else reference[:, 1:][keep])
            # Empty shards still traverse the model's parameter graph with zero weight.
            return (objective * scale).sum(), torch.stack(((kl * scale).sum(), (drift * scale).sum())).detach()

    return RecoveryLoss(language_model)


def train_update(model, optimizer, rank_batches, pad, device, *, include_reference=False):
    """Take one FSDP2 update with a global denominator measured in rollouts."""
    import math
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    slots = {len(batches) for batches in rank_batches}
    count = sum(len(rollouts) for batches in rank_batches for rollouts in batches)
    if len(rank_batches) != world or len(slots) != 1 or not count:
        raise ValueError('Every rank needs the same microbatch slots and a shared rollout denominator')
    totals = torch.zeros(3, device=device, dtype=torch.float32)
    optimizer.zero_grad(set_to_none=True)
    for index, rollouts in enumerate(rank_batches[rank]):
        model.set_requires_gradient_sync(index + 1 == len(rank_batches[rank]))
        loss, diagnostics = model(*batch_tensors(rollouts, pad, device, include_reference=include_reference))
        totals[0] += loss.detach()
        totals[1:] += diagnostics
        (loss * (world / count)).backward()
    gradients = [parameter.grad.to_local() for parameter in model.parameters() if parameter.grad is not None]
    local = torch.nn.utils.get_total_norm(gradients).to(device=device, dtype=torch.float32)
    metrics = torch.cat((totals, local.square().reshape(1)))
    dist.all_reduce(metrics)
    loss, kl, drift, squared_norm = metrics.tolist()
    if not all(math.isfinite(value) for value in (loss, kl, drift, squared_norm)):
        raise FloatingPointError('Recovery policy loss or gradient is not finite')
    optimizer.step()
    return dict(loss=loss / count, approximate_kl=kl / count, absolute_logprob_drift=drift / count,
                gradient_norm=math.sqrt(squared_norm), rollouts=count)
