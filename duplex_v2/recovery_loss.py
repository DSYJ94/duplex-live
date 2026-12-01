"""Reward recovery tokens and anchor the policy to its frozen SFT behavior."""


def clipped_terms(current, behavior, advantage, clip, kl_weight):
    """Return per-token objective, sampled KL estimate and behavior drift."""
    log_ratio = current - behavior.detach()
    ratio = log_ratio.exp()
    weighted = advantage.detach()
    surrogate = (ratio * weighted).minimum(ratio.clamp(1.0 - clip, 1.0 + clip) * weighted)
    # E_behavior[r - 1 - log(r)] is KL(behavior || current) over the sampled policy.
    divergence = (log_ratio.expm1() - log_ratio).clamp_min(0)
    return -surrogate + kl_weight * divergence, divergence, log_ratio.abs()


def batch_tensors(rollouts, pad, device):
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
    return tuple(tensor.to(device) for tensor in (ids, attention, weight, advantage, behavior))


def qwen_recovery_loss(language_model, *, temperature, clip, kl_weight):
    """Project only sampled completion positions through the Qwen output head."""
    import torch
    from torch.nn import functional as F

    if not 0 < temperature or not 0 < clip < 1 or not 0 < kl_weight:
        raise ValueError('Recovery training requires a tempered policy, clipping and an SFT anchor')

    class RecoveryLoss(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.language_model = model

        def forward(self, ids, attention, weight, advantage, behavior):
            keep = weight[:, 1:] > 0
            features = self.language_model.model(input_ids=ids, attention_mask=attention,
                                                use_cache=False).last_hidden_state
            logits = self.language_model.lm_head(features[:, :-1][keep]).float() / temperature
            target = ids[:, 1:][keep]
            current = -F.cross_entropy(logits, target, reduction='none')
            scale = weight[:, 1:][keep]
            objective, kl, drift = clipped_terms(current, behavior[:, 1:][keep], advantage[:, 1:][keep],
                                                 clip, kl_weight)
            # Empty shards still traverse the model's parameter graph with zero weight.
            return (objective * scale).sum(), torch.stack(((kl * scale).sum(), (drift * scale).sum())).detach()

    return RecoveryLoss(language_model)


def train_update(model, optimizer, rank_batches, pad, device):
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
        loss, diagnostics = model(*batch_tensors(rollouts, pad, device))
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
