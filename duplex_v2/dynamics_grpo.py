"""Group-relative policy updates for causal Duplex Live timing actions."""

import torch

from duplex_v2.dynamics_policy import features
from duplex_v2.dynamics_reward import score_continuations
from duplex_v2.dynamics_rollout import rollout


ACTIONS = ('wait', 'reply', 'backchannel', 'yield')


def action_distribution(heads, states, allowed):
    """Keep the wait logit at zero and exclude actions the runtime cannot take."""
    logits = states @ heads.T
    scores = torch.cat((torch.zeros_like(logits[..., :1]), logits), dim=-1)
    return torch.log_softmax(scores.masked_fill(~allowed, torch.finfo(scores.dtype).min), dim=-1)


@torch.no_grad()
def sample_group(row, microphone, behavior, settings, *, samples, rng, observe=features):
    """Roll out independently sampled timing trajectories from one fixed prefix."""
    if samples < 2:
        raise ValueError('A window group needs at least two sampled continuations')
    trajectories = []
    for _ in range(samples):
        decisions = []

        def choose(observation, eligible):
            state = behavior.new_tensor(observe(observation))
            allowed = torch.tensor([action in eligible for action in ACTIONS], device=state.device)
            log_probs = action_distribution(behavior, state, allowed)
            selected = torch.multinomial(log_probs.exp(), 1, generator=rng).item()
            decisions.append((state, allowed, selected, log_probs[selected]))
            return ACTIONS[selected]

        outcome = rollout(row, microphone, choose, decision_start=row['prefix_end'])
        trajectories.append(dict(decisions=decisions, speech=outcome['speech']))
    rewards = score_continuations(row['window'], [item['speech'] for item in trajectories], settings)
    return [dict(trajectory, **reward) for trajectory, reward in zip(trajectories, rewards, strict=True)]


def group_loss(heads, reference, group, *, clip, kl_weight):
    """Apply clipped importance ratios and categorical KL on visited decision frames."""
    items = [(item['decisions'], item['advantage']) for item in group if item['decisions']]
    if not items:
        return None
    states, allowed, actions, behavior_logp, weights, advantages = [], [], [], [], [], []
    for decisions, advantage in items:
        for state, eligible, action, logp in decisions:
            states.append(state)
            allowed.append(eligible)
            actions.append(action)
            behavior_logp.append(logp)
            weights.append(1 / (len(items) * len(decisions)))
            advantages.append(advantage)
    states = torch.stack(states)
    allowed = torch.stack(allowed)
    selected = torch.tensor(actions, device=heads.device).unsqueeze(-1)
    current = action_distribution(heads, states, allowed)
    with torch.no_grad():
        fixed = action_distribution(reference, states, allowed)
    ratio = (current.gather(-1, selected).squeeze(-1) - torch.stack(behavior_logp)).exp()
    advantages = heads.new_tensor(advantages)
    reward = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    kl = (current.exp() * (current - fixed)).sum(dim=-1)
    mass = heads.new_tensor(weights)
    return mass @ (kl_weight * kl - reward)


def update(heads, reference, groups, optimizer, *, clip=.2, kl_weight=.05):
    """Give each sampled window equal weight and apply one timing-only update."""
    if not 0 < clip < 1 or kl_weight < 0:
        raise ValueError('Invalid timing policy objective coefficients')
    # Accumulate one graph at a time so the window count does not control graph memory.
    learnable = [group for group in groups if any(item['decisions'] for item in group)]
    if not learnable or not any(len({item['reward'] for item in group}) > 1 for group in learnable):
        raise ValueError('Sampled timing windows need reward variation for a policy update')
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for group in learnable:
        loss = group_loss(heads, reference, group, clip=clip, kl_weight=kl_weight)
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            raise ValueError('Nonfinite timing policy loss')
        (loss / len(learnable)).backward()
        total += loss.detach().item() / len(learnable)
    torch.nn.utils.clip_grad_norm_([heads], 1., error_if_nonfinite=True)
    optimizer.step()
    return total
