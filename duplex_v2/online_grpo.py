"""Group independently scored online episodes for the fixed-reference GRPO update."""

import asyncio
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, pstdev
from threading import Lock

from duplex_v2.recovery_loss import batch_tensors, qwen_recovery_loss, sampled_logprobs, tempered_logits, train_update
from duplex_v2.sft_train import foreground_export_identity


ONLINE_KL_WEIGHT = .04
P95_LIMIT = .10
MAX_LIMIT = .25


def episode_digest(episode):
    return sha256(json.dumps(episode, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def online_training_rows(scored, *, version, reference_export_sha256, judge, group_size, temperature):
    if (type(group_size) is not int or group_size < 2
            or not isinstance(version, str) or not version or not isinstance(judge, str) or not judge
            or not re.fullmatch(r'[a-f0-9]{64}', reference_export_sha256)
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Online GRPO requires a rollout version, fixed reference, judge and group size')
    groups = defaultdict(dict)
    for episode, grade in scored:
        if (episode['version'] != version or episode['reference_export_sha256'] != reference_export_sha256
                or episode.get('reference_pending', False)
                or episode['sampling_temperature'] != temperature
                or not 4 <= episode['user_turns'] <= 8 or grade['judge'] != judge
                or grade['episode_sha256'] != episode_digest(episode)):
            raise ValueError('Episode and independent grade do not share the expected identity')
        reward = grade['reward']
        if type(reward) not in (int, float) or not math.isfinite(reward):
            raise ValueError('Expected a finite independent episode reward')
        decisions = episode['decisions']
        lengths = []
        for decision in decisions:
            positions = decision['assistant_positions']
            lengths.append(len(positions))
            if (not positions or positions[0] < 1
                    or positions != list(range(positions[0], len(decision['input_ids'])))
                    or any(type(token) is not int or token < 0 for token in decision['input_ids'])
                    or any(field not in decision or len(decision[field]) != len(positions)
                           or any(type(value) not in (int, float) or not math.isfinite(value) or value > 0
                                  for value in decision[field])
                           for field in ('behavior_logprobs', 'reference_logprobs'))):
                raise ValueError('Online loss requires the exact sampled and reference-scored suffix')
        if not lengths or episode['completion_tokens'] != sum(lengths):
            raise ValueError('Online episode has a mismatched completion denominator')
        key = episode['case'], decisions[0]['request_sha256']
        sample_id = episode['sample_id']
        if type(sample_id) is not int or sample_id < 0 or sample_id in groups[key]:
            raise ValueError('A rollout group needs distinct sample IDs')
        groups[key][sample_id] = episode, reward
    if not groups or any(len(group) != group_size for group in groups.values()):
        raise ValueError('Expected complete independently graded rollout groups')

    rows = []
    for (case, prompt), group in sorted(groups.items()):
        episodes = [row for _, row in sorted(group.items())]
        rewards = [reward for _, reward in episodes]
        centre, scale = mean(rewards), pstdev(rewards)
        rows.extend(dict(scene_id=case, prefix_sha256=prompt, sample_id=episode['sample_id'],
                         reward=reward, advantage=(reward - centre) / scale if scale else 0.,
                         completion_tokens=episode['completion_tokens'], decisions=episode['decisions'])
                    for episode, reward in episodes)
    return rows


def online_policy_loss(language_model, *, temperature, clip):
    actor = qwen_recovery_loss(language_model, temperature=temperature, clip=clip,
                               kl_weight=ONLINE_KL_WEIGHT, require_reference=True)
    actor.online_sampling_temperature = temperature
    return actor


def score_online_reference(language_model, prompt_ids, completion_ids, *, temperature, device, cached=False):
    """Teacher-force the exact sampled token IDs on the separately loaded frozen policy."""
    import torch

    if (language_model.training or any(param.requires_grad for param in language_model.parameters())
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Reference scoring needs a frozen eval model and the rollout temperature')
    tokens = [*prompt_ids, *completion_ids]
    if not prompt_ids or not completion_ids or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError('Reference scoring needs the original prompt and sampled completion IDs')
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        if cached:
            state = language_model.model(input_ids=ids[:, :len(prompt_ids)], use_cache=True)
            logprobs = []
            for pos in range(len(prompt_ids), len(tokens)):
                logits = language_model.lm_head(state.last_hidden_state[:, -1]).float() / temperature
                logprobs.append(logits.log_softmax(-1)[0, tokens[pos]])
                if pos + 1 < len(tokens):
                    state = language_model.model(input_ids=ids[:, pos:pos + 1], use_cache=True,
                                                 past_key_values=state.past_key_values)
            scores = torch.stack(logprobs)
        else:
            keep = torch.zeros((1, ids.size(1) - 1), dtype=torch.bool, device=device)
            keep[:, len(prompt_ids) - 1:] = True
            scores = sampled_logprobs(language_model, ids, torch.ones_like(ids), keep, temperature)
    if not scores.isfinite().all():
        raise FloatingPointError('The frozen reference returned invalid sampled-token scores')
    return scores.tolist()


class FrozenOnlineReference:
    """Load one independent BF16 reference and bind every score to its sealed export."""

    def __init__(self, export, model_pin, *, expected_sha256, device, experts_implementation=None):
        import torch
        from transformers import AutoModelForCausalLM

        export = Path(export).resolve(strict=True)
        if (not re.fullmatch(r'[a-f0-9]{64}', expected_sha256)
                or foreground_export_identity(export, model_pin)['foreground_export_sha256'] != expected_sha256):
            raise ValueError('The frozen reference differs from the expected export digest')
        verified = foreground_export_identity(export, model_pin, verify_weights=True)
        if verified['foreground_export_sha256'] != expected_sha256:
            raise ValueError('The frozen reference receipt changed during verification')
        self._device = torch.device(device)
        expert_options = {'experts_implementation': experts_implementation} if experts_implementation else {}
        model, loading = AutoModelForCausalLM.from_pretrained(
            export, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map={'': str(self._device)}, attn_implementation='sdpa', output_loading_info=True,
            **expert_options)
        for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
            if loading.get(key):
                raise ValueError(f'Frozen reference loading reported {key}: {loading[key]}')
        if experts_implementation and model.config._experts_implementation != experts_implementation:
            raise ValueError('Frozen reference did not select the requested expert implementation')
        self._model = model.eval().requires_grad_(False)
        self._export_sha256 = verified['foreground_export_sha256']
        self._lock = Lock()

    def _score(self, prompt_ids, completion_ids, temperature, cached):
        with self._lock:
            scores = score_online_reference(self._model, prompt_ids, completion_ids,
                                            temperature=temperature, device=self._device, cached=cached)
        return dict(foreground_export_sha256=self._export_sha256, logprobs=scores)

    async def __call__(self, prompt_ids, completion_ids, *, temperature, cached=False):
        return await asyncio.to_thread(self._score, prompt_ids, completion_ids, temperature, cached)

    def _sample(self, prompt, temperature, seed):
        with self._lock:
            return sample_learner_path(self._model, prompt, temperature=temperature, seed=seed, device=self._device,
                                       stop=self._model.generation_config.eos_token_id)

    async def sample(self, prompt_ids, version, *, temperature, seed):
        if version != 'frozen-' + self._export_sha256:
            raise ValueError('The requested policy version differs from the frozen learner export')
        return await asyncio.to_thread(self._sample, prompt_ids, temperature, seed)

    def replay_prefixes(self, prompt, suffix, *, temperature, width=None):
        with self._lock:
            return score_learner_prefixes(self._model, prompt, suffix, temperature=temperature, device=self._device,
                                          width=width, pad=self._model.generation_config.pad_token_id)


def prefix_logprobs(model, ids, temperature, *, width=None, pad=None):
    import torch
    from torch.nn.functional import pad as pad_tensor

    length = ids.size(1)
    attention = torch.ones_like(ids)
    keep = torch.zeros_like(ids, dtype=torch.bool)
    keep[:, -1] = True
    if width is not None and width > length:
        extension = (0, width - length)
        ids = pad_tensor(ids, extension, value=pad)
        attention = pad_tensor(attention, extension, value=0)
        keep = pad_tensor(keep, extension, value=False)
    return tempered_logits(model, ids, attention, keep, temperature).log_softmax(-1)


def score_learner_prefixes(model, prompt, suffix, *, temperature, device, width=None, pad=None):
    """Force each stored token on its original causal prefix for comparative diagnostics."""
    import torch

    tokens = [*prompt, *suffix]
    if (model.training or not prompt or not suffix or any(type(token) is not int or token < 0 for token in tokens)
            or not math.isfinite(temperature) or temperature <= 0
            or (width is not None and (type(width) is not int or width < len(tokens) or type(pad) is not int))):
        raise ValueError('Expected one frozen causal context and a valid replay width')
    # Match the original sampler's contiguous prefixes as well as their lengths.
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    scores = []
    with torch.no_grad():
        for token in suffix:
            logprobs = prefix_logprobs(model, ids, temperature, width=width, pad=pad)
            scores.append(logprobs[0, token].item())
            ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
    return scores


def sample_learner_path(model, prompt, *, temperature, seed, device, stop, max_tokens=240):
    """Sample untruncated next-token distributions from the learner's causal forward path."""
    import torch

    if (model.training or not prompt or not math.isfinite(temperature) or temperature <= 0
            or type(max_tokens) is not int or not 0 < max_tokens <= 240):
        raise ValueError('Expected a frozen eval sampling context and a bounded completion')
    stop = {stop} if isinstance(stop, int) else set(stop or ())
    if not stop:
        raise ValueError('The frozen sampler needs the pinned model stop tokens')
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    tokens, scores = [], []
    finish = 'length'
    with torch.no_grad():
        for _ in range(max_tokens):
            logprobs = prefix_logprobs(model, ids, temperature)
            token = torch.multinomial(logprobs.exp(), 1, generator=generator)
            selected, probability = token.item(), logprobs.gather(-1, token).item()
            tokens.append(selected)
            scores.append(probability)
            if selected in stop:
                finish = 'stop'
                break
            ids = torch.cat((ids, token), dim=1)
    return tokens, scores, finish


class OnlineBehaviorParityError(ValueError):
    def __init__(self, metrics):
        super().__init__(f'Online learner and rollout behavior scores differ: {metrics}')
        self.metrics = metrics


def check_online_behavior(model, rank_batches, pad, device):
    """Require all ranks to accept every decision before using any gradients."""
    import torch
    import torch.distributed as dist

    counts = torch.zeros(3, dtype=torch.long, device=device)
    tails = torch.zeros(2, dtype=torch.float32, device=device)
    with torch.no_grad():
        for rollouts in rank_batches[dist.get_rank()]:
            batch = batch_tensors(rollouts, pad, device, include_reference=True)
            drift = model(*batch, behavior_drift_only=True)
            lengths = [len(decision['assistant_positions']) for row in rollouts for decision in row['decisions']]
            if drift.numel() != sum(lengths):
                counts[2] += 1
                continue
            if not lengths:
                continue
            for scores in drift.split(lengths):
                scores = torch.where(scores.isfinite(), scores, math.inf)
                p95 = scores.kthvalue(math.ceil(.95 * scores.numel())).values
                maximum = scores.max()
                tails = torch.maximum(tails, torch.stack((p95, maximum)))
                counts[0] += 1
                counts[1] += scores.numel()
                counts[2] += (p95 > P95_LIMIT) | (maximum > MAX_LIMIT)
    dist.all_reduce(counts)
    dist.all_reduce(tails, op=dist.ReduceOp.MAX)
    decisions, tokens, failed = counts.tolist()
    p95, maximum = tails.tolist()
    metrics = dict(decisions=decisions, tokens=tokens, failed_decisions=failed, worst_p95=p95, worst_max=maximum)
    if failed or not tokens:
        raise OnlineBehaviorParityError(metrics)
    return metrics


def train_online_update(model, optimizer, scored, *, version, reference_export_sha256, judge,
                        group_size, groups_per_update, temperature, pad, device):
    """Run one learner update over complete groups from one published rollout policy."""
    import torch.distributed as dist

    from duplex_v2.recovery_train import update_plan

    if getattr(model, 'online_sampling_temperature', None) != temperature:
        raise ValueError('Learner and rollout sampling temperatures differ')
    rows = online_training_rows(scored, version=version, reference_export_sha256=reference_export_sha256,
                                judge=judge, group_size=group_size, temperature=temperature)
    updates = update_plan(rows, dist.get_world_size(), groups_per_update)
    if len(updates) != 1:
        raise ValueError('An online update accepts only one publication round of groups')
    parity = check_online_behavior(model, updates[0], pad, device)
    update = train_update(model, optimizer, updates[0], pad, device, include_reference=True)
    return dict(update, behavior_parity=parity)
