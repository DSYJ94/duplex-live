"""Net-utility delegation reward, paired GRPO advantages, and speculative shadow S2 helpers."""

from collections import defaultdict
from dataclasses import dataclass
import math
import re
from statistics import mean, pstdev

from duplex_v2.providers import MAX_BACKGROUND_CHARS


NO_ADDITION_MARKER = "NO_ADDITION"
_VALID_ACTIONS = frozenset({"direct_s1", "micro_tool_s1", "delegate_s2", "shadow_deepen"})
_NO_ADDITION_RE = re.compile(r"^no_addition[.!?\s]*$", re.IGNORECASE)
_FORBIDDEN_MARKERS_RE = re.compile(r"</?think>|<\|[^>]+\|>", re.IGNORECASE)
SPELLING_CUE_RE = re.compile(
    r"\b(spell|spelling|letter by letter|e-?mail|account (id|number)|order (id|number)|"
    r"inspection code|confirmation (code|number)|zip|post(?:al)? code|phone number)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NetUtilityConfig:
    """Reward parameters balancing answer quality against S2 delegation wait latency."""

    wait_penalty_per_sec: float = 0.08
    latency_grace_sec: float = 0.60
    incorrect_s1_penalty: float = 0.65
    unnecessary_delegation_penalty: float = 0.20
    shadow_deepen_bonus: float = 0.10
    stale_or_barge_penalty: float = 0.50

    def __post_init__(self):
        for name in (
            "wait_penalty_per_sec",
            "latency_grace_sec",
            "incorrect_s1_penalty",
            "unnecessary_delegation_penalty",
            "shadow_deepen_bonus",
            "stale_or_barge_penalty",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Expected non-negative finite {name}")


@dataclass(frozen=True)
class RoutingOutcome:
    """Observed quality, latency, and delegation necessity for one routing decision."""

    action: str
    answer_quality: float
    wait_seconds: float
    needed_s2: bool
    stale_or_interrupted: bool = False
    shadow_added_value: bool = False

    def __post_init__(self):
        if self.action not in _VALID_ACTIONS:
            raise ValueError(f"Unsupported routing action: {self.action!r}")
        if (
            type(self.answer_quality) not in (int, float)
            or not math.isfinite(self.answer_quality)
            or not 0.0 <= self.answer_quality <= 1.0
        ):
            raise ValueError("Expected answer_quality in [0.0, 1.0]")
        if type(self.wait_seconds) not in (int, float) or not math.isfinite(self.wait_seconds) or self.wait_seconds < 0:
            raise ValueError("Expected non-negative finite wait_seconds")


def delegation_net_utility(
    outcome: RoutingOutcome, config: NetUtilityConfig = NetUtilityConfig()
) -> float:
    """Compute R = AnswerQuality - lambda * WaitCost - misrouting penalties."""
    over_grace = max(0.0, float(outcome.wait_seconds) - config.latency_grace_sec)
    reward = float(outcome.answer_quality) - config.wait_penalty_per_sec * over_grace
    if outcome.action == "direct_s1" and outcome.needed_s2 and outcome.answer_quality < 0.7:
        reward -= config.incorrect_s1_penalty
    elif outcome.action == "delegate_s2" and not outcome.needed_s2:
        reward -= config.unnecessary_delegation_penalty
    if outcome.stale_or_interrupted:
        reward -= config.stale_or_barge_penalty
    elif outcome.action == "shadow_deepen" and outcome.shadow_added_value:
        reward += config.shadow_deepen_bonus
    return round(reward, 6)


def paired_routing_advantages(
    grouped_outcomes: dict[tuple[str, str], list[tuple[int, RoutingOutcome]]],
    config: NetUtilityConfig = NetUtilityConfig(),
) -> list[dict]:
    """Compute zero-mean unit-variance GRPO advantages over paired direct-vs-delegated groups."""
    if not grouped_outcomes:
        raise ValueError("Expected at least one paired routing group")
    rows = []
    for group_key in sorted(grouped_outcomes):
        samples = grouped_outcomes[group_key]
        if len(samples) < 2:
            raise ValueError(f"Routing group {group_key!r} requires at least two rollouts")
        seen_ids = set()
        scored = []
        for sample_id, outcome in sorted(samples, key=lambda item: item[0]):
            if type(sample_id) is not int or sample_id < 0 or sample_id in seen_ids:
                raise ValueError("Each rollout in a routing group needs a distinct non-negative integer sample_id")
            seen_ids.add(sample_id)
            scored.append((sample_id, outcome, delegation_net_utility(outcome, config)))
        rewards = [item[2] for item in scored]
        centre = mean(rewards)
        scale = pstdev(rewards)
        scene_id, prefix_sha256 = group_key
        for sample_id, outcome, reward in scored:
            rows.append(
                dict(
                    scene_id=scene_id,
                    prefix_sha256=prefix_sha256,
                    sample_id=sample_id,
                    action=outcome.action,
                    reward=reward,
                    advantage=(reward - centre) / scale if scale else 0.0,
                )
            )
    return rows


def shadow_deepen_prompt(user_text: str, s1_answer: str, history=()) -> str:
    """Build a bounded verification/deepening prompt for speculative shadow S2."""
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Expected a non-empty user utterance for shadow S2")
    if not isinstance(s1_answer, str) or not s1_answer.strip():
        raise ValueError("Expected a non-empty S1 opening answer for shadow S2")
    recent = []
    for item in history[-4:]:
        role = item.get("role", "user") if isinstance(item, dict) else item[0]
        content = item.get("content", "") if isinstance(item, dict) else item[1]
        if isinstance(content, str) and content.strip():
            recent.append(f"{role}: {content.strip()}")
    context_block = "\n".join(recent)
    prompt = (
        "You are the background specialist (S2) silently checking S1's live spoken opening.\n"
        "If S1's opening answer is accurate and sufficient, reply with ONLY: NO_ADDITION\n"
        "Otherwise, write one concise follow-up add-on (at most 45 words, natural British English) "
        "giving only the missing nuance, verification, or correction without repeating S1.\n"
    )
    if context_block:
        prompt += f"\nRecent dialogue:\n{context_block}\n"
    prompt += f"\nUser question:\n{user_text.strip()}\n\nS1 spoken opening:\n{s1_answer.strip()}\n"
    if len(prompt) > MAX_BACKGROUND_CHARS:
        prompt = prompt[-MAX_BACKGROUND_CHARS:]
    return prompt


def parse_shadow_followup(raw: str) -> str | None:
    """Validate and clean a speculative shadow S2 response, returning None on NO_ADDITION."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or _NO_ADDITION_RE.fullmatch(text):
        return None
    if len(text) > 1200 or len(text.split()) > 60 or _FORBIDDEN_MARKERS_RE.search(text):
        return None
    return text


def expects_spelling(last_assistant_text: str) -> bool:
    """Return True when the assistant just prompted the user for a spelled-out code or identifier."""
    return isinstance(last_assistant_text, str) and bool(SPELLING_CUE_RE.search(last_assistant_text))


class AudioComplexityRouterHead:
    """Logistic pre-router on EmbeddingGemma-2 16 kHz audio embeddings (SOV-Omni-1-Mini pattern)."""

    embedding_model = "google/embeddinggemma-2"
    embedding_revision = "f9972ac22e696a105c482202646979e33e4b5a1e"

    def __init__(
        self,
        weight,
        bias: float,
        *,
        threshold: float = 0.5129,
        normalize_embeddings: bool = True,
    ):
        import numpy as np

        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 1 or w.size == 0 or not np.isfinite(w).all():
            raise ValueError("Expected non-empty finite 1D weight vector")
        if type(bias) not in (int, float) or not math.isfinite(bias):
            raise ValueError("Expected finite router bias")
        if type(threshold) not in (int, float) or not 0.0 < threshold < 1.0:
            raise ValueError("Expected router threshold in (0, 1)")
        self.weight = w
        self.bias = float(bias)
        self.threshold = float(threshold)
        self.normalize_embeddings = bool(normalize_embeddings)

    def probability(self, embedding) -> float:
        import numpy as np

        vec = np.asarray(embedding, dtype=np.float32)
        if vec.shape != self.weight.shape or not np.isfinite(vec).all():
            raise ValueError(f"Expected finite embedding with shape {self.weight.shape}")
        if self.normalize_embeddings:
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
        logit = float(np.dot(vec, self.weight) + self.bias)
        logit = max(-40.0, min(40.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def should_trigger_shadow_s2(self, embedding) -> bool:
        """Predict directly from user audio whether S2/extended reasoning is warranted."""
        return self.probability(embedding) > self.threshold

    def to_json(self, path) -> None:
        import json
        from pathlib import Path

        payload = {
            "schema": "duplex-audio-complexity-router-v1",
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "weight": [float(x) for x in self.weight.tolist()],
            "bias": float(self.bias),
            "threshold": float(self.threshold),
            "normalize_embeddings": bool(self.normalize_embeddings),
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path) -> "AudioComplexityRouterHead":
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data["weight"],
            float(data["bias"]),
            threshold=float(data.get("threshold", 0.5129)),
            normalize_embeddings=bool(data.get("normalize_embeddings", True)),
        )


def fit_audio_complexity_router(
    embeddings,
    labels,
    *,
    l2: float = 1.0,
    target_precision: float = 0.80,
    normalize_embeddings: bool = True,
) -> AudioComplexityRouterHead:
    """Fit an L2-regularized logistic pre-router head using pure NumPy/SciPy."""
    import numpy as np
    from scipy.optimize import minimize

    X = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] == 0:
        raise ValueError("Expected 2D embeddings with at least 4 samples")
    if y.shape != (X.shape[0],) or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Expected binary 0/1 labels matching embeddings")
    if normalize_embeddings:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = np.where(norms > 0.0, X / np.maximum(norms, 1e-12), X)

    n, d = X.shape
    reg = float(l2)

    def obj_and_grad(params):
        w, b = params[:d], params[d]
        logits = np.clip(X @ w + b, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(y * np.log(np.clip(probs, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-12, 1.0)))
        loss += 0.5 * (reg / n) * float(np.dot(w, w))
        diff = (probs - y) / n
        grad_w = X.T @ diff + (reg / n) * w
        grad_b = float(np.sum(diff))
        return float(loss), np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])

    res = minimize(obj_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    w_hat = res.x[:d].astype(np.float32)
    b_hat = float(res.x[d])

    # Calibrate decision threshold to hit target_precision while maximizing recall.
    raw_logits = np.clip(X @ w_hat.astype(np.float64) + b_hat, -40.0, 40.0)
    probs = 1.0 / (1.0 + np.exp(-raw_logits))
    best_thresh = 0.5129
    best_recall = -1.0
    for cand in np.unique(np.clip(probs, 0.05, 0.95)):
        pred = probs > cand
        tp = float(np.sum(pred & (y == 1.0)))
        fp = float(np.sum(pred & (y == 0.0)))
        if tp + fp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / max(1.0, float(np.sum(y == 1.0)))
        if prec >= target_precision and rec > best_recall:
            best_recall = rec
            best_thresh = float(cand)
    return AudioComplexityRouterHead(
        w_hat,
        b_hat,
        threshold=best_thresh,
        normalize_embeddings=normalize_embeddings,
    )
