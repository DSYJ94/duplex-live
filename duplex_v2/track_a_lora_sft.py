"""Track A v4: bf16-pref-v9b-anchored LoRA SFT for native stay_silent tool calling.

Formats every multi-turn example through foreground_contract.turn_request(...,
natural_persona=True, state='idle') so prompt headers ([pause_ms=...]), system prompt,
and tool declarations match live vLLM serving verbatim. Exports both a native bundle
(.pt) and a PEFT/vLLM-compatible adapter (adapter_config.json + adapter_model.safetensors).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

from duplex_v2.foreground_contract import PROBE_PAUSE_MS, STAY_SILENT, turn_request

# 50 standard nn.Linear projections across all 40 Qwen3.6 layers:
# 10 full-attn layers (q/k/v/o) + 30 GatedDeltaNet layers (out_proj).
PEFT_TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.out_proj",
)
PEFT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"]

_SILENCE_LEAK_RE = re.compile(
    r"\b(?:i(?:'ll| will) (?:keep|stay|remain) (?:quiet|silent)|staying (?:quiet|silent)|keeping (?:quiet|silent))\b",
    re.IGNORECASE,
)


def format_track_a_sft_example(row: dict, *, pause_ms: int = PROBE_PAUSE_MS) -> dict:
    """Convert a track_a_v5_sft.jsonl record into exact live-serving request + target."""
    messages = list(row.get("messages") or [])
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError(f"Expected messages ending in assistant turn for {row.get('episode_id')}")
    body = [m for m in messages if m.get("role") != "system"]
    if len(body) < 2 or body[-2].get("role") != "user":
        raise ValueError(f"Expected user turn before final assistant turn for {row.get('episode_id')}")
    history = body[:-2]
    user_text = str(body[-2].get("content") or "").strip()
    user_text = re.sub(r"^\[pause_ms=\d+\]\s*", "", user_text)
    if not user_text:
        raise ValueError(f"Empty user text for {row.get('episode_id')}")
    req = turn_request(
        user_text,
        pause_ms=int(pause_ms),
        history=history,
        state="idle",
        natural_persona=True,
    )
    target_msg = dict(body[-1])
    raw_tool_calls = target_msg.get("tool_calls") or []
    # Qwen3.6's Jinja chat template iterates tool_call.function.arguments|items, so it must be a dict.
    norm_tool_calls = []
    for tc in raw_tool_calls:
        fn = dict(tc.get("function") or {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                fn["arguments"] = json.loads(args)
            except json.JSONDecodeError:
                fn["arguments"] = {}
        norm_tool_calls.append({**tc, "function": fn})
    if norm_tool_calls:
        target_msg["tool_calls"] = norm_tool_calls
    expects_stay_silent = any(
        (tc.get("function") or {}).get("name") == STAY_SILENT for tc in norm_tool_calls
    )
    return {
        "episode_id": str(row.get("episode_id") or ""),
        "regime": str(row.get("regime") or ""),
        "request": req,
        "target_message": target_msg,
        "expects_stay_silent": expects_stay_silent,
    }


def split_track_a_by_episode(rows: list[dict], *, eval_fraction: float = 0.2, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Deterministic episode-disjoint train/eval split (zero episode leakage)."""
    ep_ids = sorted({str(r.get("episode_id") or f"idx-{i}") for i, r in enumerate(rows)})
    rng = random.Random(seed)
    rng.shuffle(ep_ids)
    n_eval = max(1, int(round(len(ep_ids) * eval_fraction))) if len(ep_ids) > 1 else 0
    eval_eps = set(ep_ids[:n_eval])
    train = [r for r in rows if str(r.get("episode_id") or "") not in eval_eps]
    ev = [r for r in rows if str(r.get("episode_id") or "") in eval_eps]
    return train, ev


def build_peft_adapter_config(rank: int, *, base_model_name_or_path: str) -> dict:
    """Return a vLLM/PEFT-compatible adapter_config.json payload."""
    return {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": str(base_model_name_or_path),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": int(rank),
        "lora_dropout": 0.0,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(rank),
        "rank_pattern": {},
        "revision": None,
        "target_modules": list(PEFT_TARGET_MODULES),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }


def export_peft_lora_adapter(
    core,
    wrapped_names: list[str],
    rank: int,
    out_dir: Path,
    *,
    base_model_name_or_path: str,
) -> dict:
    """Save PEFT-format adapter_config.json + adapter_model.safetensors (transposed A/B)."""
    import torch
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for mod_name in wrapped_names:
        mod = core.get_submodule(mod_name)
        # Track B LoRALinear stores A=(in, r), B=(r, out); PEFT expects A=(r, in), B=(out, r).
        peft_prefix = f"base_model.model.{mod_name}"
        tensors[f"{peft_prefix}.lora_A.weight"] = mod.lora_A.detach().T.contiguous().cpu().to(torch.bfloat16)
        tensors[f"{peft_prefix}.lora_B.weight"] = mod.lora_B.detach().T.contiguous().cpu().to(torch.bfloat16)

    sf_path = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(sf_path))
    cfg = build_peft_adapter_config(rank, base_model_name_or_path=base_model_name_or_path)
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "adapter_dir": str(out_dir),
        "adapter_model_sha256": hashlib.sha256(sf_path.read_bytes()).hexdigest(),
        "adapter_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "tensor_count": len(tensors),
    }


def _render_prompt_and_target(tokenizer, formatted: dict) -> tuple[str, str]:
    """Render chat-template prompt and assistant target completion string."""
    req = formatted["request"]
    kwargs = dict(req.get("chat_template_kwargs") or {})
    tools = req.get("tools") or None
    prompt = tokenizer.apply_chat_template(
        req["messages"],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    full = tokenizer.apply_chat_template(
        [*req["messages"], formatted["target_message"]],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        **kwargs,
    )
    if full.startswith(prompt):
        target = full[len(prompt):]
    else:
        target = str(formatted["target_message"].get("content") or "") + (tokenizer.eos_token or "<|im_end|>")
    return prompt, target


def _install_peft_lora(core, rank: int, dropout: float) -> list[str]:
    import torch
    from torch import nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float = 1.0, p: float = 0.05):
            super().__init__()
            self.base = base
            self.scaling = alpha
            self.dropout = float(p)
            self.lora_A = nn.Parameter(
                torch.randn(base.in_features, r, device=base.weight.device, dtype=base.weight.dtype)
                * (1.0 / math.sqrt(base.in_features))
            )
            self.lora_B = nn.Parameter(
                torch.zeros(r, base.out_features, device=base.weight.device, dtype=base.weight.dtype)
            )

        def forward(self, x):
            z = nn.functional.dropout(x, p=self.dropout, training=self.training) if self.dropout > 0.0 else x
            return self.base(x) + ((z @ self.lora_A) @ self.lora_B) * self.scaling

    wrapped: list[str] = []
    for mod_name, module in list(core.named_modules()):
        if not mod_name.endswith(PEFT_TARGET_SUFFIXES) or not isinstance(module, nn.Linear):
            continue
        parent_path, child_name = mod_name.rsplit(".", 1)
        parent = core.get_submodule(parent_path)
        setattr(parent, child_name, LoRALinear(module, rank, alpha=1.0, p=dropout))
        wrapped.append(mod_name)
    if not wrapped:
        raise RuntimeError("No Qwen3.6 target linear layers matched for Track A LoRA")
    for name, p in core.named_parameters():
        p.requires_grad_(".lora_" in name)
    return wrapped


def _load_bundle_into_core(core, bundle_path: Path, device) -> int:
    import torch
    from torch import nn

    bundle = torch.load(bundle_path, map_location=device, weights_only=True)
    rank = int(bundle["lora_rank"])
    lora_sd = bundle["lora_state_dict"]
    wrapped_names = list(bundle["wrapped_modules"])

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int, alpha: float = 1.0):
            super().__init__()
            self.base = base
            self.scaling = alpha
            self.lora_A = nn.Parameter(torch.zeros(base.in_features, r, device=base.weight.device, dtype=base.weight.dtype))
            self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, device=base.weight.device, dtype=base.weight.dtype))

        def forward(self, x):
            return self.base(x) + ((x @ self.lora_A) @ self.lora_B) * self.scaling

    for mod_name in wrapped_names:
        parent_path, child_name = mod_name.rsplit(".", 1)
        parent = core.get_submodule(parent_path)
        base_mod = getattr(parent, child_name)
        if not isinstance(base_mod, nn.Linear):
            continue
        w = LoRALinear(base_mod, rank, alpha=1.0)
        w.lora_A.data.copy_(lora_sd[f"{mod_name}.lora_A"].to(device=device, dtype=base_mod.weight.dtype))
        w.lora_B.data.copy_(lora_sd[f"{mod_name}.lora_B"].to(device=device, dtype=base_mod.weight.dtype))
        setattr(parent, child_name, w)
    return len(wrapped_names)


def evaluate_track_a_stay_silent(core, tokenizer, eos_ids: list[int], eval_items: list[dict], device, *, max_new_tokens: int = 96) -> dict:
    """Measure stay_silent tool-call recall/precision, wake release, and silence leakage."""
    import torch

    was_training = core.training
    core.eval()
    rows = []
    for item in eval_items:
        prompt, _ = _render_prompt_and_target(tokenizer, item)
        ids = torch.tensor(tokenizer.encode(prompt, add_special_tokens=False), dtype=torch.long, device=device).unsqueeze(0)
        attn = torch.ones_like(ids)
        with torch.no_grad():
            gen = core.generate(
                input_ids=ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
            )
        new_ids = gen[0, ids.shape[1]:]
        raw = tokenizer.decode(new_ids, skip_special_tokens=False)
        clean = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        pred_silent = ("stay_silent" in raw) or ("<tool_call>" in raw and STAY_SILENT in raw)
        leaked = (not pred_silent) and bool(_SILENCE_LEAK_RE.search(clean))
        rows.append({
            "episode_id": item["episode_id"],
            "regime": item["regime"],
            "expects_stay_silent": item["expects_stay_silent"],
            "pred_stay_silent": pred_silent,
            "silence_leak": leaked,
            "generated": clean[:240],
        })
    if was_training:
        core.train()

    exp_s = [r for r in rows if r["expects_stay_silent"]]
    exp_k = [r for r in rows if not r["expects_stay_silent"]]
    tp = sum(1 for r in exp_s if r["pred_stay_silent"])
    fp = sum(1 for r in exp_k if r["pred_stay_silent"])
    leaks = sum(1 for r in rows if r["silence_leak"])
    return {
        "samples": len(rows),
        "expected_silent": len(exp_s),
        "expected_speak": len(exp_k),
        "tp_silent": tp,
        "fp_silent": fp,
        "fn_silent": len(exp_s) - tp,
        "silence_recall": round(tp / float(max(1, len(exp_s))), 4),
        "silence_precision": round(tp / float(max(1, tp + fp)), 4),
        "wake_release_accuracy": round(sum(1 for r in exp_k if not r["pred_stay_silent"]) / float(max(1, len(exp_k))), 4),
        "silence_leak_count": leaks,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--data", type=Path, required=True, help="Path to track_a_v5_sft.jsonl")
    parser.add_argument("--thinker-path", type=Path, required=True, help="Path to bf16-pref-v9b export")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, help="Bundle .pt for --mode eval")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from duplex_v2.track_b_train import _load_frozen_qwen_text_core

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_raw, eval_raw = split_track_a_by_episode(raw_rows, eval_fraction=0.2, seed=args.seed)
    train_items = [format_track_a_sft_example(r) for r in train_raw]
    eval_items = [format_track_a_sft_example(r) for r in eval_raw]

    if args.mode == "eval":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        core, tokenizer, core_meta = _load_frozen_qwen_text_core(args.thinker_path, device)
        if args.bundle is not None:
            _load_bundle_into_core(core, args.bundle, device)
        metrics = evaluate_track_a_stay_silent(core, tokenizer, core_meta["eos_token_ids"], eval_items, device)
        out_path = args.out_dir / "track_a_stay_silent_eval.json"
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, indent=2))
        return 0

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_dist = world_size > 1
    if use_dist:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        # NCCL pre-warm before loading large model weights.
        _warm = torch.zeros(1, device=device)
        dist.all_reduce(_warm, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        del _warm
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    if use_dist:
        # Load sequentially across ranks to prevent simultaneous GH200 HBM/unified-memory spikes.
        for r in range(world_size):
            if rank == r:
                core, tokenizer, core_meta = _load_frozen_qwen_text_core(args.thinker_path, device)
                torch.cuda.empty_cache()
            dist.barrier()
    else:
        core, tokenizer, core_meta = _load_frozen_qwen_text_core(args.thinker_path, device)
    # Real gradient checkpointing requires training mode + use_reentrant=False.
    core.train()
    if hasattr(core, "gradient_checkpointing_enable"):
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(core, "enable_input_require_grads"):
        core.enable_input_require_grads()
    wrapped_names = _install_peft_lora(core, args.lora_rank, args.lora_dropout)
    lora_params = [p for _, p in core.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=args.weight_decay)

    rng = random.Random(args.seed + rank)
    train_shard = train_items[rank::world_size] if use_dist else list(train_items)
    if not train_shard:
        train_shard = list(train_items)

    def _compute_ce(item: dict):
        prompt, target = _render_prompt_and_target(tokenizer, item)
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            return None
        full = torch.tensor(p_ids + t_ids, dtype=torch.long, device=device).unsqueeze(0)
        labels = torch.full_like(full, -100)
        labels[0, len(p_ids):] = full[0, len(p_ids):]
        out = core(input_ids=full, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100)

    def _eval_ce() -> float:
        was_train = core.training
        core.eval()
        vals = []
        with torch.no_grad():
            for item in eval_items:
                loss = _compute_ce(item)
                if loss is not None and math.isfinite(float(loss.item())):
                    vals.append(float(loss.item()))
        if was_train:
            core.train()
        return sum(vals) / max(1, len(vals))

    best_val = float("inf")
    best_step = 0
    eval_hist = []
    loss_hist = []
    t0 = time.monotonic()
    if rank == 0:
        print(
            f"[track-a-lora] starting rank={args.lora_rank} wrapped={len(wrapped_names)} "
            f"world={world_size} train={len(train_items)} eval={len(eval_items)} steps={args.steps}",
            flush=True,
        )

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        warmup = min(10, max(1, args.steps // 10))
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        step_loss = 0.0
        for _ in range(args.grad_accum):
            item = rng.choice(train_shard)
            loss = _compute_ce(item)
            if loss is None:
                continue
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum
        if use_dist:
            for p in lora_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        optimizer.step()
        loss_hist.append(round(step_loss, 6))

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_ce = _eval_ce() if rank == 0 else 0.0
            if use_dist:
                dist.barrier()
            if rank == 0:
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                marker = ""
                if val_ce < best_val:
                    best_val = val_ce
                    best_step = step
                    marker = " *NEW_BEST*"
                    lora_sd = {n: p.detach().cpu() for n, p in core.named_parameters() if ".lora_" in n}
                    torch.save(
                        {"lora_rank": args.lora_rank, "wrapped_modules": wrapped_names, "lora_state_dict": lora_sd, "step": step, "val_ce": val_ce},
                        args.out_dir / "best_track_a_lora_bundle.pt",
                    )
                    export_peft_lora_adapter(core, wrapped_names, args.lora_rank, args.out_dir / "best_peft_adapter", base_model_name_or_path=str(args.thinker_path))
                eval_hist.append({"step": step, "val_ce": round(val_ce, 6)})
                print(
                    f"[track-a-lora] step {step}/{args.steps} loss={step_loss:.4f} val_ce={val_ce:.4f} "
                    f"best={best_val:.4f}@{best_step}{marker} lr={lr_now:.2e} peak_gb={peak_gb:.1f} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    if rank == 0:
        receipt = {
            "schema": "duplex-track-a-lora-sft-receipt-v1",
            "anchor": str(args.thinker_path),
            "lora_rank": args.lora_rank,
            "wrapped_modules": len(wrapped_names),
            "train_examples": len(train_items),
            "eval_examples": len(eval_items),
            "steps": args.steps,
            "best_eval_step": best_step,
            "best_eval_loss": round(best_val, 6),
            "eval_loss_history": eval_hist,
            "initial_loss": loss_hist[0] if loss_hist else None,
            "final_loss": loss_hist[-1] if loss_hist else None,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        (args.out_dir / "track_a_lora_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if use_dist:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
