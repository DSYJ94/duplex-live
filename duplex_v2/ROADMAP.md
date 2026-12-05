# Duplex v2 Roadmap (Gate C Seal -> GCP Production Serving -> Online Duplex RL)

*Updated: 2026-12-05 (`codex/duplex-v2-sprint`)*  
*Detailed primary-source audit & architecture spec:* [PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md](../docs/PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md)

## Current Status (`bf16-pref-v9b` — 6 of 7 Automated Gate C Checks Passed)
- **Lineage (`$STAGE = /lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`):**
  - Base `Qwen/Qwen3.6-35B-A3B` (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`) -> Rank-32 LoRA `SFT-v9` (`update 302`, `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`) -> Clipped offline GRPO **`bf16-pref-v9b`** (`update 163`, `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`).
- **Completed & Sealed Gate C Checks (`sft-v9/pref-b/eval/`):**
  - **Arithmetic:** `94/94` (`prefv9b-arithmetic-reviewed.json`, `51ddf434...`) & **QA Retention:** `94/94 -> 94/94`, `0.0` drop (`qa-retention.json`, `cdc8657f...`).
  - **Clarification:** `16/16` clarify (`0` guessed), `16/16` direct answer (`clarification-reviewed.json`, `a0f6d4e9...`).
  - **Multi-Turn Context:** `84/96` both turns vs `74/96` baseline (`context-reviewed.json`, `9f15c3b5...`; deployed-gold diagnostic: `89/96`).
  - **Streamed Register (`model_turns`):** `19/19` (`10` wait, `4` redirect, `5` cancel; `0` premature/stale/duplicate; `register/grades-reviewed/summary.json`, `d73ac3ad...`).
  - **Timing Hold Diagnostic:** `227/227` mid-thought holds (`timing/summary.json`, `2d054272...`).
  - **Muted Chrome Gate:** `passed=true`, `542.43 ms` ordinary playout (`<= 550 ms`), `69.57 ms` barge cutoff (`< 250 ms`), `0` underruns, `0` stale packets/results, live `Qwen3.6-35B-A3B` <-> `Gemini` swap (`chrome-gate/chrome-result.json`, `bda8a2f8...`).
- **Remaining Gate C Items:**
  1. **Full-Duplex-Bench v2 `Safety-compare`** (`50` tasks × `fast`/`slow` across `SFT-v9` and `bf16-pref-v9b`) + `promotion_readback.py`.
  2. **`adapter_milestone` pack/restore verification** + **50-trial physical Mac acoustic room acceptance** ([ROOM-TRIALS.md](ROOM-TRIALS.md)).

---

## Phase 1 — Seal Gate C & Off-Cluster Milestone
1. **Run `Safety-compare` (`fdb_chrome_adapter.mjs` + `safety_batches.py`):**
   - Execute pinned `DanielLin94144/Full-Duplex-Bench` (`35c6a95dfb0070341b148498d590b589e0f0ce55`) `--split Safety` (`fast` and `slow`) on identical `--model-turns --asr-partials --tts-speaker-embedding --tts-cached-voice` rooms for `SFT-v9` and `bf16-pref-v9b`.
   - Use `--room-minutes 40` (`14` tasks/batch) inside 60-min Isambard Slurm allocations, or run against a persistent GCP GPU VM (`--local-services --room-minutes 60`).
   - Collect processed grades with `python -m duplex_v2.safety_batches collect` and score via `python -m duplex_v2.launch Safety-compare`.
2. **Seal Automated Promotion Receipt (`promotion_readback.py`):**
   - Run `python -m duplex_v2.promotion_readback` with `--arithmetic`, `--clarification`, and `--context` from `frozen-text-decks/*`. Pass the pinned `--safety-prompts` and both collected arm roots via `--safety-baseline` and `--safety-candidate` so promotion reproduces the Safety comparison.
   - *Completion criterion:* `promotion.json` records `automatic_gates_passed: true` across all 7 checks.
3. **Pack & Relay Promoted Milestone (`adapter_milestone.py` + `gcs_milestone.py`):**
   - Pack FP32 LoRA/router/action-row tensors + lossless BF16 delta on Isambard, stream to `gs://aurium-duplex-live-20261024-milestones`, and verify bit-exact `restore` (`restore.json` `bit_exact: true`) onto GCP against HF cache snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.

---

## Phase 1.5 — GCP Always-On Serving Endpoints & GPT-Live / TML Live-Room Upgrades
1. **Always-On GCP GPU Serving Endpoint (`europe-west2` London / `europe-west4`):**
   - Deploy restored BF16 `bf16-pref-v9b` (`S1`), `Qwen3.6-35B-A3B` (`S2`), `Nemotron` streaming ASR, and warmed `Charlotte` `Qwen3-TTS` on GCE/GKE (`a3-highgpu-2g` 2× H100-80GB or `a2-ultragpu-2g` 2× A100-80GB — avoiding Cloud Run's hard 60-minute WebSocket timeout).
   - Launch `Mac-switch --local-services --gemini-api-key-env GEMINI_API_KEY --allowed-origin https://<domain>` behind Caddy/Envoy TLS + Cloud IAP, adding `--daemon` supervision (lifting the 60-min `MAX_ROOM_MINUTES` cap) and per-room ASR worker concurrency.
   - *Completion criterion:* Muted Chrome Gate passes end-to-end against the `https://` GCP endpoint with zero SSH tunnels or Slurm jobs.
2. **Sub-400 ms Streaming Speech & Turn-Taking Polish (`--model-turns`):**
   - **First-clause TTS synthesis:** Split the first spoken chunk on clause punctuation (`[,;:]\s` after `>= 8` words) and flush immediately on terminal punctuation (`speech.py`), plus speculative `--model-turns` prevoicing at `160 ms` silence (`quiet == 2`) and a mid-hold pause re-probe at `960 ms` (`live.py`).
   - **Duck-before-kill backchannel protection:** On `20 ms` `voiced_onset`, ramp `playout.js` gain to `0.15` (`-16.5 dB`) over `15 ms` and confirm `>= 8/14` voiced windows (`140 ms`) before hard-cutting (`~168 ms` total cutoff, safely `< 250 ms` gate; smoothly unduck on brief coughs/`"mm"` continuers).
   - **Unthrottled `S2` worker & history integrity:** Raise `C-worker` `--max-model-len` from `4096` to `16384` (`launch.py`), expand `S2` `reasoning_budget` to `2048–4096` (`providers.py`), and preserve user turn context across tool calls (`live.py`).
   - **WebRTC + Opus WAN Media Gateway:** Terminate `24–48 kbps` Opus/WebRTC at the edge (replacing `1.54 Mbps` raw `float32` TCP WebSocket framing over WAN) for packet-loss concealment, adaptive jitter buffering, and hardware AEC.
3. **50-Trial Physical Mac Acoustic Room Acceptance:**
   - Run the physical speaker-and-microphone room trials in [ROOM-TRIALS.md](ROOM-TRIALS.md) and score with `Live-room-score` (`ordinary/clarification acoustic p95 < 500 ms`, `barge cutoff p95 < 250 ms`, single continuous session).

---

## Phase 2 — Medium-Term (GCP Credits): Online Multi-Turn Duplex RL & Next-Gen Stack
1. **Colocated Multi-Turn Online GRPO (`verl` + FSDP2 + vLLM on GCP H100s):**
   - Initialize from `bf16-pref-v9b` on `a3-highgpu-8g` (`8× H100-80GB`), running `verl` HybridEngine (`strategy=fsdp2`, `rollout.mode=colocated`, `gpu_memory_utilization=0.55`, `multi_turn.enable=True`).
   - Sync **all** trainable adapter tensors (`mlp.gate` router LoRAs + sparse `action_delta` rows `[248077, 248078]` on `embed_tokens` and `lm_head`, `sft_lora.py`) into vLLM before each rollout step.
   - Train 4–8 turn episodes against an interactive duplex user simulator (hesitations, overlapping barge-in pivots, hedged/explicit cancellations, `S2` receipt arrivals) with Vertex/Gemini rubric judging and KL `0.04` anchor to `bf16-pref-v9b`.
   - *Completion criterion:* Online-RL export improves multi-turn recovery and Full-Duplex-Bench v2 scores while preserving all 7 Gate C promotion thresholds.
2. **Zero-Retraining `S2` Backbone Upgrade (`Qwen4-35B-A3B`):**
   - Swap `Qwen4-35B-A3B` (`enable_thinking=True`) into the asynchronous `C-worker` (`S2`) lane; retain `Qwen3.6-35B-A3B` on `S1` unless full rank-32 SFT + RL retraining is scheduled.
   - Released candidate for the separate H100 worker is official `Qwen/Qwen4-35B-A3B-FP8` at `4d35041fcd017a5608bd83bb65388757919d029c`. Keep official BF16 revision `849378c8db0d4537b7c6731738147378729d8920` as the numerical comparator. The upstream recipe describes about 39.7 GB of GPU-resident FP8 weights and 20.5 GB of host n-gram tables before runtime headroom. The H100 text-only recipe uses the Qwen4 reasoning parser and one GPU. Its JSON digest is `a48beef4443564f63d2d6d96866205db444c041894eea87a9daa3e82515f7b34` and the recipe image's Linux amd64 manifest is `vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`. Verify the candidate driver and inference on the actual worker. [Official FP8 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/4d35041fcd017a5608bd83bb65388757919d029c) · [Upstream H100 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.json?hardware=h100&features=reasoning,text_only) · [Docker Hub manifest metadata](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4)
   - Qualify the new worker on its own endpoint and keep the existing Qwen3.6 worker as the comparator. Verify the Qwen4 tokenizer and reasoning parser, the worker budget and final-only response handling at `reasoning_effort=high`, and run the same frozen S2 tasks with a mid-session switch, redirect and cancellation. Require correct grounded results, zero leaked reasoning or retired receipts, and record completion time under matched load before promoting the worker. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
3. **Audio-Prosody Turn Conditioning:**
   - Augment `PartialTurnEndpoint` pause-tag conditioning with continuous prosodic/acoustic end-of-turn features so pitch/lengthening cues inform `<|wait|>` vs floor-taking alongside lexical partials.
