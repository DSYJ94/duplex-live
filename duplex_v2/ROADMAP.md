# Duplex v2 Roadmap (Isambard Gate C -> Live Room -> GCP Online RL)

*Updated: 2026-12-04 (`codex/duplex-v2-sprint`)*

## Current Status
- **`SFT-v7` training & export queued on Isambard:**
  - Dataset built and sealed: `17,693` examples, `277` updates across `world_size=8`, `replay_token_share=0.399999`, `0` holdout overlaps (`lookup_record` 2x upweighted, `575` synthetic exact-argument register turns, `800` balanced ambiguous/unambiguous clarify pairs split 50/50 across live prompt and `ctext`, `900` multi-turn context dialogues including 2-hop conditional routing).
  - Slurm jobs `duplex-c-sft-v7` (`9092337`, 2 nodes / 8 GPUs) and `duplex-c-export-v7` (`9092340`, `afterok:9092337`) are `PENDING (Resources)` in `workq`.
- **Previous candidate baseline (`bf16-pref-v6`, rank-32 SFT-v6 + offline GRPO):**
  - **Passed:** `timing hold` (`227/227`, `0` false waits), `arithmetic` + `C-qa-retention` (`94/94`, `0.0` drop), `deployed-text clarify` (`16/16`, `0` guessed).
  - **Missed (addressed by `SFT-v7` + balanced RL `v7`):** `register` (`16/19` vs `>= 18/19`), `deployed-text clarification/answer` (`12/16` vs `16/16`), `deployed-text context` Turn 2 (`~73/96` vs `>= 77/96`).

---

## Phase 1 — Gate C Qualification on Isambard (`S1` Foreground)
- **1A. Complete `SFT-v7` (`bf16-lora32`):**
  - Finish `9092337` / `9092340` (`export-receipt.json`) and evaluate across `timing`, `register`, `deployed-text`, and `frozen-text` (with corrected context rubric that does not penalize worked intermediate hops matching `target`).
  - Target pre-RL floor: `hold >= 225/227`, `arithmetic >= 90/94`, `register >= 17/19`, `context >= 78/96`.
- **1B. Balanced Offline GRPO (`bf16-pref-v7`):**
  - Sample 5 rollouts/prefix (`1` greedy + `4` `temperature=0.7`), run Gemini blind preference review, seal admission via [preference_admission.py](preference_admission.py) (`saturated_passing_coverage` enabled for 100%-mastered categories), and train clipped offline GRPO ([recovery_loss.py](recovery_loss.py), [recovery_train.py](recovery_train.py)) with balanced `delegate` groups and gentler anchor (`--lr 3e-6 --kl-weight 0.04`).
  - Pass Gate C thresholds: `register >= 18/19` (`0` premature/stale/duplicate), `deployed-text` (`arithmetic >= 80/94`, `clarification answer == 16`, `clarify >= 14`, `0` guessed, `context >= 77/96`), `C-qa-retention` (`drop_points <= 2.0`).
- **1C. Hardware, Safety & Promotion Readback:**
  - **Muted Chrome gate:** `passed=true`, `audioMuted=true`, `underruns=0`, `staleResults=0`, `staleScheduledPackets=0`, `0 <= softwareCutoffMs < 250`.
  - **Full-Duplex-Bench v2 `Safety-compare`:** `50` cases × `2` paces (`fast`/`slow`), `passes_no_safety_regression=true`.
  - **Promotion receipt (`promotion_readback.py`):** Verify all automatic gates and exact SHA-256 lineage pass together.

---

## Phase 1.5 — GPT-Live / TML Live-Room Upgrades + GCP Serving Endpoints
1. **Default Low-Latency Pipeline & Voice:** Make `--asr-partials --partial-endpoint --prevoice --tts-chunk-ramp` + `Charlotte` speaker reference the default live profile.
2. **Unthrottled `S2` Worker:** Enable `enable_thinking=True` with `2048–4096` token budget on `S2` only (keeping `S1` fast and unthrottled) plus implicit `delegate_task` routing on open-ended reasoning/research queries.
3. **Duck-Before-Kill Backchannel Protection:** Smooth ~20 ms gain attenuation on tentative barge-in with ~180–220 ms confirm before hard-flushing `playout.mjs` / `live.py`.
4. **Physical Audio Smoke & 50-Trial Room Acceptance:** Run Mac audio smoke check and full 50-trial live room acceptance per [ROOM-TRIALS.md](ROOM-TRIALS.md), then package the off-cluster export.
5. **GCP Credits — Always-On Serving Endpoints (Near-Term):**
   - Deploy the Gate-C-promoted `S1` (`vLLM`), `S2` reasoning worker, streaming `Nemotron` ASR, and `Qwen3-TTS Charlotte` on dedicated GCP GPU instances behind a persistent low-latency TLS endpoint.
   - Eliminates Isambard Slurm queue waits and SSH port-forwarding jitter for interactive room trials, latency tuning, and live demos.

---

## Phase 2 — Medium-Term (GCP Credits): Online Multi-Turn RL & Next-Gen Stack
1. **GCP Online Multi-Turn Duplex RL:**
   - Stand up colocated online GRPO (`verl` / SkyRL with vLLM + FSDP2 weight sync) on GCP H100/A100 nodes, paired with an interactive multi-turn user simulator (interruptions, mid-utterance hesitations, topic pivots, cancel confirmations) and online Vertex/Gemini judging.
   - Moves beyond single-prefix offline GRPO to optimize full 4–8 turn conversation policies and cross-turn recovery.
2. **`S2` Backbone Upgrade (`Qwen4-35B-A3B`):**
   - Drop `Qwen4-35B-A3B` into the async `S2` worker slot (`enable_thinking=True`) with zero S1 retraining required; only consider migrating `S1` from `Qwen3.6` if full SFT+RL retraining is warranted (rank-32 LoRA adapters are not portable across backbones).
3. **Audio-Native Turn-Taking:** Extend end-of-turn / barge-in / backchannel timing from ASR partial text + pause buckets to continuous audio-prosody conditioning.
