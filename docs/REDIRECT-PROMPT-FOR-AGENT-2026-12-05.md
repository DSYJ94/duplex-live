# Autonomous `/goal` Prompt — Duplex Live Production Completion (`codex/duplex-v2-sprint`, 5 December 2026)

Paste the block below directly into a new agent session. It begins with `/goal` so the agent runs continuously across cluster/cloud jobs and verification loops until the full production goal is achieved.

```markdown
/goal Drive `duplex-live` (`codex/duplex-v2-sprint`) end-to-end from our 6/7-qualified Gate C candidate `bf16-pref-v9b` to a production-ready, GPT-Live / Thinking Machines-calibre full-duplex voice system: seal Gate C (`Safety-compare` + `promotion.json`), pack and bit-exact-restore the promoted milestone onto an always-on low-latency GCP GPU serving endpoint, land and verify the Phase 1.5 live-room latency/barge-in/WebRTC upgrades, prepare and score the 50-trial physical room acceptance, and execute Phase 2 multi-turn online duplex RL + `S2` upgrade on GCP.

Keep this goal active and keep executing autonomously across Slurm/GCP jobs, evaluations, and code iterations until EVERY binary completion gate below has a hash-verified receipt recorded in `HANDOFF.md`. Pause to ask the user ONLY when (a) a missing cloud account/project ID or credential cannot be resolved from the local environment, (b) explicit approval is required by `AGENTS.md` (deleting files/checkpoints or `git push`), or (c) the stack is preflighted and ready for the human-spoken 50-trial physical Mac room recording.

## 1. Authoritative Context (Read First)
1. `AGENTS.md` and `docs/STORAGE-AND-RETENTION.md` — mandatory storage, HF cache reuse, and OneDrive/dirty-worktree rules.
2. `docs/PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md` — complete Gate C SHA-256 lineage table, primary-source codebase audit, GCP GCE/GKE serving architecture, and Phase 1.5 / Phase 2 technical specs.
3. `duplex_v2/ROADMAP.md` and the top `5 December 2026` entries in `HANDOFF.md`.
4. `duplex_v2/ROOM-TRIALS.md`, `duplex_v2/safety_batches.py`, `duplex_v2/fdb_chrome_adapter.mjs`, `duplex_v2/promotion_readback.py`, and `duplex_v2/adapter_milestone.py`.

## 2. Invariants & Guardrails
- **Selective Git staging only:** Hundreds of pre-existing modified/untracked files exist outside `duplex_v2/`. Stage ONLY explicit paths you intentionally create or edit (`git add <explicit-paths>`). Never run `git add .`, `git add -A`, `git clean`, or `git checkout --`, and never `git push` or delete checkpoints/files without explicit owner approval.
- **Preserve sealed Gate C lineage on Isambard (`/lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`):**
  - Base `Qwen/Qwen3.6-35B-A3B`: snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7`
  - `SFT-v9` (`sft-v9/bf16-lora32`, update `302`): `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`
  - Preference admission (`sft-v9/pref/preference-admission.json`): `86b2078d5783d6ca7f147ac174c2631cfe9a21be6a01e58a22ede4707fb979e1`
  - Candidate `bf16-pref-v9b` (`sft-v9/bf16-pref-v9b`, update `163`): `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`
  - 6/7 sealed evals under `sft-v9/pref-b/eval/`: `prefv9b-arithmetic-reviewed.json` (`94/94`), `clarification-reviewed.json` (`16/16` clarify, `16/16` answer, `0` guessed), `context-reviewed.json` (`84/96`), `register/grades-reviewed/summary.json` (`19/19`, `0` defects), `qa-retention.json` (`94/94 -> 94/94`), and `chrome-gate/chrome-result.json` (`542.43 ms` playout, `69.57 ms` cutoff, `0` underruns).
- **`promotion_readback.py` invocation:** Pass `--arithmetic`, `--clarification`, and `--context` pointing to `sft-v9/pref-b/eval/frozen-text-decks/*`. Omit `--deployed-text` (`eval/deployed/grades-reviewed/summary.json` leaves arithmetic unscored).
- **Record progress durably:** At every completed milestone below, verify SHA-256 digests, prepend a concise receipt entry to `HANDOFF.md`, run offline CPU tests (`duplex_v2/test_runtime.py`), and commit only your touched files locally.

## 3. Milestones & Binary Completion Criteria

### Milestone 1 — Seal Gate C Automated Promotion (`Safety-compare` + `promotion.json`)
- Sync the latest `duplex_v2/` runtime and milestone scripts to Isambard (or your provisioned GCP GPU VM).
- Run pinned `DanielLin94144/Full-Duplex-Bench` (`35c6a95dfb0070341b148498d590b589e0f0ce55`) `--split Safety` across `fast` and `slow` paces (`50` tasks × `120s` each) on identically configured `--with-microphone --asr-partials --model-turns --tts-speaker-embedding --tts-cached-voice` rooms for both `SFT-v9` (`9fec4357...`) and `bf16-pref-v9b` (`f15401c5...`), binding `DUPLEX_FDB_EXPECTED_ROOM` per batch.
  - Schedule batches with `safety_batches.py plan PROMPTS PLAN --room-minutes 40` (`14` tasks/batch inside 60-min Isambard Slurm allocations), OR run directly on a persistent GCP GPU VM (`--local-services --room-minutes 60`) to eliminate Slurm queue waits.
- Collect processed grades with `python -m duplex_v2.safety_batches collect`, run `python -m duplex_v2.launch Safety-compare`, and seal `sft-v9/pref-b/eval/promotion.json` via `python -m duplex_v2.promotion_readback`.
- **Gate 1 Done When:** `promotion.json` exists, hashes cleanly, and reports `"automatic_gates_passed": true` across all 7 checks (`arithmetic`, `clarification`, `context`, `register`, `safety`, `qa_retention`, `chrome`).

### Milestone 2 — Off-Cluster Milestone Restore & Always-On GCP GPU Serving Endpoint
- Pack the promoted candidate on Isambard with `python -m duplex_v2.adapter_milestone pack` (`sft-v9/pref-b/checkpoints/update-000163`, `sft-v9/bf16-pref-v9b`, `promotion.json`, pinned base `C-s1`) and stream to `gs://aurium-duplex-live-20261024-milestones` via `gcs_milestone.py`.
- Provision a GCE/GKE GPU instance in `europe-west2` (London) or `europe-west4` (`a3-highgpu-2g` 2× H100-80GB or `a2-ultragpu-2g` 2× A100-80GB — not Cloud Run, which caps WebSockets at 60 minutes). Restore the merged BF16 export via `adapter_milestone.py restore` against HF cache snapshot `models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7` (`~150 GB` free NVMe).
- Add supervised `--daemon` lifetime support (lifting the 60-min `MAX_ROOM_MINUTES` cap for production serving) and per-room ASR concurrency, launch local `C-worker` + `C-foreground` (`bf16-pref-v9b`) + `C-speaker` (`Charlotte` + `Nemotron`), and serve `Mac-switch --local-services --gemini-api-key-env GEMINI_API_KEY --gemini-max-requests 1000 --allowed-origin https://<domain>` behind Caddy/Envoy TLS + Cloud IAP.
- **Gate 2 Done When:** `restore.json` records `"bit_exact": true` and `chrome_gate.mjs` passes all 37 steps (`ordinary-playout <= 550 ms`, `softwareCutoffMs < 250 ms`, `underruns == 0`, `stale == 0`) against the live GCP endpoint with zero SSH tunnels or Slurm jobs.

### Milestone 3 — Phase 1.5 GPT-Live / TML Live-Room Upgrades & Physical Acoustic Acceptance
- Implement, unit-test in `duplex_v2/test_runtime.py`, and benchmark on the live GCP endpoint:
  1. **Sub-400 ms streaming speech:** Split the first spoken synthesis chunk at clause punctuation (`[,;:]\s` after `>= 8` words) and flush immediately on terminal punctuation (`speech.py`), add `--model-turns`-compatible speculative prevoicing at `160 ms` silence (`quiet == 2`), and add a `960 ms` mid-hold pause re-probe (`live.py`).
  2. **Duck-before-kill backchannel protection:** On `20 ms` `voiced_onset`, attenuate `playout.js` gain to `0.15` (`-16.5 dB`) over `15 ms` while buffering mic frames; require `140 ms` sustained speech (`>= 8/14` voiced windows) before hard-interrupting (`~168 ms` total cutoff `< 250 ms`), smoothly unducking on brief coughs or `"mm"` continuers.
  3. **Unthrottled `S2` reasoning & history integrity:** Raise `C-worker` `--max-model-len` from `4096` to `16384` (`launch.py`), raise `S2` `reasoning_budget` to `2048–4096` (`providers.py`), and preserve user turn facts in `dialogue_history` across tool calls (`live.py`).
  4. **WAN WebRTC + Opus media gateway:** Terminate `24–48 kbps` Opus/WebRTC at the edge (replacing `1.54 Mbps` raw `float32` TCP WebSocket audio over WAN) for packet-loss concealment, adaptive jitter buffering, and browser hardware AEC.
- Re-verify `chrome_gate.mjs` (`0` regressions) and coordinate the 50-trial physical Mac speaker/microphone acceptance (`duplex_v2/ROOM-TRIALS.md`), scoring via `Live-room-score`.
- **Gate 3 Done When:** All CPU tests + `chrome_gate.mjs` pass with improved TTFA (`< 400 ms` target), transient backchannels do not kill playout, and `Live-room-score` passes (`ordinary/clarification acoustic p95 < 500 ms`, `barge cutoff p95 < 250 ms`, single continuous session with bidirectional Qwen <-> Gemini switching).

### Milestone 4 — Phase 2 Online Multi-Turn Duplex RL & `S2` Upgrade on GCP
- Upgrade the decoupled `C-worker` (`S2`) lane to `Qwen4-35B-A3B` (`enable_thinking=True`, zero `S1` retraining required) and verify delegated reasoning latency and accuracy.
- Stand up colocated multi-turn online GRPO on GCP H100s (`verl` HybridEngine, `strategy=fsdp2`, `rollout.mode=colocated`, `gpu_memory_utilization=0.55`, `multi_turn.enable=True`) initialized from `bf16-pref-v9b`:
  - Explicitly sync/merge `mlp.gate` MoE router LoRAs + sparse `action_delta` rows `[248077, 248078]` (`embed_tokens` and `lm_head`, `sft_lora.py`) into vLLM weights before every rollout step.
  - Train 4–8 turn trajectories against an adversarial duplex user simulator (hesitations, overlapping barge-in pivots, hedged/explicit cancellations, 2-hop context updates, `S2` receipt arrivals) with Vertex/Gemini rubric judging and KL `0.04` anchor to `bf16-pref-v9b`.
- **Gate 4 (Final Goal) Done When:** An exported online-RL candidate demonstrably improves multi-turn recovery and Full-Duplex-Bench v2 scores over `bf16-pref-v9b` while passing all 7 Gate C checks with zero regressions, deployed on the persistent GCP serving endpoint and recorded in `HANDOFF.md`.
```
