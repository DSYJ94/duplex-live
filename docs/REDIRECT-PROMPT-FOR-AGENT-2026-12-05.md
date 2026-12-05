# Execution Handoff Prompt — Duplex Live (`codex/duplex-v2-sprint`, 5 December 2026)

Copy and paste the prompt block below into a fresh execution agent session in this repository:

```markdown
You are taking over execution on the `duplex-live` repository (`codex/duplex-v2-sprint` branch). Our goal is to seal Gate C promotion for candidate `bf16-pref-v9b`, stand up always-on low-latency GCP GPU serving using our GCP credits, complete Phase 1.5 GPT-Live / TML-grade live-room upgrades + physical room acceptance, and advance into Phase 2 multi-turn online RL.

## 1. Read First (Authoritative Context)
Before running any commands or cluster jobs, read:
1. `AGENTS.md` and `docs/STORAGE-AND-RETENTION.md` (mandatory storage, HF cache, and OneDrive/dirty-worktree safety rules).
2. `docs/PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md` (complete Gate C SHA-256 lineage table, codebase audit, GCP serving design, and Phase 1.5 / Phase 2 engineering specs).
3. `duplex_v2/ROADMAP.md` and the top `5 December 2026` section of `HANDOFF.md`.
4. `duplex_v2/ROOM-TRIALS.md`, `duplex_v2/safety_batches.py`, `duplex_v2/fdb_chrome_adapter.mjs`, `duplex_v2/promotion_readback.py`, and `duplex_v2/adapter_milestone.py`.

## 2. Hard Guardrails
- **Dirty workspace outside `duplex_v2/`:** Hundreds of pre-existing modified/untracked files exist in the root, `data/`, `docs/`, and `training/`. Stage ONLY explicit file paths you intentionally create or edit (`git add <paths>`). Never run `git add .`, `git add -A`, `git clean`, or `git checkout --`, and never `git push` or delete checkpoints/files without explicit owner approval.
- **Sealed Gate C receipts on Isambard (`/lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`):**
  - Base `Qwen/Qwen3.6-35B-A3B`: snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7`
  - `SFT-v9` (`sft-v9/bf16-lora32`, update `302`): `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`
  - Preference admission (`sft-v9/pref/preference-admission.json`): `86b2078d5783d6ca7f147ac174c2631cfe9a21be6a01e58a22ede4707fb979e1`
  - Candidate `bf16-pref-v9b` (`sft-v9/bf16-pref-v9b`, update `163`): `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`
  - 6 of 7 automated checks in `sft-v9/pref-b/eval/` are already sealed and verified (`prefv9b-arithmetic-reviewed.json` `94/94`, `clarification-reviewed.json` `16/16` clarify & `16/16` answer, `context-reviewed.json` `84/96`, `register/grades-reviewed/summary.json` `19/19`, `qa-retention.json` `94/94 -> 94/94`, and `chrome-gate/chrome-result.json` `542.43 ms` playout / `69.57 ms` cutoff / `0` underruns). Preserve all sealed files untouched.
- **`promotion_readback.py` CLI rule:** Pass `--arithmetic`, `--clarification`, and `--context` pointing to `sft-v9/pref-b/eval/frozen-text-decks/*`. Omit `--deployed-text` (`eval/deployed/grades-reviewed/summary.json` is a diagnostic deck with unscored arithmetic).

## 3. Ordered Execution Plan & Completion Criteria

### Step 1 — Complete Full-Duplex-Bench v2 `Safety-compare` & Seal `promotion.json`
1. Sync the latest `duplex_v2/` runtime files (`launch.py`, `live.py`, `live.html`, `speech.py`, `chrome_cdp.mjs`, `fdb_chrome_adapter.mjs`, `safety_batches.py`, `promotion_readback.py`, `adapter_milestone.py`, `bf16_delta.py`, `gcs_milestone.py`) to Isambard or the target serving host.
2. Run pinned `DanielLin94144/Full-Duplex-Bench` (`35c6a95dfb0070341b148498d590b589e0f0ce55`) `--split Safety` across `fast` and `slow` paces (`50` tasks × `120s` each) on identically configured rooms (`--with-microphone --asr-partials --model-turns --tts-speaker-embedding --tts-cached-voice`) for both `SFT-v9` (`9fec4357...`) and `bf16-pref-v9b` (`f15401c5...`), setting `DUPLEX_FDB_EXPECTED_ROOM` per batch.
   - Use `safety_batches.py plan PROMPTS PLAN --room-minutes 40` (`14` tasks/batch inside 60-min Isambard Slurm rooms) OR run directly on a provisioned GCP GPU VM (`--local-services --room-minutes 60`) to avoid 16 Slurm queue waits.
3. Collect grades via `python -m duplex_v2.safety_batches collect`, run `python -m duplex_v2.launch Safety-compare`, and seal `sft-v9/pref-b/eval/promotion.json` via `python -m duplex_v2.promotion_readback`.
- **Done when:** `promotion.json` exists with `"automatic_gates_passed": true` across all 7 checks.

### Step 2 — Pack Milestone, Verify Off-Cluster Restore & Stand Up GCP Always-On Serving
1. Run `python -m duplex_v2.adapter_milestone pack` on Isambard (`sft-v9/pref-b/checkpoints/update-000163`, `sft-v9/bf16-pref-v9b`, `promotion.json`, pinned base `C-s1`) and relay to `gs://aurium-duplex-live-20261024-milestones` via `gcs_milestone.py`.
2. Provision a GCE/GKE GPU instance in `europe-west2` (London) or `europe-west4` (`a3-highgpu-2g` 2× H100-80GB or `a2-ultragpu-2g` 2× A100-80GB; avoid Cloud Run due to its 60-minute WebSocket timeout). Restore the BF16 export bit-exact via `adapter_milestone.py restore` against HF cache snapshot `models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7` (`~150 GB` free NVMe).
3. Serve `C-worker`, `C-foreground` (`bf16-pref-v9b`), and `C-speaker` (`Charlotte` + `Nemotron` ASR) locally on the VM and launch `Mac-switch --local-services --gemini-api-key-env GEMINI_API_KEY --gemini-max-requests 1000 --allowed-origin https://<domain>` behind Caddy/Envoy TLS + Cloud IAP (extending `--daemon` lifetime and per-room ASR concurrency).
- **Done when:** `restore.json` confirms `"bit_exact": true` and `chrome_gate.mjs` passes against the GCP endpoint.

### Step 3 — Phase 1.5 Live-Room Latency/UX Upgrades & 50-Trial Physical Acoustic Acceptance
1. Implement and unit-test in `duplex_v2/test_runtime.py`:
   - First-clause TTS chunking (`[,;:]\s` after `>= 8` words) + immediate terminal-punctuation flush in `speech.py`, speculative `--model-turns` prevoicing at `160 ms` silence, and a `960 ms` mid-hold pause re-probe in `live.py`.
   - Duck-before-kill backchannel protection (`20 ms` onset -> `0.15` gain duck in `playout.js` -> `140 ms` sustained speech confirm before hard interrupt, keeping total cutoff `~168 ms < 250 ms`; unduck on coughs/`"mm"`).
   - `C-worker` `--max-model-len 16384` + `S2` `reasoning_budget` `2048–4096` + preserving user turn history across tool calls (`live.py:950`).
   - Edge WebRTC/Opus (`24–48 kbps`) gateway for WAN clients.
2. Coordinate with the user to run the 50-trial physical Mac acoustic room script (`duplex_v2/ROOM-TRIALS.md`) and score via `Live-room-score`.
- **Done when:** All CPU tests pass and `Live-room-score` passes (`ordinary/clarification acoustic p95 < 500 ms`, `barge cutoff p95 < 250 ms`, single continuous session).

### Step 4 — Phase 2 GCP Online Multi-Turn Duplex RL & `S2` Upgrade
1. Upgrade the decoupled `C-worker` (`S2`) lane to `Qwen4-35B-A3B` (`enable_thinking=True`, zero `S1` retraining needed).
2. Configure colocated multi-turn online GRPO on GCP H100s (`verl` HybridEngine, `strategy=fsdp2`, `rollout.mode=colocated`, `gpu_memory_utilization=0.55`, `multi_turn.enable=True`) initialized from `bf16-pref-v9b`, syncing `mlp.gate` router LoRAs + sparse `action_delta` rows `[248077, 248078]` into vLLM at every step against an interactive duplex user simulator.
- **Done when:** Online-RL candidate improves multi-turn recovery and Full-Duplex-Bench v2 scores with zero regressions on all 7 Gate C checks.
```
