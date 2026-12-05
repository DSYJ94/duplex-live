# Autonomous `/goal` Execution Plan — Duplex Live (Hybrid + Audio-Native Thinker-Talker, 5 December 2026)

Paste the `/goal` prompt below into the next execution agent session after refreshing `gcloud auth login` and a valid OpenAI Realtime key (`duplex-gpt-live`):

```markdown
/goal Drive `duplex-live` (`codex/duplex-v2-sprint`) end-to-end from our 6/7-qualified Gate C candidate `bf16-pref-v9b` to a production-ready, GPT-Live / Thinking Machines-calibre full-duplex system across BOTH our **Prosody-Augmented Streaming Hybrid (Track A)** and our **Audio-Native Thinker-Talker Stack (Track B)**:
1) Cleanly commit the uncommitted Phase 1.5 working tree, seal Gate C (`Safety-compare` + `promotion.json`), restore onto an always-on GCP GPU endpoint, and complete the 50-trial physical room acceptance;
2) Build production-grade `S1 <-> S2` orchestration (Answer-Then-Deepen shadow `S2` + Net-Utility Online RL + `Qwen4-35B-A3B` `S2` + multi-voice persona bank) and complete Track A (Prosody-Augmented Hybrid + `verl` Online Multi-Turn GRPO);
3) Execute Track B (Audio-Native Thinker-Talker without knowledge pretraining) across **Small `S1` Thinkers** (`Qwen3.6-35B-A3B` / `Qwen3-Omni-30B-A3B`) and **Large `S1` Thinkers** (`Qwen3.5-122B-A10B`, `Mistral Small 4`, `gpt-oss-120b`, `Qwen3-235B-A22B`) and **both pluggable Talker paths** (`--talker=qwen3-tts` and `--talker=neural-talker` conditioned on `(h_t, y_t, e_spk)`).

Keep this goal active and execute autonomously until EVERY milestone below has hash-verified receipts in `HANDOFF.md`. Pause to ask the user ONLY when (a) an external credential (`gcloud` or OpenAI Realtime) fails preflight, (b) owner approval is required by `AGENTS.md` (deleting files/checkpoints or `git push`), or (c) the room is preflighted for the human-spoken 50-trial physical Mac recording.

## 1. Authoritative Context (Read First)
1. `AGENTS.md` and `docs/STORAGE-AND-RETENTION.md` — storage, HF cache reuse, and dirty-worktree rules.
2. `duplex_v2/ROADMAP.md` — canonical phased plan covering Gate C, Phase 1.5 GCP/WebRTC, Phase 2 Online RL + Production `S1/S2` + Track A Hybrid, and Phase 2.5/v3 Track B Audio-Native Thinker-Talker.
3. `docs/PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md` and `docs/AUDIO-NATIVE-DUPLEX-AND-THINKER-TALKER-RESEARCH-2026-12-05.md` — Gate C SHA-256 lineage, GCP architecture, `S1/S2` balance design, multi-voice conditioning, and `Freeze-Omni` / `Qwen3-Omni` training specs.
4. Top `5 December 2026` entries in `HANDOFF.md` and `duplex_v2/ROOM-TRIALS.md`.

## 2. Hard Guardrails
- **Selective Git staging only:** Stage ONLY explicit paths in `duplex_v2/`, `HANDOFF.md`, and `docs/` that belong to each logical commit (`git add <paths>`). Never run `git add .`, `git add -A`, `git clean`, or `git checkout --`, and never `git push` or delete checkpoints/files without explicit owner approval. (Note: the Phase 1.5 and Phase 2 working tree was already cleanly committed in `509880c4`, `26aad523`, and `4478a2bb`.)
- **Preserve sealed Gate C lineage (`/lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`):**
  - Base `Qwen/Qwen3.6-35B-A3B`: `345d467b117d1fd5eda9b879a5988de9ae5f47a7`
  - `SFT-v9` (`update 302`): `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`
  - Preference admission: `86b2078d5783d6ca7f147ac174c2631cfe9a21be6a01e58a22ede4707fb979e1`
  - Candidate `bf16-pref-v9b` (`update 163`): `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`
- **`promotion_readback.py` rule:** Pass `--arithmetic`, `--clarification`, `--context` from `sft-v9/pref-b/eval/frozen-text-decks/*` (omit `--deployed-text`).

## 3. Milestones & Binary Completion Criteria

### Milestone 1 — Seal Gate C (`Safety-compare` + `promotion.json`)
- Preflight OpenAI Realtime (`POST /v1/realtime/client_secrets`) and `gcloud` auth immediately; stop and report if either credential fails.
- Run pinned `Full-Duplex-Bench v2` (`35c6a95d` + `fdb_realtime_ga.patch` + `fdb_capture_binding.patch` + `fdb_capture_clock.patch`) `--split Safety` (`fast` and `slow`, `50` tasks × `120s`) on `SFT-v9` and `bf16-pref-v9b`, collect grades via `safety_batches.py`, run `Safety-compare`, and seal `sft-v9/pref-b/eval/promotion.json`.
- **Done when:** `promotion.json` records `"automatic_gates_passed": true` across all 7 checks.

### Milestone 2 — Always-On GCP GPU Endpoint & 50-Trial Physical Room Acceptance
- Pack `bf16-pref-v9b` with `adapter_milestone.py pack`, relay to `gs://aurium-duplex-live-20261024-milestones`, and verify `restore.json` (`"bit_exact": true`) on GCE/GKE (`europe-west2` `a3-highgpu-2g` or `a2-ultragpu-2g`).
- Serve `Mac-switch --local-services --daemon` with the Phase 1.5 upgrades (clause-first TTS, `140 ms` duck-before-kill, `960 ms` pause recheck, `16,384`-context `C-worker`, per-room ASR replicas, WebRTC/Opus + TURN, HTTPS/IAP), verify `chrome_gate.mjs` (`<= 550 ms` playout, `< 250 ms` cutoff, `0` underruns), and coordinate + score the 50-trial physical Mac room acceptance (`Live-room-score`).
- **Done when:** `chrome_gate.mjs` passes on GCP over HTTPS/WSS and `Live-room-score` passes (`ordinary/clarification p95 < 500 ms`, `barge cutoff p95 < 250 ms`).

### Milestone 3 — Phase 2: Production `S1`/`S2` Balance, Multi-Voice Bank & Track A (Prosody Hybrid + Online RL)
- **Production `S1`/`S2` Orchestration:** Qualify `Qwen/Qwen4-35B-A3B-FP8` on `C-worker` (`S2`), wire synchronous `<5 ms` deterministic `S1` micro-tools (`worker_math.py`), and implement **"Answer-Then-Deepen" speculative shadow `S2`** (`S1` speaks high-confidence framing in `<400 ms` while parallel `S2` verifies/deepens `2–3 s` later).
- **Online Multi-Turn GRPO (`verl` + Rollout Correction):** Use fast colocated vLLM generation (`gpu_memory_utilization=0.55`) with Truncated/Masked Importance Sampling (`rollout_corr` — do NOT use `6.5 tok/s` FSDP2 token-by-token generation), syncing `mlp.gate` router LoRAs + `[248077, 248078]` action rows, and optimizing 4–8 turn episodes + **Net-Utility `S1`/`S2` routing rewards** ($R = \text{Quality} - \lambda \cdot \text{WaitCost}$).
- **Track A Prosody + Multi-Voice:** Add 24 kHz acoustic prosody tags (F0 slope, energy drop, vowel lengthening, laugh/sigh) to `PartialTurnEndpoint`, and build a pre-warmed **multi-voice persona bank** (male/female, accents, consented cloning via `voice_intake.py` + `voice_panel.py`).
- **Done when:** Track A Online-RL Prosody Hybrid beats `bf16-pref-v9b` on multi-turn recovery, `S1`/`S2` routing utility, and `Full-Duplex-Bench v2` with zero Gate C regressions and $\ge 4.0/5.0$ MOS across multiple voices.

### Milestone 4 — Phase 2.5 / v3: Track B Audio-Native "Thinker-Talker" (Small vs. Large Thinkers × Dual Talkers)
- **Shared Frozen Audio Ear + Per-Thinker Projector:** Integrate a shared frozen streaming audio encoder (`Qwen AuT` or causal `Whisper-large-v3`); for each Thinker, keep MoE experts 100% frozen and train only a 2-layer MLP audio projector (`d_audio -> d_model`) + `r=32` duplex LoRA (`mlp.gate` + `<|wait|>`/`<|backchannel|>` + `S2` tools) on paired speech-text + duplex audio streams.
- **Small vs. Large `S1` Thinker Bake-Off:**
  1. *Small `S1` (`1× H100`):* `Qwen/Qwen3.6-35B-A3B` (`Freeze-Omni` graft) and `Qwen/Qwen3-Omni-30B-A3B` (`Apache 2.0` pre-aligned `AuT`).
  2. *Large `S1` (`1–4× H100` FP8/MXFP4):* Benchmark license-clean 100B+ sparse MoEs (`Qwen/Qwen3.5-122B-A10B`, `Mistral Small 4` `119B-A6.5B`, `OpenAI gpt-oss-120b` `117B-A5.1B`, and `Qwen/Qwen3-235B-A22B`) and select the top latency/IQ winner for audio-projector + duplex LoRA training.
- **Dual Pluggable Talkers (`--talker=qwen3-tts | neural-talker`):**
  1. *Path 1 (`Qwen3-TTS` Mouth):* Stream Thinker tokens $y_t$ into the multi-voice `Qwen3-TTS` bank (`0` Talker training).
  2. *Path 2 (Trainable Neural Talker):* Freeze the trained Audio-In Thinker and train a streaming codec Talker (`12–25 Hz` AR + causal `Code2Wav`) conditioned on **Thinker hidden states + tokens $(h_t, y_t)$** and **speaker embedding $e_{\text{spk}}$** for native prosody/emotion transfer and multi-voice switching.
- **Final Goal Done When:** Track B (Small vs. Large Audio-Native Thinker × Path 1 vs. Path 2 Talker) is trained, evaluated head-to-head against Track A Hybrid on Gate C, `Full-Duplex-Bench v2`, rare-entity/accented speech, and `voice_panel.py` MOS, and the winning production configuration is deployed on the persistent GCP endpoint with complete receipts in `HANDOFF.md`.
```
