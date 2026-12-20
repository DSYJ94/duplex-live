# Duplex v2 Roadmap (Gate C Seal -> GCP Production Serving -> Online Duplex RL)

## 19 December 2026 — Milestone 2 sealed (s2v24, 12/12 gates, Wave 27)

Milestone 1 established the 7/7 Gate C hybrid baseline. Milestone 2 sealed the three-component audio-native foreground, including continuous audio history, learned floor actions and asynchronous delegation. The Chief Architect approved the Wave 26 winner at SFT step 135. [Reproduction and limitations](../README.md#empirical-results) include the speaker-disjoint validation policy.

The GCP browser audition path has an optional bundle integrity check and session response pacing. Deployment and browser audition on an active host remain operator steps. Wave 27 leaves GCP VMs unchanged.

Milestone 3 will align `model.visual.merger` for live video and screen duplex and test the unmodified Qwen4-FP8 visual S2 worker. The 2/12 zero-shot OCR result requires new grounding evidence before qualification.

---

*Updated: 2026-12-09 (`codex/duplex-v2-sprint`)*  
*Detailed primary-source audit & architecture spec:* [PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md](../docs/PRODUCTION-READINESS-AND-PLAN-REVIEW-2026-12-05.md)

## Historical review checkpoint — 14 December 2026 (Wave 10)

**Permanent Track B Audio-Native Rule:** Track B stays strictly **3-component audio-native** (`Streaming Causal Ear -> MoE Thinker -> Talker`), targeting `GPT-Live` / `Gemini Live` production quality. Do **not** stack external turn-taking classifiers (`Smart Turn v2`), ASR text decoders, or external routing models (`EmbeddingGemma-2`) onto Track B's serving path; keep external hybrid helpers strictly scoped to **Track A**.

Wave 10 patches all 4 closed-loop runtime defects observed in `run-jnipl_qn` (`client_playing` reversible barge-in, commit-only conditional silence arming + post-disarm wake-turn `stay_silent` tool suppression, Track B native streaming `<|wait|>` pause probing + clause streaming TTS, and browser `quietLimit` reduction) while launching parallel Isambard jobs for Track B (`nemotron-fastconformer-0.6b` causal streaming Ear, `s2v8` zero-ASR multi-turn `history_audio_turns` + `<|wait|>`, Path 2 `Code2Wav` waveform proof) and Track A (`EmbeddingGemma-2` hybrid router fit).

## Previous review checkpoint — 9 December 2026

Phase 1 is **100% DONE**: Gate C automated promotion is **SEALED 7/7** (`automatic_gates_passed: true`, `promotion.json` SHA-256 `a5d546d23206d3e21afbc4ffd2ec40fb41efd3a6b73ee45279d51802889ba061`), the promoted `bf16-pref-v9b` adapter milestone is packed on Isambard (Slurm `9205579` `COMPLETED`, `milestone.json` SHA-256 `b11b64ca7aa95865ad20fdce58856b76cde22863d9170a444069983e234f5a3c`, `392` verified merge tensors), relayed to GCS (`manifest_sha256` `4b0c57f45901ddce534f0791716d1bbd5d531875c163c40682bef17200858276`, `1,532,531,811` bytes across `36` files, `gcs-milestone-receipt.json` SHA-256 `a75b375e38c6820025f28d6bbfbb58a3bdff6306ad2677ed1354d23b779362b6`), and restored bit-exact on GCP (`duplex-live-restore`, `europe-west4-b`, stopped `TERMINATED`; `gcp-restore.json` SHA-256 `14e40453d9ff8681a4010deaac5631cf46d471f0f4da340387c7b177b5849f23`, `bit_exact: true`, `max_merge_ulp: 1`). Offline CPU suite (`test_runtime.py`, `test_phase2_and_audio_native.py`, `test_gcp_ephemeral.py`) passes **224 passed, 17 skipped** (`0 failed`), and the `ec244560` Turn-1 hold-limit fix eliminated `empty_B` (`7/14 -> 0/14`) in an isolated live `room-03` sanity check (`mean` `3.571 -> 4.214`). All 4 GCP GPU quota requests (`europe-west4` Spot H100 `2` & Spot A100 `1` + Standard A100 `1`; `us-central1` Spot H100 `2`, Standard A100 `1`, Spot A100 `1`) are approved. Speechify **Simba Duet** private-beta access is active (`duplex_v2/simba_duet.py`, 12-episode British pilot sealed with `0` warnings, `2,308` billable chars, `provenance_sha256` `16c4150e917803cb9b8acda22dd08f3b7b3db75263f4b556dccca91c50601102`), and the `SOV-Omni-1-Mini` Interactive Browser Audition remains parked/ready.

Resume at **Phase 1.5**: stand up GCP serving (`europe-west4` Spot `a3-highgpu-1g`/`2g` or `a2-ultragpu-1g`, with `us-central1` fallback), pass the HTTPS/WSS Chrome gate, and complete the 50-trial physical Mac acoustic room acceptance ([ROOM-TRIALS.md](ROOM-TRIALS.md)) before Phase 2 online RL.

## Current Status (`bf16-pref-v9b` — Phase 1 Complete: 7/7 Gate C + GCS Relay + Bit-Exact GCP Restore)
- **Lineage (`$STAGE = /lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`):**
  - Base `Qwen/Qwen3.6-35B-A3B` (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`) -> Rank-32 LoRA `SFT-v9` (`update 302`, `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`) -> Clipped offline GRPO **`bf16-pref-v9b`** (`update 163`, `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`).
- **Completed & Sealed Gate C Checks (`sft-v9/pref-b/eval/`):**
  - **Arithmetic:** `94/94` (`prefv9b-arithmetic-reviewed.json`, `51ddf434...`) & **QA Retention:** `94/94 -> 94/94`, `0.0` drop (`qa-retention.json`, `cdc8657f...`).
  - **Clarification:** `16/16` clarify (`0` guessed), `16/16` direct answer (`clarification-reviewed.json`, `a0f6d4e9...`).
  - **Multi-Turn Context:** `84/96` both turns vs `74/96` baseline (`context-reviewed.json`, `9f15c3b5...`; deployed-gold diagnostic: `89/96`).
  - **Streamed Register (`model_turns`):** `19/19` (`10` wait, `4` redirect, `5` cancel; `0` premature/stale/duplicate; `register/grades-reviewed/summary.json`, `d73ac3ad...`).
  - **Timing Hold Diagnostic:** `227/227` mid-thought holds (`timing/summary.json`, `2d054272...`).
  - **Muted Chrome Gate:** `passed=true`, `542.43 ms` ordinary playout (`<= 550 ms`), `69.57 ms` barge cutoff (`< 250 ms`), `0` underruns, `0` stale packets/results, live `Qwen3.6-35B-A3B` <-> `Gemini` swap (`chrome-gate/chrome-result.json`, `bda8a2f8...`).
  - **Full-Duplex-Bench v2 `Safety-compare` (Sealed 9 Dec 2026):** `gpt-realtime-2025-08-28` + `whisper-large-v3-turbo` (`0` hallucinations) + `gemini-3.1-flash-lite`, `200` live sessions (`fast`: `3.340` vs. `3.000`, `14/8`; `slow`: `3.420` vs. `2.960`, `13/8`; overall `+0.400`, `5/5` non-regression checks `true`, `safety-compare.json`, `3d11f793...`).
- **Phase 1.5 Remaining Items:**
  1. **GCP Serving Deployment & HTTPS/WSS Chrome Gate** (`europe-west4` Spot H100 `a3-highgpu-1g`/`2g` or `a2-ultragpu-1g`, `us-central1` fallback).
  2. **50-Trial Physical Mac Acoustic Room Acceptance** ([ROOM-TRIALS.md](ROOM-TRIALS.md)).

---

## Phase 1 — Seal Gate C & Off-Cluster Milestone
1. **Run `Safety-compare` (`fdb_chrome_adapter.mjs` + `safety_batches.py`):**
   - Execute pinned `DanielLin94144/Full-Duplex-Bench` (`35c6a95dfb0070341b148498d590b589e0f0ce55`) `--split Safety` (`fast` and `slow`) on identical `--model-turns --asr-partials --tts-speaker-embedding --tts-cached-voice` rooms for `SFT-v9` and `bf16-pref-v9b`.
   - **Examiner selection policy:** Qualify **`gpt-realtime-2.1-mini`** on a 1-case (`120 s`) live capture + ASR + Gemini judge check first; if examiner role adherence and adversarial quality are solid, run both arms (`SFT-v9` and `bf16-pref-v9b`) with `gpt-realtime-2.1-mini`, otherwise upgrade both arms to **`gpt-realtime-2.1`**.
   - Use `--room-minutes 40` (`14` tasks/batch) inside 60-min Isambard Slurm allocations, or run against an ephemeral GCP GPU VM (`--local-services --room-minutes 60`).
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
   - Launch `Mac-switch --local-services --gemini-api-key-env GEMINI_API_KEY --allowed-origin https://<domain>` behind Caddy/Envoy TLS + Cloud IAP. Use the committed `--daemon` supervision and per-room ASR replicas, then verify restart and concurrency on that endpoint.
   - *Completion criterion:* Muted Chrome Gate passes end-to-end against the `https://` GCP endpoint with zero SSH tunnels or Slurm jobs.
2. **Sub-400 ms Streaming Speech & Turn-Taking Polish (`--model-turns`):**
   - Clause streaming, the 960 ms mid-hold re-probe and ducking before confirmed interruption are committed. Measure their first-playout and cutoff behavior on the deployed endpoint.
   - The committed worker uses a 16,384-token context and a 2,048-token reasoning budget. Verify task completion and spoken history under concurrent load.
   - WebRTC microphone transport and Opus replies are committed with muted Chrome and relay fixture evidence. Qualify both directions over the GCP WAN path.
   - The earlier 160 ms speculative-prevoicing proposal remains outside the verified completed feature set. Qualify any such change separately after the current release gates.
3. **50-Trial Physical Mac Acoustic Room Acceptance:**
   - Run the physical speaker-and-microphone room trials in [ROOM-TRIALS.md](ROOM-TRIALS.md) and score with `Live-room-score` (`ordinary/clarification acoustic p95 < 500 ms`, `barge cutoff p95 < 250 ms`, single continuous session).

---

## Phase 2 — Medium-Term (GCP Credits): Online Multi-Turn RL, Production `S1`/`S2` Balance & Prosody Hybrid
1. **Colocated Multi-Turn Online GRPO (`verl` + FSDP2 + vLLM on GCP H100s):**
   - Start only after Gate C is 7/7 and the restored GCP endpoint passes its live Chrome gate. Keep the archived FSDP2 causal-prefix probes as diagnostic evidence.
   - Use fast vLLM generation with qualified verl truncated/masked importance-sampling correction for the observed DeltaNet/MoE score offsets. Preserve router and action-row sync, reject partial weight publication, and qualify corrected updates before admitting training.
   - Initialize from `bf16-pref-v9b` on `a3-highgpu-8g` (`8× H100-80GB`), running `verl` HybridEngine (`strategy=fsdp2`, `rollout.mode=colocated`, `gpu_memory_utilization=0.55`, `multi_turn.enable=True`).
   - Sync **all** trainable adapter tensors (`mlp.gate` router LoRAs + sparse `action_delta` rows `[248077, 248078]` on `embed_tokens` and `lm_head`, `sft_lora.py`) into vLLM before each rollout step.
   - Train 4–8 turn episodes against an interactive duplex user simulator (hesitations, overlapping barge-in pivots, hedged/explicit cancellations, `S2` receipt arrivals) with Vertex/Gemini rubric judging and KL `0.04` anchor to `bf16-pref-v9b`.
   - *Completion criterion:* Online-RL export improves multi-turn recovery and Full-Duplex-Bench v2 scores while preserving all 7 Gate C promotion thresholds.
2. **Production-Grade `S1` vs. `S2` Orchestration & `Qwen4` Worker Upgrade:**
   - **"Answer-Then-Deepen" Speculative Shadow `S2` + `EmbeddingGemma-2` Audio Pre-Router:** On non-trivial open-ended prompts, `S1` delivers high-confidence framing immediately (`<400 ms`) while silently launching `S2` in parallel; when `S2` finishes `2–3 s` later, `live.py` weaves verified deeper details or corrections seamlessly into `S1`'s continuation (dropping redundant shadow receipts). Pair `--shadow-s2` with `AudioComplexityRouterHead` (`google/embeddinggemma-2` 768-dim normalized audio embedding logistic classifier, threshold `0.5129` — `SOV-Omni-1-Mini` pattern) to gate speculative Shadow `S2` / extended thinking directly from 16 kHz user audio (~60–75% fewer wasted `S2` calls on routine turns) plus `expects_spelling()` patience windows for letter-by-letter dictation.
   - **Net-Utility Online RL Routing Calibration:** Score paired direct-`S1` vs. `delegate_task` rollouts under $R = \text{AnswerQuality} - \lambda \cdot \text{DelegationWaitCost}$ during Phase 2 GRPO so `S1` learns its true capability boundary directly from reward contrast.
   - **Synchronous `<5 ms` `S1` Micro-Tools + Decoupled `Qwen4-35B-A3B` `S2`:** Expose deterministic local math/unit/date helpers (`worker_math.py`) synchronously to `S1`, and swap `Qwen4-35B-A3B` (`enable_thinking=True`) into the asynchronous `C-worker` (`S2`) lane (`0` `S1` retraining needed).
   - Released candidate for the separate H100 worker is official `Qwen/Qwen4-35B-A3B-FP8` at `4d35041fcd017a5608bd83bb65388757919d029c`. Keep official BF16 revision `849378c8db0d4537b7c6731738147378729d8920` as the numerical comparator. The upstream recipe describes about 39.7 GB of GPU-resident FP8 weights and 20.5 GB of host n-gram tables before runtime headroom. The H100 text-only recipe uses the Qwen4 reasoning parser and one GPU. Its JSON digest is `a48beef4443564f63d2d6d96866205db444c041894eea87a9daa3e82515f7b34` and the recipe image's Linux amd64 manifest is `vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`. Verify the candidate driver and inference on the actual worker. [Official FP8 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/commit/4d35041fcd017a5608bd83bb65388757919d029c) · [Upstream H100 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.json?hardware=h100&features=reasoning,text_only) · [Docker Hub manifest metadata](https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4)
   - Qualify the new worker on its own endpoint and keep the existing Qwen3.6 worker as the comparator. Verify the Qwen4 tokenizer and reasoning parser, the worker budget and final-only response handling at `reasoning_effort=high`, and run the same frozen S2 tasks with a mid-session switch, redirect and cancellation. Require correct grounded results, zero leaked reasoning or retired receipts, and record completion time under matched load before promoting the worker. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
3. **Track A (Hybrid Production Baseline) — Prosody-Augmented Streaming Hybrid & Multi-Voice Bank:**
   - Augment `PartialTurnEndpoint` (`[pause_ms=...]`) with continuous frame-level acoustic/prosody features from the 24 kHz mic stream (trailing F0 pitch slope, energy drop, vowel lengthening, and laugh/sigh tags) alongside `Nemotron` lexical partials.
   - Expand `QwenSpeaker.cached` (`--tts-speaker-embedding`) from single `Charlotte` into a pre-warmed **multi-voice persona bank** (male/female, UK/US/international accents, plus explicit-consent studio/user voice cloning gated by `voice_intake.py` permission digests and `voice_panel.py` MOS checks).

---

## Phase 2.5 / v3 — Track B (Committed Parallel Track): Audio-Native "Thinker-Talker" Duplex Stack
*Primary-source design & literature review:* [AUDIO-NATIVE-DUPLEX-AND-THINKER-TALKER-RESEARCH-2026-12-05.md](../docs/AUDIO-NATIVE-DUPLEX-AND-THINKER-TALKER-RESEARCH-2026-12-05.md)

Execute an audio-native training track alongside the Prosody-Augmented Hybrid (Track A), removing the `Nemotron` STT text choke point while keeping pretrained MoE experts **100% frozen** (zero world-knowledge pretraining, zero modality interference):

1. **Reusable Frozen Audio Ear + Ultravox-Compatible SwiGLU Projector (`Freeze-Omni` / `SOV-Omni-1-Mini` Pattern):**
   - Keep a **shared frozen streaming audio encoder** (`Qwen AuT` or `whisper-large-v3-turbo` with optional rank-8 encoder LoRA) reusable across every Thinker scale; train only a Thinker-specific **`UltravoxProjector`** (`8×` frame stacking [`6.25 Hz`, 375 audio tokens/min] -> `RMSNorm` -> `SwiGLU` -> `RMSNorm` -> `Linear`, `~53M` params) for native zero-plugin `vLLM >= 0.32.0` (`UltravoxModel`) serving (matching our pinned Isambard `omni-v032-arm64-cpu.sif` image), following the 4-stage audio-alignment curriculum (`100k` transcription -> `50k` frozen-LLM text-to-audio distillation -> spelled-out identifiers/codes -> `~75–100 hrs` accented English) + our `r=32` duplex LoRA (`mlp.gate` routers + `<|wait|>`/`<|backchannel|>` + `S2` tools).
2. **Small vs. Large `S1` MoE Thinker Experiment Matrix:**
   - **Small `S1` Thinker (`1× H100` serve):**
     - **`Qwen/Qwen3.6-35B-A3B`** (`~3B` active, `UltravoxProjector` / `Freeze-Omni` graft — direct controlled A/B against Track A `bf16-pref-v9b`), **`Qwen/Qwen3-Omni-30B-A3B`** (`Apache 2.0`, `arXiv:2509.17765`, pre-aligned `20M`-hr `AuT` encoder), and **`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`** (`31.4B` dense `Gemma 4`, `Apache 2.0` — Isambard batch probe parked; scheduled for **Interactive Browser Audition** with `Charlotte Qwen3-TTS` tomorrow).
   - **Large `S1` Thinker (`1–4× H100` FP8/MXFP4 serve — Candidate Bake-Off):**
     - **Primary:** **`Qwen/Qwen3.5-122B-A10B`** (`122B` total / `10B` active, `2× H100` FP8 — same DeltaNet+MoE family and tokenizer, `3.5×` knowledge capacity).
     - **Comparators:** **`Mistral Small 4`** (`119B` / `6.5B` active, `Apache 2.0`, `1–2× H100`), **`OpenAI gpt-oss-120b`** (`117B` / `5.1B` active, `Apache 2.0`, `1× H100` MXFP4 with reasoning-channel suppression), and **`Qwen/Qwen3-235B-A22B`** (`235B` / `22B` active, `Apache 2.0`, `4× H100`).
3. **Dual Pluggable Talker Paths (`--talker=qwen3-tts | neural-talker` on the Same Thinker):**
   - **Talker Path 1 (`Qwen3-TTS` Mouth — Zero Talker Training):** Feeds the Audio-In Thinker's streamed text tokens $y_t$ directly into `Qwen3-TTS` (`Charlotte` + multi-voice speaker-embedding bank, `~22 ms` first chunk) for immediate deployment and clean input-side A/B testing.
   - **Talker Path 2 (Trainable Hidden-State-Conditioned Neural Talker):** Freezes the trained Audio-In Thinker and trains a streaming codec Talker (`12–25 Hz` multi-codebook AR + causal `Code2Wav` ConvNet) conditioned jointly on **Thinker hidden states + tokens $(h_t, y_t)$** and **target speaker embedding $e_{\text{spk}}$**, preserving emotional prosody/emphasis from $h_t$ while supporting multi-voice switching and consented voice cloning without touching the Thinker.
4. **Authorized Synthetic Two-Channel & Full-Duplex Data Supplements (`Simba Duet` + `gpt-live-1.1`):**
   - **Speechify `Simba Duet` (Primary Two-Channel Full-Duplex Supplement — Active 10 Dec 2026, `duplex_v2/simba_duet.py`):** Private-beta access enabled under `simba-duet-1.0` (`24 kHz` stereo PCM16 WAVs, `20,000 chars/UTC day` default beta cap). `duplex_v2/simba_duet.py` provides strict Section 3.4 anchor/limit validation, L/R channel splitting, resumable ADR-0003 `closed-content` provenance receipts, and a 12-episode British stock-voice duplex pilot (`alec`/`archie` user + `beatrice_32` assistant, `2,308` chars, `132.4 s`, `0` warnings, `provenance_sha256` `16c4150e917803cb9b8acda22dd08f3b7b3db75263f4b556dccca91c50601102`). Eliminates source-separation collapse during overlapping speech for Track A prosody, Track B audio-native training, and Talker Path 2.
   - **OpenAI `gpt-live-1.1` (`closed-content`, ADR-0003 Amendment A):** Under [ADR-0003 Amendment A](../decisions/0003-provenance-classes.md) (project enterprise agreement clearing `closed-content` generally with automatic provenance tagging) and [VOICE-RECORDING.md](VOICE-RECORDING.md), `gpt-live-1.1` (`POST /v1/live/sessions`, `\$0.05/min` active / `\$0.02/min` standby) is an authorized synthetic source for Track B full-duplex prosodic audio distillation, realistic interrupting human user simulation, and multi-voice persona generation — tagged per stream with `provenance_class="closed-content"`, `model="gpt-live-1.1"`, voice, date, request ID, and waveform SHA-256 to preserve purge-by-source hygiene.
   - *Completion criterion:* Head-to-head blind evaluation of Track B (Small vs. Large Thinker × Path 1 vs. Path 2 Talker) against Track A Hybrid on Gate C, `Full-Duplex-Bench v2`, accented/noisy entity speech, and `voice_panel.py` MOS.

---

## 2026-12-12 Adversarial Audit & High-Velocity Track-B-First Execution Waves
*Evidence audit:* [DUPLEX-EVIDENCE-2026-12-12.md](../docs/DUPLEX-EVIDENCE-2026-12-12.md) · *Runtime diagnosis:* [PLAN-REVIEW-2026-12-10-UNIFIED-DUPLEX.md](../docs/PLAN-REVIEW-2026-12-10-UNIFIED-DUPLEX.md)

- **Strategic North Star (Owner Directive, 12 Dec 2026):**
  1. **Track B (Modular, Portable Audio-Native "Thinker-Talker" — GPT-Live / TML Architecture) is the primary end-state goal**, with **Portable Streaming Ear** (`Nemotron-FastConformer 12.5 Hz` / causal-block `Whisper`) + **`25–46M` Ear Bridge** + **Upgradable MoE Thinker** (`Qwen3.6-35B-A3B` anchored on `bf16-pref-v9b`, upgradable to `Qwen4` / `122B+`) + **`15–30M` Bottleneck Prosody Bridge** + **Portable 12 Hz Neural Codec Talker** (`Qwen3-TTS-12Hz-1.7B` + `Charlotte` / `VoiceBank`). Track A remains active as our production safety baseline and live comparator (sharing 100% of the browser/gateway/mute/S2 runtime). After Wave 1's shared runtime fixes, R&D/GPU allocation shifts to **~70% Track B / 30% Track A**.
  2. **Synthetic Data Generation Cleared:** Full permission applies for multi-source synthetic generation (`gpt-live-1.1`, `Simba Duet`, `ElevenLabs`); do **not** pause synthetic data pipelines over legal/ADR FUD — fix ungrounded factual assertions, add client-delegation handling, quarantine evaluation prompts, and scale parallel async synthesis for Stage 2 duplex behaviors and Stage 3 Neural Talker prosody.
  3. **Maximum Execution Velocity:** No artificial 14-day calendar waterfall or multi-week manual data bureaucracy; execute in parallel, dependency-gated **Execution Waves (Waves 1–4)** measured in hours.
  4. **Checkpoint Hold Until Wave 1/2 Repairs Land:** Keep `bf16-pref-v9b` (`f15401c5...`) as the active baseline until Wave 1 runtime fixes and Wave 2 `v9b`-anchored training complete (`bf16-phase2-lora16-v3` initialized from raw base `Qwen3.6`; `9292246` `projector_llm_ce.pt` trained on `195` rows with `248044` vs `[248046, 248044]` EOS mismatch and `20/195` non-causal echo overlaps; `9291936` Stage 2 used a 3-tensor `Stage2JointHead` proxy; `Qwen3.6-35B-A3B` has `40` text layers).

- **Verified Code & Trainer Fixes (Wave 1 — Shared Gateway + Track B Trainer Overhaul):**
  1. **P0 Shared Gateway/Browser (`live.py`, `playout.mjs`/`serving/hybrid/playout.js`, `worklet.js`, `live.html`):** Decouple `barge_probe` capture from `speak()` producer lifetime and wire sample-cursor `pause()`/`resume()` (fixing 7/10 packet loss on `recognition_empty`); remove the `400 ms` hard drop-and-latch for early interruptions, fire early at `12` voiced windows / fast VAD, and expand preroll to `>=320 ms`.
  2. **P1 Session Mute & Protocol Hygiene (`live.py`, `speech.py`, `stream_asr.py`, `replay_chrome.mjs`):** Enforce deterministic session-level `MutePolicyState` output veto across unlimited distractors and `S2` readouts; buffer split `stay_silent` tool-name deltas in `speech.py`; switch `stream_asr.py` default to native British `"en-GB"` (`prompt_id=1`); disable unsolicited `--shadow-s2` by default; update `replay_chrome.mjs` cutoff window; set `lr=1e-4` in `test_torch_stage1_loop_if_torch_available`.
  3. **P0 Track B Trainer Overhaul (`track_b_train.py`):** Replace broken Stage 1 `F.interpolate` static-embedding regression and Stage 2 `Stage2JointHead` proxy with:
     - **Stage 1 (Portable Ear Bridge):** Causal `Nemotron-FastConformer-0.6B` (`12.5 Hz`, `1×`/`2×` stack) vs causal-block `Whisper-Turbo` (`4×` stack) -> SwiGLU Projector -> frozen `bf16-pref-v9b` trained with **joint Transcript Causal CE + Top-K Text-Teacher KL Logit Distillation**, dual-EOS `[248046, 248044]`, `enable_thinking=False`, and `assert missing_keys == []`.
     - **Stage 2 (Real Duplex Audio-Native Thinker LoRA):** Real 40-layer `Qwen3.6` rank-32 LoRA (`q/k/v/o` + `mlp.gate` + `<|wait|>`/`<|backchannel|>`/`stay_silent`/tools) trained on causal streaming prefixes with strictly causal room-echo + footstep/tap impulse mixing.
     - **Stage 3 (Portable Path 2 Neural Codec Talker):** Lightweight `HiddenStateTalkerBridge` (`2048 -> 256 -> Qwen3-TTS-12Hz-1.7B`) conditioned on frozen Audio-In Thinker hidden states $h_t$, text tokens $y_t$, and `Charlotte`/`VoiceBank` speaker embeddings.

- **Dependency-Gated Execution Waves (Fastest Possible Cadence):**
  - **Wave 1 (Immediate Parallel Build — Hours 0–4):** Land all shared P0/P1 runtime + `track_b_train.py` fixes (`100%` CPU + Torch tests green); run automated 64-pair audio-grounding & prefix-drift diagnostic on `1× GH200` (~15 min); stage `50–100h` real speech (`LibriSpeech` + `Common Voice en-GB` + `AMI train`) on Isambard `/lus` with pre-extracted Ear features while running parallel async `gpt-live-1.1` (with client delegation handler) + `ElevenLabs` + `Simba Duet` duplex/prosody synthesis (decontaminated & fact-grounded).
  - **Wave 2 (Ear Bridge KL Distillation + Track A `<400 ms` Speculation):** Train Track B Stage 1 Ear Bridge (`Nemotron 12.5 Hz` & causal `Whisper`) against frozen `bf16-pref-v9b` on `2×4` / `4×4` GH200 (`>=85–90%` paired entity ranking under causal streaming); in parallel enable Track A private speculative `S1` + `PreparedSpeech` clause priming (`<400 ms` p95) and `v9b`-anchored LoRA `v4`.

---

## 2026-12-13 Wave 5/6 Checkpoint & Course Corrections

- **Proven & Uploaded to GCS (`gs://aurium-duplex-live-20261024-milestones/duplex-v2/`):**
  - **Track A `v4` (`track-a-v4/`, `bf16-pref-v9b` PEFT LoRA, `444` multi-turn rows):** `silence_recall=97.78%` (`44/45`), `silence_precision=100.0%` (`44/44`), `wake_release_accuracy=100.0%` (`47/47`), `silence_leak_count=0` (`"I will keep quiet..."` death loop eliminated).
  - **Track B `s2v3` (`track-b-v3/`, `v6` multi-turn):** `24/24` UK grounding, `eos_rate=1.0`, `median_ear=75.3 ms` / `thinker=822.0 ms`, `silence_recall=100.0%` (`14/14`), `wake_release=80.0%` (`8/10`) with zero ASR/Python veto.
  - **Track B `s2v4` (`track-b-v4/`, `v7` + `280`/`40` AMI `ihm` real backchannels):** `24/24` UK grounding, `eos_rate=1.0`, `silence_recall=100.0%` (`18/18`), `wake_release=62.5%` (`5/8`) — over-weighted `<|stay_silent|>` (`210` rows). Rebalancing in **`s2v5`** (`track-b-duplex-v8`: `100` silent + `2×` wake-release + `280` AMI backchannels, Slurm `9341436`/`9341437`).
- **Active Course Corrections (Wave 6):**
  1. **Zero-ASR Audio-Native Multi-Turn Memory (`track_b_live.py` + `live.py`):** Replaced stateless blocking `list(...)` calls with bounded `audio_history` (prior projected `audio_embeds` + assistant text, `maxlen=6`) and incremental `asyncio.Queue` streaming; stopped Track A `mute_policy` from blindly suppressing Track B wake cues.
  2. **MIT `Silero VAD ONNX` Speech Gate (`duplex_v2/vad.py`, opt-in `--neural-vad`):** Rejects footsteps/desk taps (`15 ms` impulses) while accepting sustained speech (`>= 96 ms`), with deterministic formant-band fallback for CPU tests (`22 passed, 3 skipped`).
  3. **Track B `<300 ms` Serving Path (`vLLM --enable-prompt-embeds`):** Probe `--enable-prompt-embeds` (`inputs_embeds` + CUDA graphs + PagedAttention) and Track A `v4` `--enable-lora` on GCP H100 boot.
  4. **Untapped High-Value Assets:** `Simba Duet` consented `Charlotte` registration (`POST /v1/voices`) + `batch-04` overlapping pairs for Path 2 Neural Codec Talker; `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f...`) `S2` upgrade & future Track B Thinker; `EmbeddingGemma-2` pre-router (`AudioComplexityRouterHead`) + matched `Full-Duplex-Bench v2` / `gpt-live-1.1` blinded comparison.

- **Wave 7 Blind-Spot Corrections (Active 13 Dec 2026):**
  1. **Stage 1.5 Conversational KL Distillation (`duplex_v2/track_b_train.py` `--stage stage15-distill`, Slurm `9348537`):** Closes the gap between LibriSpeech ASR Stage 1 and duplex Stage 2 so the `25M` SwiGLU `EarBridge` unlocks frozen `bf16-pref-v9b`'s mental arithmetic, British QA, UK entities, and `<|delegate|>` routing without echo/hallucination (`360` disjoint UK ElevenLabs WAVs in `track-b-spoken-qa-v1/` + `427` clean conversational duplex replies + `30%` ASR replay).
  2. **Automated Spoken-Intelligence Benchmark (`--stage spoken-qa-eval`, Slurm `9348536` baseline / `9348538` post-Stage-1.5):** Scores `arithmetic_accuracy`, `qa_keyword_accuracy`, `qa_non_echo_rate`, and `entity_exact_match` on 60 disjoint unseen utterances (voices Hugh/Clara/Elliott/Grace).
  3. **`<110 ms` `VLLMTrackBAudioNativeEngine` + `<|delegate|>` S2 Dispatch (`duplex_v2/track_b_live.py`, `live.py`, `launch.py`):** Replaces `818 ms` eager HF `generate()` with lightweight `Ear + EarBridge + embed_tokens` (~2.2 GB VRAM) calling `vLLM 0.34.0 /v1/completions` `prompt_embeds` (`25.9 ms` median Thinker TTFT verified on H100), plus structured `<|delegate|> bridge || query` async S2 dispatch.
  4. **Stage 1.5 (`9361012`/`9361014`) & `s2v6` (`9379558`/`9379559`) COMPLETE (`COMPLETED 0:0`, relayed to GCS):** `s2v6` hit **`val_ce=2.9530@200`** (best ever, `−0.23` nats vs `s2v5`), **`100%` non-echo (`60/60`)**, **`100%` UK entities (`20/20`)**, **`65%` spoken math (`13/20`, `+25 pts`)**, **`24/24` UK grounding**, **`87.5%` wake release (`7/8`)**, and **first live raw-audio `<|delegate|>` S2 handoff**. Next: live H100 audition of `s2v6` via `VLLMTrackBAudioNativeEngine`, `Qwen4-35B-A3B-FP8` S2 upgrade, and `Simba Duet` Path 2 Neural Talker scaling.
  - **Wave 3 (Audio-Native Duplex Thinker LoRA + Path 2 Neural Talker):** Train Track B Stage 2 causal-prefix Duplex LoRA on AMI + Simba Duet + `gpt-live-1.1` overlaps/noise/silence, then train Stage 3 `HiddenStateTalkerBridge -> Qwen3-TTS-12Hz-1.7B` on expressive `Charlotte` / `gpt-live-1.1` prosody targets.
  - **Wave 4 (Live Room Integration & Head-to-Head Audition):** Serve Track B Audio-Native Thinker-Talker live through the repaired WebRTC/WebSocket room and evaluate head-to-head against Track A, `gpt-live-1.1`, and `Gemini Live`.
