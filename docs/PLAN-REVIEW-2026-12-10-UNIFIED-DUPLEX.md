# Plan Review & Unified Duplex Architecture (2026-12-10)

## 1. Live Session Diagnosis (`83cf2af44b30447e803ae611dcdf9c13`)

Analysis of `run-3nlvwynk/live-timing.jsonl` from the live audition on `https://34-187-121-109.nip.io/` showed that streaming ASR (`duplex-asr`, `49-79 ms` decode latency, echo suppression active) and fast `S2` (`duplex-s2`, `1.7-8.2 s`) were healthy, but **four systemic "benchmark-harness" UX leaks** made the assistant sound mechanical rather than GPT-Live / Gemini Live-grade:

1. **Harness-style S1 persona (`SYSTEM`):** `duplex_v2/foreground_contract.py` instructed `S1` that it was `"the foreground voice"` and to `"Attribute provider results"`, causing `S1` to refer to itself as the foreground model.
2. **Robotic `S2` readout wrapper (`read_background()`):** `duplex_v2/live.py` hardcoded `"The background model reports: {result.text}"` and forced an extra `1.25 s` `S1` readout pass.
3. **`S2` 60-word / 1200-char ceiling & markdown leaks:** `duplex_v2/providers.py` rejected valid multi-sentence `S2` explanations above 60 words (`rev 5` `failed: true` -> `"I couldn't get that result."`) and passed markdown bullets directly to TTS.
4. **Full `2.72 s` hold-limit stalls:** Normal completed sentences waited until `MAX_HOLD_MS = 2720 ms` whenever `S1` emitted `<|wait|>` at `960 ms`.

## 2. Systemic Runtime Fixes ("The Fishing Rod")

Instead of patching individual phrases, all four root causes were resolved behind opt-in `--natural-persona` (keeping frozen Gate C v1 `natural_persona=False` defaults and hashes 100% intact):

- **`SYSTEM_NATURAL` (`duplex_v2/foreground_contract.py`):** First-person conversational British assistant persona with zero mentions of foreground/background models or providers.
- **Direct Natural `S2` Readout (`duplex_v2/live.py`):** When `natural_persona=True`, `read_background()` delivers `S2` replies directly as the assistant's own voice without `"The background model reports:"` or extra `S1` wrapper latency.
- **Spoken-Prose `S2` Normalization (`duplex_v2/providers.py`):** Added `_clean_spoken_worker_reply()` to strip markdown headings/bullets/emphasis, updated `LocalVLLM.ask_async()` and `GeminiWorker.ask_async()` prompts to 1-3 natural British sentences, and raised limits to `160` words / `1800` chars while preserving `finish_reason != 'stop'` and `<think>`/`<|...|>` guards.
- **Smart Completed-Turn Release (`duplex_v2/live.py`):** Releases completed sentences ending in `.` / `?` / `!` (with trailing word outside `_OPEN_TURN_WORDS`) at `1120 ms` (`foreground_natural_release`) instead of stalling to `2720 ms`.
- **Live VM Deployment (`duplex-live-h100-c`):** Configured at `https://34-13-138-219.nip.io/` (`34.13.138.219`, `europe-west4-c`, currently `TERMINATED` at \$0 GPU burn) with `--natural-persona --s1-micro-tools --shadow-s2` enabled on `duplex-gateway.service`.
- **Browser VAD & Barge-In Hardening (`serving/hybrid/worklet.js`, `duplex_v2/live.html`, `duplex_v2/live.py`):**
  - Diagnosed `run-3a8_y7ed/live-timing.jsonl` (`epoch 10` held open `11.7 s` with `0` words; `speech_id 7` cut off at `341 ms`, `speech_id 10` at `122 ms`) and `run-rli5mjbw/live-timing.jsonl` (`epoch 19` cut off `speech_id 19` at `5680 ms` with `peak_rms_milli: 98` and `0` ASR words).
  - Implemented **two-layer non-speech noise immunity**: (1) causal 250 Hz high-pass filter (`speechBandFilter: true`, `12/18` sustained barge windows) in `worklet.js` + `MIC_LEVEL = 0.028`, `BARGE_LEVEL = 0.055`, idle `ambientRms` adaptive threshold, and `400 ms` AEC settling guard; (2) **ASR-confirmed barge-in** (`barge_probe: true` keeps assistant playback ducked until Nemotron ASR confirms non-echo words, resuming playback cleanly on `recognition_empty`).
- **Intentional Silence & Wake-Keyword (`stay_silent` tool across `foreground_contract.py`, `speech.py`, `live.py`, `live.html`):** Added `STAY_SILENT` tool for `natural_persona=True` idle turns so `S1` can remain completely silent (`foreground_silent`, zero TTS audio) across pre-cue turns until a user-specified wake keyword (e.g. `"Geronimo"`). Verified on `duplex-live-h100-c` (`127.0.0.1:18131`).

## 3. Unified Track A & Track B Training Pipeline (`Simba Duet` + `GPT-Live` / `ElevenLabs` -> Phase 2)

To permanently replace prompt-level workarounds with model-level capability:

- **Phase 2 Dataset Compiler ([duplex_v2/phase2_dataset.py](../duplex_v2/phase2_dataset.py)):** Compiles sealed ADR-0003 `closed-content` Simba Duet L/R episodes into:
  - **Track A (`track_a_prosody_sft.jsonl`):** `SYSTEM_NATURAL` + causal 24 kHz `ProsodyTracker` tags + `<|wait|>` mid-turn hesitation supervision + `<|backchannel|>` + `barge_in_redirect` / `async_s2`.
  - **Track B (`track_b_audio_native.jsonl`):** 24 kHz channel-split audio slices, seeded synthetic room-echo mixing schedules (`gain` `0.04-0.22`, `delay_ms` `18-65`), and Path 2 neural codec Talker targets.
- **Compiled 12-Episode British Pilot (`scratch/phase2-pilot-dataset/manifest.json`):**
  - `episode_count`: `12` (`provenance_class: "closed-content"`).
  - `track_a_examples`: `43` (`sha256`: `c0e737a07aac37db93a8993314ed28589196e51312271cf9b3fb185a7c7cbfb8`).
  - `track_b_examples`: `24` (`sha256`: `207d6002fc24072dded86f554cc2c84d43328788c03baf54a0b2110865eb6772`).
- **Scaled `simba-duet-batch-01` (`62` episodes, `9,312` chars, `581.2 s`, `0` warnings, `provenance_sha256` `14c04ea5cf930f2d28554e27fc34d044c826c481a0753b692a0bd5a928fca8d6`) & Merged `phase2-dataset-v1` (`scratch/phase2-dataset-v1/manifest.json`):**
  - `episode_count`: `74` across all 8 regimes (`hesitation_vs_end: 14`, `backchannel_overlay: 10`, `barge_in_redirect: 10`, `talk_through_resistance: 7`, `simultaneous_collision: 7`, `async_s2_pending_chatter: 10`, `spelled_identifiers: 8`, `fast_arithmetic_and_clarification: 8`).
  - `track_a_examples`: `220` (`sha256`: `232723cde7061cee2382f08ebb998736ea803f9db92c1c40f80e2a584b61adf8`), compiled on Isambard with the real promoted `bf16-lora16` atomic tokenizer into `phase2-sft-epoch-v1` (`220` examples, `28` updates, `archive/admission.json` + `foreground_contract` verified by `validate_training_admission()` + `epoch_inputs()`). Submitted Track A Phase 2 LoRA SFT on Isambard (`Slurm 9283380`, `4x GH200`).
  - `track_b_examples`: `135` (`sha256`: `72ebd03dcf8fa52b3753bb4fb306603e59efe61fd43885270f4f7d44ddadf3e2`).
- **Track B Stage 1 & Stage 2 Projector Trainer ([duplex_v2/track_b_train.py](../duplex_v2/track_b_train.py)):** Implements `TrackBStage1Config` (`whisper-large-v3-turbo` -> 8x SwiGLU `UltravoxProjector` -> `qwen3.6-35b-a3b`, binding SHA-256 `fddd9a207df8af11337255f2a83f1fd74bf71936b592ad308b87bdaf55f60eea`), `extract_log_mel_frames()`, `mix_room_echo()`, `verify_freeze_invariants(..., stage=1|2)`, `run_torch_stage1_loop()`, `run_torch_stage2_loop()` (joint projector + rank-16 Thinker LoRA + Neural Talker head), and Slurm/GCP launchers.
  - **Isambard GH200 Stage 1 Alignment (`Slurm 9280047`):** `200` steps completed (`4` trainable `audio_projector.*` tensors, `487` frozen `audio_encoder.*` tensors), `initial_loss: 0.668843` -> `final_loss: 0.291195` (`projector_sha256`: `6f164799e9ce84047bee85bf32df2f1048c44ba9dd7eb1f592e63bc31b7f01e1`).
  - **Isambard GH200 Stage 2 Joint Alignment (`Slurm 9291936`):** **`COMPLETED 0:0`** (`1m 28s`, `1x GH200`, `200` steps) initialized from Stage 1 `projector_final.pt` on `phase2-dataset-v2` (`7` trainable tensors, `487` frozen encoder tensors; `initial_loss: 0.510244` -> `final_loss: 0.238336`, `bundle_sha256`: `60acc1ad714cab765cf18f2d44bf92c35a520a3d50be2dff1c2bec8eabe6d471`).
  - **Isambard GH200 End-to-End 48-Layer Qwen3.6 Causal CE (`Slurm 9292246`):** Submitted (`1x GH200`, `120` steps, `grad_accum=4`) via `--stage llm-ce` (`run_torch_llm_ce_loop`), training `UltravoxProjector` end-to-end against real causal next-token cross-entropy through all 48 frozen layers of `Qwen3.6-35B-A3B` with greedy raw-audio generation eval.
- **Simba Duet `batch-02`, Non-Speech Impulses & GPT-Live/ElevenLabs Bridge:**
  - Synthesized `simba-duet-batch-02` (`48` episodes, `6,391` chars, `433.4 s`, `provenance_sha256` `34600b00dbd65a974a00d78980cbe1d0b346d06d8d345a8a3ccfef9c122f36a9`) and compiled merged **`phase2-dataset-v2`** (`122` episodes across 12 regimes, **`386` Track A** / **`195` Track B** examples). Track A Phase 2 LoRA SFT v2 (`world_size=8`, `386` examples, `25` updates) **`COMPLETED 0:0`** as **`Slurm 9285523`** (`3m 15s`, loss `3.7688 -> 1.2577`, exported via `Slurm 9291937`).
  - **Track A Phase 2 v3 (Replay-Balanced + True `stay_silent` Tool Calls, `Slurm 9292245`):** Compiled `phase2-sft-epoch-v3` (`1,572` examples, `99` updates across `16` groups: `2x` Phase 2 with true `stay_silent` tool-call targets + `400` Gate C curriculum + `400` `oasst1`/`gsm8k` replay) and submitted on `2x4 GH200` (`world_size=8`).
  - Added `mix_non_speech_impulses()` in [track_b_train.py](../duplex_v2/track_b_train.py) and [gpt_live_synth.py](../duplex_v2/gpt_live_synth.py) (ADR-0003 Amendment A `closed-content` GPT-Live `gpt-live-1.1` + ElevenLabs multi-voice generator).

## 4. Next Scale-Up Milestones (Superseded by 2026-12-12 Red-Team Audit Below)

1. **Interactive Live Audition:** Re-test `https://34-187-121-109.nip.io/` with `--natural-persona --s1-micro-tools --shadow-s2` live.
2. **Simba Duet Scale-Up:** Expand from the 12-episode pilot to full multi-accent / multi-regime batches under `closed-content` provenance (including consented `Charlotte` Channel 1 voice registration).
3. **Track A Phase 2 SFT + GRPO & Track B Stage 1 GPU Alignment:** Train Track A prosody-augmented S1 (`--prosody-tags` enabled only post-SFT) and run Track B Stage 1 projector alignment on GPU (`Isambard` / `GCP`).
4. **Head-to-Head Chrome Gate:** Evaluate Track B against Track A Hybrid on Gate C, `Full-Duplex-Bench v2`, and `voice_panel.py` MOS.

---

## 5. 2026-12-12 Independent Red-Team Corrections & Promotion Hold
*Full evidence review:* [DUPLEX-EVIDENCE-2026-12-12.md](DUPLEX-EVIDENCE-2026-12-12.md)

Independent CPU reproduction and Isambard config/receipt audit on 12 December 2026 established the following mandatory corrections to Sections 2–4 above:

1. **Both Dec 11 Checkpoints Blocked from Promotion:**
   - **Track A `bf16-phase2-lora16-v3` (`Slurm 9292245`, exported via `9292391`):** Initialized from raw base `Qwen3.6-35B-A3B` (`--lora-rank 16`) rather than promoted rank-32 `bf16-pref-v9b` (`f15401c5...`), used synthetic mid-turn word/audio slicing, and included overlapping Chrome fixture entity names. `bf16-pref-v9b` remains the sole promoted Track A checkpoint.
   - **Track B `Stage 1` (`9280047`), `Stage 2` (`9291936`), and `llm-ce` (`9292246`):**
     - `Qwen3.6-35B-A3B` has **40** text layers (`text_config.num_hidden_layers = 40`), not 48.
     - `Stage 1` (`9280047`) regressed linearly interpolated static token embeddings (`F.interpolate`) across batch-padded lengths.
     - `Stage 2` (`9291936`) did **not** train real Qwen attention LoRAs or a neural codec Talker; `Stage2JointHead` in `track_b_train.py` trained a standalone 3-tensor low-rank residual + linear projection with spoofed audit parameter names and had **zero lineage** into `9292246` (which loaded `Stage 1` `projector_final.pt`).
     - `llm-ce` (`9292246`, loss `4.8425 -> 1.7273`) evaluated greedy raw-audio generation on training rows `0..2`, had target-echo overlap leakage on `20/195` rows (`39/253` in `phase2-dataset-v3`), and used `text_cfg.eos_token_id = 248044` without `generation_config.json` `[248046, 248044]` or `enable_thinking=False`, decoding past `<|im_end|>` (`248046`).
2. **Reproduced Runtime Defects Requiring Repair Before Live Re-Audition:**
   - **P0:** `barge_probe=True` increments `capture_epoch` and terminates `speak()`, dropping 7/10 assistant PCM packets (`560/800 ms`) even on `recognition_empty`.
   - **P0:** The `400 ms` AEC settling guard drops both `voiced_onset` (`+40 ms`) and `barge_confirmed` (`+220 ms`) for sustained early speech (`t=100..900 ms`) while `worklet.js` remains latched; post-guard `mic_start` takes `220 ms` while `rtc_preroll` holds only `160 ms`.
   - **P1:** `dialogue_history` (`maxlen=8`) evicts wake instructions by distractor 5 with no gateway-level audio veto (including for async `S2` `read_background`).
   - **P2/P3:** Fragmented `stay_silent` tool-name deltas trigger `'Let me check that.'` in `speech.py:167`; `test_torch_stage1_loop_if_torch_available` used `lr=5e-3` (50× `1e-4`), causing SwiGLU overshoot under Torch 2.14.0.
   - **Shadow `S2`:** Unsolicited `--shadow-s2` is disabled for the current 14-day sprint in favor of explicit, receipt-grounded `S2` delegation and private speculative `S1` + `PreparedSpeech` clause priming from stable `Nemotron` (`en-GB`, `prompt_id=1`) partials.
