# Duplex Live

Open-weights research program investigating **low-latency full-duplex spoken interaction** and **System-1 / System-2 (`S1`/`S2`) asynchronous reasoning delegation** on **Isambard-AI** (`aarch64` GH200 Grace Hopper) and ephemeral **GCP H100** serving nodes.

The repository compares two complete Apache-2.0 architectures under controlled raw-audio benchmarks, cryptographic provenance tracking, and zero-download offline CPU regression tests:

- **Track A — Cascaded Streaming Hybrid (Production Baseline, Gate C Sealed `7/7`):** `Nemotron-3.5-ASR-Streaming-0.6B` → `Qwen3.6-35B-A3B` (`bf16-pref-v9b` offline GRPO + Rank-16 Duplex LoRA) → `Qwen3-TTS-12Hz-1.7B-Base` multi-voice British speaker bank, with opt-in `EmbeddingGemma-2` acoustic complexity routing (`90.0%` eval accuracy, `75.0%` routine-turn skip rate).
- **Track B — Strictly 3-Component Audio-Native Thinker–Talker (Primary Research Architecture):** `Streaming Audio Ear` (`Whisper-large-v3-turbo` `4×` + `25M` SwiGLU `EarBridge`, benchmarked against `0.0`-drift block-causal `Qwen3-Omni` `AuT`) → `Frozen-Expert MoE Thinker` (`bf16-pref-v9b` + thin Rank-16 Duplex LoRA over continuous audio embeddings and zero-ASR multi-turn audio history, natively emitting `<|wait|>`, `<|stay_silent|>`, `<|backchannel|>`, `<|delegate|>`, or spoken replies) → `Stage 3 v5 Residual Neural Codec Talker` (token identity + bounded Thinker hidden-state residual conditioned into `Qwen3-TTS` RVQ `Code2Wav`).
- **Decoupled Asynchronous `S2` Reasoning Worker:** `Qwen4-35B-A3B-FP8` (`thinking=low`, `<= 192` thinking tokens) invoked asynchronously after `<|delegate|>` without blocking foreground conversational turn-taking (`32/32` on hard multi-step arithmetic and context holdouts, `59/60` on spoken-normalized QA, `0` leaked `<think>` tags).

---

## Architecture Comparison

```mermaid
flowchart LR
  subgraph TrackA["Track A — Cascaded Streaming Hybrid (Baseline)"]
    MicA["16/24 kHz User Audio"] --> Nem["Nemotron Streaming ASR (RNNT)"]
    Nem -->|"Lexical partials + [pause_ms]"| S1A["Qwen3.6-35B-A3B S1 (bf16-pref-v9b + Track A v4)"]
    S1A -->|"Text clauses"| TTSA["Qwen3-TTS Path 1 (Native Text Projection)"]
  end

  subgraph TrackB["Track B — 3-Component Audio-Native Thinker-Talker"]
    MicB["16/24 kHz User Audio"] --> Ear["Audio Ear + SwiGLU EarBridge (No ASR Text Decoder)"]
    Ear -->|"Continuous audio_embeds + zero-ASR audio history"| S1B["Qwen3.6-35B-A3B MoE Thinker (Rank-16 Duplex LoRA)"]
    S1B -->|"y_t + 0.30·tanh(g)·Bridge(h_t)"| TTSB["Qwen3-TTS Path 2 (Residual Neural Codec Talker)"]
  end

  S1A -.->|"delegate_task"| S2["Async S2 Worker (Qwen4-35B-A3B-FP8)"]
  S1B -.->|"<|delegate|>"| S2
```

**Architectural invariant ([AGENTS.md](AGENTS.md)):** Foreground Track B uses zero external VAD commit overrides, zero `logit_bias` masks, zero ASR text decoders, and zero external turn-taking or routing classifiers.

---

## Empirical Results

### 1. Phase 1 Production Baseline — Gate C Sealed `7/7` (`bf16-pref-v9b`)

All seven automated release checks passed prior to bit-exact off-cluster milestone relay (`1,532,531,811` bytes verified on GCS and GCP; see [duplex_v2/ROADMAP.md](duplex_v2/ROADMAP.md) and [HANDOFF.md](HANDOFF.md)):

| Gate C Check | Result | Evidence Summary |
|---|---|---|
| **Frozen Arithmetic & QA Retention** | **`94/94` & `94/94`** | `0.0` retention drop from `Qwen3.6-35B-A3B` base after SFT-v9 + clipped offline GRPO |
| **Ambiguity Clarification** | **`16/16` clarify, `16/16` direct** | `0` ungrounded guesses on underspecified spoken requests |
| **Multi-Turn Context Holdout** | **`84/96`** | `+10` turns over baseline (`74/96`) |
| **Streamed Register (`model_turns`)** | **`19/19`** | `10` wait, `4` redirect, `5` cancel; `0` premature/stale/duplicate emissions |
| **Mid-Thought Timing Hold** | **`227/227`** | Causal partial endpointing without lookahead |
| **Muted Chrome WebRTC/WS Gate** | **`542.4 ms` playout, `69.6 ms` cutoff** | `0` audio underruns, `0` stale packets after barge-in |
| **Full-Duplex-Bench v2 `Safety-compare`** | **`+0.400` mean win (`200` sessions)** | `fast`: `3.340` vs `3.000`; `slow`: `3.420` vs `2.960`; `5/5` non-regression checks passed |

---

### 2. Controlled Matched-Audio Benchmark: Track A vs. Track B (Wave 15)

Full protocol, SHA-256 input/checkpoint digests, exposure disclosures, acoustic signal measurements, and blinded native-audio listening notes are archived in [docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json](docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json) (`264` matched PCM scoring rows + `16` blinded listening pairs on `1× GH200` batch-1):

| Evaluation Axis (`264` Matched Raw-Audio Rows) | Track A (Cascaded Hybrid) | Track B (`Whisper s2v12`) | Track B (`Whisper s2v13`) | Primary Finding |
|---|---:|---:|---:|---|
| **Spoken-QA Total (`/60`)** | `47/60` (`78.3%`) | **`51/60` (`85.0%`)** | `50/60` (`83.3%`) | Track B leads overall via exact identifier preservation |
| — Spoken Mental Arithmetic (`/20`) | **`17/20`** | `16/20` | `16/20` | Near-parity (`80%–85%`) |
| — General British Factual QA (`/20`) | **`19/20`** | `15/20` | `14/20` | Canonical ASR text tokens aid open-domain lexical recall |
| — Spoken UK Identifiers (`/20` postcodes/codes/times) | `11/20` (`55.0%`) | **`20/20` (`100%`)** | **`20/20` (`100%`)** | Nemotron ASR suffers `35.5%` WER on spoken UK alphanumerics |
| **UK Minimal-Pair Grounding (Dir. `/48` · Exact `/48`)** | `48/48` · `25/48` | `48/48` · `30/48` | **`48/48` · `31/48`** | Direct acoustic embeddings preserve entity substitutions |
| **Mid-Utterance `<|wait|>` Recall (`/30`, `100%` prec.)** | `18/30` (`60.0%`) | **`29/30` (`96.7%`)** | `25/30` (`83.3%`) | Acoustic prosody detects incomplete turns better than text partials |
| **Complete-Turn Speak Release (`/30`)** | **`30/30`** | **`30/30`** | **`30/30`** | Zero false waits on complete Spoken-QA prompts |
| **Conditional Silence Non-Speaking / Strict (`/18`)**\* | **`18/18` / `18/18`** | **`18/18`** / `16/18` | **`18/18`** / `15/18` | Zero audible leaks; Track B non-strict rows emitted silent `<|wait|>` |
| **Multi-Turn Wake-Word Release (`/8` · Unexposed `/4`)**\* | **`7/8`** · `3/4` | `4/8` · `3/4` | `6/8` (`7/8` v13) · **`4/4`** | `s2v13` multi-turn audio-history trajectories recover wake release |
| **Non-Speech & 4-Meeting Real AMI Noise (`/70`)** | **`70/70` (`0` leaks)** | **`70/70` (`0` leaks)** | **`70/70` (`0` leaks)** | Both suppress table taps, coughs, footsteps, and real AMI gaps |
| **Batch-1 Frontend p50 Latency (`16`-clip QA panel)** | `1,419.4 ms` | `~66.5 ms` | **`65.6 ms`** | **`21.6×` faster** offline acoustic projection vs. batch-1 RNNT decode |
| **Synthesized Output Round-Trip WER (`Charlotte`)** | `18.75%` (`1/16` cap) | — | **`7.92%` (`0/16` caps)** | `Stage 3 v5` residual + `repetition_penalty=1.10` eliminates frame caps |

*\*Methodological & exposure note:* The two complete systems differ in prompt contract, LoRA training mix, and floor policy, so system-level scores do not isolate a single causal factor. On the 26-row historical silence deck, `16/26` episode IDs overlapped Track A's text SFT training set (`10/26` in Track A validation; `0/26` in Track B training); scores on both the full 26-row diagnostic panel and the `10`-row `outside_A_train` slice are reported transparently in [docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json](docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json).

---

### 3. Key Ablations & Negative Results (Waves 7–15)

1. **Frozen-Thinker Pure-KL Distillation (Stage 1.5) Prevents Expert Forgetting:** Jumping directly from Stage 1 transcription alignment into 70-layer LoRA SFT (`s2v5`) caused question echoing and `50%` UK entity loss. Distilling a `25M` SwiGLU `EarBridge` against **100% frozen `bf16-pref-v9b` top-64 logits** (`kl_weight=0.85` + `25%` LibriSpeech ASR replay) lifted unseen UK entity exact match from `50% → 100%` before touching Thinker LoRA weights.
2. **Residual Neural Codec Talker (`Stage 3 v2/v3` Falsification → `Stage 3 v4/v5` Breakthrough):**
   - *Falsified (`Stage 3 v2/v3`):* Direct replacement of `Qwen3-TTS` text projections with MSE-regressed hidden states failed (`100%` WER due to `21.33×` LayerNorm RMS mismatch in `v2`; `186.96%` WER on unseen open-vocabulary nouns after scale correction in `v3` because a small linear bottleneck cannot reconstruct a `248k` lexicon without token identity).
   - *Validated (`Stage 3 v4/v5`):* Adopting a `Qwen3-Omni`-style zero-initialized bounded residual (`cond_t = native_proj(y_t) + 0.30·tanh(gate)·Bridge(h_t)`, escaped from the `(0, 0)` saddle point via the exact second-order mixed derivative $\partial^2 \mathcal{L} / \partial g\,\partial W_{\text{out}}$ of frozen-Talker codebook-0 CE) reduced locked-test codec NLL (`1.11752 → 1.05619`), cut 32-clip plain WER (`15.12% → 7.32%`) and Charlotte WER (`15.22% → 4.35%`), and achieved `0/32` and `0/8` frame caps at `repetition_penalty=1.10`.
3. **Causal Streaming Ear Tradeoff (`Qwen3-Omni` `AuT` vs. `Whisper-4×`):** Batched block-causal `AuT` (`1.0 s` isolated mel/attention blocks) achieved **bit-identical `0.0` L2 prefix drift** (`22.87 ms` per `320 ms` block; `46.9 ms` full-utterance median) and `49/60` Spoken-QA after `24,000` Stage 1 utterances, but trailed `Whisper-4×` under Stage 2 LoRA on real-room silence (`22/40` vs `37/40` strict AMI silence). `Whisper-4×` remains the active Track B Ear while `AuT` noise-invariance continues in R&D.
4. **Continuous Audio Embeddings vs. Per-Layer N-Gram Lookup (`Qwen4` PLE Mismatch):** Grafting continuous `EarBridge` embeddings onto `Qwen4-35B-A3B` failed (`0/20` spoken math) because `Qwen4`'s `38.15 GiB` Per-Layer N-Gram Embedding (`PLE`) table injects discrete token-ID features at every layer. Keeping `Qwen3.6-35B-A3B` for continuous audio-in `S1` while deploying `Qwen4-35B-A3B-FP8` strictly in the decoupled text-only `S2` worker lane achieved `32/32` hard-deck accuracy.

---

## Reproducing the Offline CPU Test Suite (Zero Downloads Required)

All runtime state machines, reversible browser-synchronized barge-in probes, conditional-silence contracts, audio-native projector/talker bindings, ephemeral GCP watchdogs, and Wave 15 benchmark invariants run deterministically on CPU without GPU hardware or model downloads:

```bash
uv run --with pytest --with aiohttp --with numpy --with scipy \
  python -m pytest -q duplex_v2/test_live_closed_loop.py \
                      duplex_v2/test_phase2_and_audio_native.py \
                      duplex_v2/test_simba_duet.py \
                      duplex_v2/test_gcp_ephemeral.py
```

---

## Repository Map

| Path | Description |
|---|---|
| [duplex_v2/](duplex_v2/) | Production & research runtime: WebRTC/WS live room ([live.py](duplex_v2/live.py), [live.html](duplex_v2/live.html), [playout.mjs](duplex_v2/playout.mjs)), Track B audio-native trainer & `vLLM` engine ([track_b_train.py](duplex_v2/track_b_train.py), [track_b_live.py](duplex_v2/track_b_live.py), [audio_native.py](duplex_v2/audio_native.py)), Track A foreground/SFT/GRPO ([foreground_contract.py](duplex_v2/foreground_contract.py), [track_a_lora_sft.py](duplex_v2/track_a_lora_sft.py), [online_grpo.py](duplex_v2/online_grpo.py)), and `S1`/`S2` routing ([delegation_utility.py](duplex_v2/delegation_utility.py), [providers.py](duplex_v2/providers.py)) |
| [duplex_v2/ROADMAP.md](duplex_v2/ROADMAP.md) | Phase 1 (Sealed Gate C `7/7`) → Phase 1.5 (GCP Live Serving & 50-Trial Acoustic Room Gate) → Phase 2 (Online Multi-Turn GRPO) → Phase 2.5 (Track B Audio-Native Promotion) |
| [docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json](docs/TRACK-A-VS-TRACK-B-BENCHMARK-2026-12-15.json) | Self-contained Wave 15 matched-audio Track A vs. Track B benchmark report, blinded audio audit, Wave 7–15 lineage, and SHA-256 artifact ledger |
| [HANDOFF.md](HANDOFF.md) | Chronological cluster execution log across Isambard-AI GH200 Slurm jobs, SHA-256 checkpoint receipts, and GCS milestone relays |
| [docs/DUPLEX-EVIDENCE-2026-12-12.md](docs/DUPLEX-EVIDENCE-2026-12-12.md) | Independent red-team architectural & training review used to design the Waves 8–15 falsification and grounding protocols |
| [docs/STORAGE-AND-RETENTION.md](docs/STORAGE-AND-RETENTION.md) | Lightweight Git working-set policy, opt-in pinned cache rules, and off-cluster checkpoint retention |
| [decisions/](decisions/) | Architecture Decision Records (`ADR-0001` through `ADR-0003`) |
