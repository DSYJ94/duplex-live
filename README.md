# Duplex Live

Open-weights research program investigating **low-latency full-duplex spoken interaction** and **System-1 / System-2 (`S1`/`S2`) asynchronous reasoning delegation** on **Isambard-AI** (`aarch64` GH200 Grace Hopper) and ephemeral **GCP H100** serving nodes.

The repository compares two complete Apache-2.0 architectures under controlled raw-audio benchmarks, cryptographic provenance tracking, and zero-download offline CPU regression tests:

- **Track A — Cascaded Streaming Hybrid (Production Baseline, Gate C Sealed `7/7`):** `Nemotron-3.5-ASR-Streaming-0.6B` → `Qwen3.6-35B-A3B` (`bf16-pref-v9b` offline GRPO + Rank-16 Duplex LoRA) → `Qwen3-TTS-12Hz-1.7B-Base` multi-voice British speaker bank, with opt-in `EmbeddingGemma-2` acoustic complexity routing (`90.0%` eval accuracy, `75.0%` routine-turn skip rate).
- **Track B** uses three foreground components. Frozen Whisper-large-v3-turbo at 4× downsampling and the frozen Stage 1.5 v2 SwiGLU EarBridge feed continuous audio embeddings and audio history to the frozen-expert Qwen3.6 Thinker. The promoted s2v24 adapter uses rank 32 across 70 modules (`--lora-targets all`) and four sparse action rows (248077–248080). Streaming QwenSpeaker renders Charlotte on Qwen3-TTS. The live microphone uses Silero VAD JIT for acoustic activity only. Offline gates disable it.
- **Delegation** runs Qwen4-35B-A3B-FP8 asynchronously on GPU 1. Wave 27 targets vLLM 0.34.0 with low reasoning effort and a 192-token thinking budget. The foreground speaks a short bridge while the worker solves the task.
- **Response pacing** is session-local. Set `--speech-eagerness low|medium|high` or use the browser selector. Track B can take the floor after 1,200 / 800 / 480 ms of quiet respectively. Track A waits 1,440 / 1,120 / 800 ms. The default is medium. Committed microphone turns bypass the wait.

---

## Architecture Comparison

```mermaid
flowchart LR
  subgraph TrackA["Track A — Cascaded Streaming Hybrid (Baseline)"]
    MicA["16/24 kHz User Audio"] --> Nem["Nemotron Streaming ASR (RNNT)"]
    Nem -->|"Lexical partials + [pause_ms]"| S1A["Qwen3.6-35B-A3B S1 (bf16-pref-v9b + Track A v5)"]
    S1A -->|"Text clauses"| TTSA["Qwen3-TTS Path 1 (Native Text Projection)"]
  end

  subgraph TrackB["Track B — 3-Component Audio-Native Thinker-Talker"]
    MicB["16/24 kHz User Audio"] --> Ear["Audio Ear + SwiGLU EarBridge (No ASR Text Decoder)"]
    Ear -->|"Continuous audio_embeds + zero-ASR audio history"| S1B["Qwen3.6-35B-A3B MoE Thinker (s2v24 Rank-32 Duplex LoRA)"]
    S1B -->|"Text clauses"| TTSB["Streaming QwenSpeaker (Charlotte)"]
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

### 2B. Milestone 2 speaker-disjoint promotion and live two-GPU benchmark, Waves 16–27

On 19 December 2026 the Chief Architect approved **s2v24**. The [Wave 26 ledger](docs/TRACK-A-VS-TRACK-B-WAVE26-PROMOTION-2026-12-19.json) records the locked evaluation below. Wave 27 pins the same weights. Pass `--verify-promoted-track-b` with `--track-b-bundle PATH` to check the adapter against [sprint.yaml](duplex_v2/sprint.yaml) before loading. Use `--track-b-bundle-sha256 DIGEST` for an explicit pin.

| Offline gate | Required | s2v24 |
|---|---:|---:|
| Spoken QA | ≥51/60 | 51/60 |
| UK bidirectional | 24/24 | 24/24 |
| UK exact, transcription prompt | ≥32/48 | 34/48 |
| Wait | ≥25/30 | 28/30 |
| Speak | 30/30 | 30/30 |
| Silent arming | ≥22/24 | 24/24 |
| Distractor non-speaking | ≥45/48 | 48/48 |
| Distractor strict silence | ≥42/48 | 48/48 |
| Wake release | ≥20/24 | 21/24 |
| Synthetic noise | 30/30 | 30/30 |
| Four-meeting AMI non-speaking | ≥38/40 | 40/40 |
| Four-meeting AMI strict silence | ≥36/40 | 40/40 |

On the 96-turn held-out deck, Track B stayed quiet and then answered correctly in **17/24** trajectories against **11/24** for Track A v5. Wake release fell from 23 to 21. The secondary conversational UK exact result was 15/48. SO14/S014 homophone spelling makes the QA pass sensitive to scoring, with 50/60 under whole-word matching. The roughly 3B active parameters still limit open-domain factual QA.

**Wave 27 [live qualification](docs/TRACK-A-VS-TRACK-B-WAVE27-SEAL-2026-12-19.json).** Both arms used identical scheduled audio (40/40 hashes), medium pacing, Silero JIT and Charlotte. Times below are warm loopback p50 / p95 milliseconds from microphone end, except interruption cutoff from probe onset. GPU 0 ran the foreground with a 6 GiB Track B KV cache. GPU 1 ran FP8 on vLLM 0.34.0 with CUDA graphs, a Qwen4Exp architecture override, qwen3 reasoning parser, low effort and 192 thinking tokens.

| Measure | Track A v5 | Track B s2v24 |
|---|---:|---:|
| QA first PCM, 16 replies | 687 / 1085 | 306 / 631 |
| Voiced cutoff, 8 retirements each | 635 / 695 | 247 / 417 |
| Desk taps survived, six distinct clips | 8/8 | 8/8 |
| Automatic two-beat responses | 7/8 | 8/8 |
| Background result, eight hard turns | 5402 / 6353 | 2299 / 2602 |
| Beat 2 speech start event | 5402 / 6353 | 2299 / 2602 |
| Hard audio complete | 7569 / 14894 | 4423 / 12014 |
| Correct audible final numeral, locked | 5/8 | 7/8 |
| QA synthesis WER | 9/54 | 6/103 |
| Hard synthesis WER | 0/128 | 0/107 |

Track B missed the 430 ms QA p95 target. Hard audio completion improved by 24.24 s at the median versus Wave 26. The locked last-numeral test missed hard5. A separate replay confirmed the correct £90 share followed by an explanation ending in “seven people”, giving 8/8 by answer meaning. WER measures rendering fidelity against the system’s own response. Neither arm repeated the hand-off or leaked separators or reasoning tags. First PCM preceded microphone end on seven A and one B hard turns.

One blinded model listener preferred B on 9/12 clips (5/6 QA or UK, 1/2 post-wake, 3/4 two-beat). The fourth B two-beat clip had an abrupt opening “Yeah”. The randomized panel used concatenated PCM and excluded network waits. This small sample cannot establish human preference or isolate the effect of the prompt from the engine change.

**What changed.** Results moved from 7/12 to 12/12 across experiments. Restricting adaptation to 40 full-attention projections left a tradeoff between silence and wake release. The 70-module runs also adapted 30 GatedDeltaNet output projections. Same-voice counterfactual twins held prior audio constant. Multi-provider data and multi-epoch rank-32 training on four GH200s reached 11/12 before warm refinement. These changes co-varied, so their individual effects remain uncertain. Under Option 2 the primary v26 validation set shared zero voices or sessions with training. Legacy v20 and UK grounding reused 16 and five stock voices respectively. Content checks remained separate.

**Ears + Eyes.** The isolated Wave 26 feasibility probe reached 200.6 ms median joint time to first token. Zero-shot OCR tracked only 2/12 directed swaps. Live screen grounding remains experimental.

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
uv run --offline --with pytest --with aiohttp --with numpy --with scipy --with torch \
  python -m pytest -q duplex_v2/test_live_closed_loop.py \
                      duplex_v2/test_phase2_and_audio_native.py \
                      duplex_v2/test_simba_duet.py \
                      duplex_v2/test_gcp_ephemeral.py \
                      evals/harness/test_storage_policy.py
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
