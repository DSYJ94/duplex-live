# Audio-Native Duplex & Thinker-Talker Research — 5 December 2026

*Purpose:* Primary-source investigation into (1) how our current `duplex_v2` streaming hybrid compares to Kyutai Unmute and audio-native Thinker-Talker systems (`GPT-Realtime`, `Gemini Live`, `Qwen3-Omni`), (2) whether audio-native duplex models pretrain world knowledge from scratch or adapt existing pretrained text LLMs, and (3) how `duplex-live` can reach audio-native Thinker-Talker quality in **Phase 2 (Prosody-Augmented Hybrid)** and **Phase 2.5 / v3 (Omni MoE / Frozen-LLM Audio Grafting)** without pretraining basic knowledge from scratch.

---

## 1. The Four-Tier Architecture Spectrum (`S1` Foreground)

| Tier | Architecture | Information Boundary (`Ear` $\rightarrow$ `Brain` $\rightarrow$ `Mouth`) | Representative Systems | Strengths & Limits |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Half-Duplex Cascade** | VAD timer $\rightarrow$ batch STT $\rightarrow$ text LLM $\rightarrow$ sentence TTS | Discrete text on both sides; turn-locked | Legacy voicebots, basic VAD pipelines | `1.5–3.0 s` latency; cuts off mid-thought pauses; breaks on overlap. |
| **Tier 1: Streaming Cascade + Stock LLM** | Streaming STT $\rightarrow$ unmodified text LLM $\rightarrow$ streaming TTS | Discrete text on both sides | [Kyutai Unmute](https://github.com/kyutai-labs/unmute) | Fast (`~500 ms`) and preserves text-LLM IQ, **but** the LLM itself has no `<\|wait\|>`/`<\|backchannel\|>` actions, no partial-pause micro-turn policy, and no interrupted-cursor memory. |
| **Tier 2: Duplex-Trained Streaming Hybrid *(Current `duplex_v2` + Phase 2 Prosody)*** | Streaming STT (+ prosody tags) $\rightarrow$ **duplex-trained MoE (`<\|wait\|>`, `<\|backchannel\|>`, tools)** $\rightarrow$ streaming TTS | Discrete text (+ prosody features) in; discrete text clauses out | **`duplex_v2` (`bf16-pref-v9b`)** | Preserves `100%` `35B-A3B` text/tool intelligence (`94/94` math, `19/19` register, `227/227` holds) with `< 250 ms` cutoff and exact `played_text_offset` memory. Remaining gap: ASR text bottleneck can corrupt rare names (`"Chaction code"`) and strips raw acoustic nuance unless prosody tags are attached. |
| **Tier 3: Audio-Native Thinker-Talker *(Phase 2.5 / v3 Branch)*** | Streaming Audio Encoder $\xrightarrow{\text{continuous vectors}}$ **MoE Thinker** $\xrightarrow{\text{hidden states + text}}$ **Streaming Talker / TTS** | **Continuous embeddings** in; **hidden states** (or text+hidden states) out | `Gemini Live`, `GPT-Realtime`, `Qwen3-Omni-30B-A3B`, `Freeze-Omni` | **Zero STT text choke point:** Thinker hears raw audio embeddings (accents, sighs, pitch, sarcasm, overlap) directly; Talker voices hidden states/tokens in `~234 ms`. |

---

## 2. Do Audio-Native Models Pretrain World Knowledge From Scratch, or Adapt Existing Text LLMs?

**Core finding from primary sources:** Learning world knowledge, math, coding, and multi-hop reasoning from raw audio waveforms is orders of magnitude less token-efficient than text (`~150 words/min` $\approx 2.5\text{–}3$ semantic tokens/sec in speech vs. trillions of dense web-text tokens). Consequently, the industry splits into **one hyperscaler exception** and **one universal LLM-initialization rule**:

### 2.1 The Hyperscaler Exception: Joint Multimodal Pretraining From Scratch
- **Google Gemini (`arXiv:2312.11805`, *"Gemini: A Family of Highly Capable Multimodal Models"*):** Pretrained jointly *from initialization* across interleaved text, audio, image, and video tokens on massive TPU pods. Even here, factual and reasoning capacity comes overwhelmingly from the trillions of text tokens in the joint pretraining mix, while interleaved audio tokens align acoustic perception and speech generation into the same representation space.
- **OpenAI `GPT-4o` / `gpt-realtime`:** End-to-end multimodal omni backbone mapping audio, vision, and text tokens in one network, paired in production voice agents with **inner text monologue / configurable reasoning effort** and **asynchronous `S1 -> S2` delegation** for heavy tool/reasoning tasks ([OpenAI Realtime docs](https://platform.openai.com/docs/guides/realtime)).

### 2.2 How Almost Every Other Audio-Native Model Is Actually Built: Initialize From a Pretrained Text LLM
Every major open-weight audio-native and full-duplex model **starts from an already-pretrained text LLM** rather than re-learning world knowledge from scratch:

1. **Kyutai `Moshi` (`arXiv:2410.00037`, Défossez et al.):**
   - **Initialization:** Initialized its `7B` Temporal Transformer directly from **`Helium-7B`**, a pure text LLM pretrained on `2.1 trillion` text tokens, then ran audio continual pretraining over multi-stream `Mimi` neural codec tokens with a time-aligned text prefix (*"Inner Monologue"*).
   - **Why intelligence degraded (*Modality Interference*):** Unfreezing all `7B` dense weights during heavy multi-codebook audio continual pretraining caused **gradient conflict** between acoustic RVQ reconstruction and text reasoning—the exact degradation we observed empirically in Gate B (`PersonaPlex` standalone QA falling from `5/8` to `0/8` in [FOUNDATION-DECISION.md](../duplex_v2/FOUNDATION-DECISION.md)).

2. **`Freeze-Omni` (`arXiv:2411.00774`, Wang et al., *"A Smart and Low Latency Speech-to-speech Dialogue Model with Frozen LLM"*):**
   - **Key breakthrough for small/medium compute budgets:** Demonstrated GPT-4o-style duplex speech-to-speech interaction on **8 GPUs** while keeping the pretrained text LLM (`Qwen2-Instruct`) **100% frozen** throughout audio training.
   - **How it works without pretraining knowledge:**
     1. **Input (Ear without STT text bottleneck):** A chunk-wise streaming audio encoder + trainable adapter projects 16 kHz speech chunks directly into the **frozen LLM's continuous input embedding space** (trained on standard ASR/speech-QA pairs).
     2. **Duplex Control:** A lightweight chunk-level state head on top of the frozen LLM's final hidden states predicts turn-taking states (`wait` / `speak` / `interrupted`) as audio chunks stream in.
     3. **Output (Mouth):** A lightweight single-codebook autoregressive speech decoder conditioned via prefix/hidden embeddings streams audio immediately without touching the frozen LLM's core knowledge weights.

3. **`Qwen2.5-Omni` (`arXiv:2503.20215`) & `Qwen3-Omni-30B-A3B` (`arXiv:2509.17765`):**
   - **Initialization & Staged Alignment:** `Qwen2.5-Omni` initializes its **Thinker** directly from the pretrained `Qwen2.5` LLM. In **Stage 1**, the LLM Thinker is **completely frozen** while the streaming audio encoder (`Whisper-large-v3` in `2.5-Omni`; a `20M`-hour Audio Transformer `AuT` in `Qwen3-Omni`) and projector align raw audio into the LLM's semantic space, followed by `2T`-token multimodal alignment (Stage 2) and `32k+` long-context scaling (Stage 3).
   - **`Qwen3-Omni-30B-A3B` (`Apache 2.0`):** Uses a **`30B-A3B` Sparse MoE Thinker** (`~3B` active parameters!) + streaming multi-codebook autoregressive **Talker** + lightweight causal ConvNet (`Code2Wav`), achieving **`~234 ms` cold-start first-packet audio latency** with **no degradation on text reasoning benchmarks** relative to unimodal Qwen3.

4. **`Kimi-Audio` (`arXiv:2504.18425`), `Step-Audio 2` (`arXiv:2507.16632`), & `DuplexOmni` (`arXiv:2606.09186`):**
   - `Kimi-Audio` initializes from pretrained `Qwen2.5-7B` and adds `12.5 Hz` hybrid continuous+discrete audio inputs with parallel text and flow-matching audio heads.
   - `DuplexOmni` (`arXiv:2606.09186`) explicitly separates a streaming multimodal **interaction layer (`S1`)** from an asynchronous pluggable **thinking layer (`S2`)**—validating our exact `S1`/`S2` split even when `S1` is audio-native.

---

## 3. Committed Dual-Track Strategy & Architecture Specification

Because pretrained text and omni MoEs already contain the world knowledge, `duplex-live` commits to executing **both** the **Prosody-Augmented Streaming Hybrid (Track A)** and the **Audio-Native Thinker-Talker Stack (Track B)** in parallel after sealing Gate C and launching the GCP endpoint, backed by a **production-grade `S1 <-> S2` orchestration layer** and **multi-voice Talker conditioning**.

### 3.1 Production-Grade `S1` vs. `S2` Balance (Shared Across Both Tracks)
Empirical testing in `C-delegation-credit` (`duplex_v2/README.md:167-173`) proved that passive hidden-state, logit-margin, and entropy probes miss most out-of-distribution `S1` reasoning failures (`1/32` to `2/32`). Both Track A and Track B therefore share three orchestration upgrades:
1. **"Answer-Then-Deepen" Speculative Shadow `S2`:** On non-trivial open-ended prompts, `S1` speaks high-confidence framing immediately (`<400 ms`) while silently launching `S2` (`Qwen4-35B-A3B` / `Gemini` `<think>`) in parallel. When `S2` finishes `2–3 s` later, `live.py` weaves verified deeper details or corrections seamlessly into `S1`'s next clause (and drops redundant shadow receipts).
2. **Net-Utility Online RL Calibration:** Phase 2 multi-turn GRPO scores paired direct-`S1` and `delegate_task` rollouts via $R = \text{AnswerQuality} - \lambda \cdot \text{DelegationWaitCost}$, teaching `S1` its true capability boundary directly from reward contrast.
3. **Synchronous `<5 ms` `S1` Micro-Tools:** Deterministic local calculators/unit/date solvers (`worker_math.py`) run synchronously inside `S1` so exact math never pays a multi-second `S2` round-trip.

### 3.2 Track A (Production Baseline & Control) — Prosody-Augmented Streaming Hybrid
- **Mechanism:** Keep `Nemotron` streaming text + `bf16-pref-v9b` (online-RL refined), and augment `[pause_ms=...]` with frame-level acoustic/prosody tags from the 24 kHz PCM stream (trailing F0 pitch slope, energy drop, vowel lengthening, laugh/sigh detection).
- **Role:** Fast-shipping production baseline (`1–2× H100`) and controlled benchmark anchor for every Track B experiment.

### 3.3 Track B (Committed Audio-Native Track) — Small & Large MoE Thinkers $\times$ Dual Pluggable Talkers

#### Encoder Portability vs. Projector Retraining Rule
- **Portable (Frozen Once):** The streaming acoustic encoder (`Qwen AuT` or causal `Whisper-large-v3`, `~0.6–1.2B`) produces model-agnostic acoustic representations and stays **100% frozen and reusable** across every Thinker model.
- **Per-Thinker (Retrained Cheaply):** Only the **2-layer MLP projector (`d_audio -> d_model`, `~20–100M` params)** + `r=32` duplex LoRA are retrained when switching Thinkers, because each LLM has a distinct Layer-0 embedding space and hidden width $d_{\text{model}}$. Because both the audio encoder and MoE experts stay frozen, projector alignment on cached/streamed speech-text pairs takes hours on `8× H100`, not pretraining-scale compute.

#### Thinker Scale Experiment Matrix (Small vs. Large `S1`)
| Tier | Candidate Models | Total / Active | License & Serving Shape | Strategic Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Small `S1` Thinker** | **`Qwen/Qwen3.6-35B-A3B`** (+ `Freeze-Omni` graft)<br>**`Qwen/Qwen3-Omni-30B-A3B`** (`arXiv:2509.17765`) | `35B / 3B`<br>`30B / 3B` | Apache 2.0 · **`1× H100`** | Apples-to-apples test of removing the `Nemotron` STT choke point at identical `~3B` active latency; `Qwen3-Omni` provides a pre-aligned `20M`-hr `AuT` baseline. |
| **Large `S1` Thinker** | **1. `Qwen/Qwen3.5-122B-A10B`** *(Primary)*<br>**2. `Mistral Small 4`**<br>**3. `OpenAI gpt-oss-120b`**<br>**4. `Qwen/Qwen3-235B-A22B`** *(Stretch)* | `122B / 10B`<br>`119B / 6.5B`<br>`117B / 5.1B`<br>`235B / 22B` | Qwen / Apache 2.0 (`2× H100` FP8)<br>Apache 2.0 (`1–2× H100`)<br>Apache 2.0 (`1× H100` MXFP4)<br>Apache 2.0 (`4× H100` FP8) | Tests how much `S2` delegation shrinks when `S1` holds `3.5–7×` more frozen world knowledge while keeping active params $\le 22\text{B}$ (`<500 ms` TTFA). |

#### Dual Pluggable Talker Paths on the Same Thinker (`--talker=qwen3-tts | neural-talker`)
Because every Thinker step emits **both** an output token $y_t$ and a final-layer hidden state $h_t \in \mathbb{R}^{d_{\text{model}}}$, we implement **both** Talker paths behind a runtime switch without retraining the Thinker:
1. **Talker Path 1 — `Qwen3-TTS` Streaming Mouth (`y_t -> Audio`):** Streams $y_t$ directly into `Qwen3-TTS-12Hz-1.7B-Base` (`~22 ms` first-packet speaker-embedding mode). Zero Talker training required; isolates the exact gain of audio-native input perception.
2. **Talker Path 2 — Trainable Hidden-State-Conditioned Neural Talker (`(h_t, y_t, e_spk) -> Audio`):** Freezes the trained Audio-In Thinker and trains a compact `12–25 Hz` multi-codebook autoregressive + causal `Code2Wav` Talker conditioned on $(h_t, y_t)$ via cross-attention/prefix projection and on speaker embedding $e_{\text{spk}}$ via FiLM/prefix tokens—transferring paralinguistic emotion, pacing, and emphasis directly from the Thinker's hidden states.

### 3.4 Multi-Voice Personas & Safe Voice Cloning (Both Talker Paths)
Frontier live systems (`GPT-Realtime`, `Gemini Live`, `Qwen3-Omni`) keep **voice identity inside the Talker, completely decoupled from the Thinker**:
- **Curated Preset Voice Bank (Male/Female, UK/US/Global Accents):** Pre-extract and cache speaker-embedding vectors $e_{\text{spk}}$ (via ECAPA-TDNN / `Qwen3-TTS` speaker encoder) from commercially licensed/consented studio takes (`duplex_v2/voice_intake.py`), selectable per session in `<1 ms` with zero Thinker overhead.
- **Zero-Shot Consented Voice Cloning:** Enrol a 10–30 second 24–48 kHz reference clip only when paired with a cryptographically bound speaker-consent witness (`permission_sha256` in `voice_intake.py` / live-spoken consent phrase verification) and watermarked output metadata—preventing unauthorized impersonation while enabling custom brand/user voices across both `Qwen3-TTS` (Path 1) and the Neural Talker (Path 2).

---

### 3.5 December 6 Addendum: Salesforce `SOV-Omni-1-Mini` & Speechify `Simba Duet`

1. **Salesforce `SOV-Omni-1-Mini` (`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`, Apache 2.0):**
   - **Architecture:** `whisper-large-v3-turbo` (`d=1280`, optional rank-8 encoder LoRA) $\rightarrow$ `8×` frame stacking (`6.25 Hz`, 375 audio tokens/min) $\rightarrow$ `UltravoxProjector` (`RMSNorm -> SwiGLU -> RMSNorm -> Linear`, `~53M` params) $\rightarrow$ frozen **`Gemma 4 31B` dense** (`d_model=5376`, `60` layers, `32k` context, `62.8 GB` BF16). Served natively without custom plugins via `vLLM >= 0.32.0` (`UltravoxModel`), matching our pinned Isambard image.
   - **Training & Benchmarks:** 4-stage audio alignment (`100k` transcription $\rightarrow$ `50k` frozen-LLM text-to-audio distillation $\rightarrow$ spelled-out identifiers/codes $\rightarrow$ `76.6 hrs` accented English) followed by `r=8` agent SFT (`40k` text + `74k` speech) + DPO (`6.6k`) + environment GRPO. Achieves `97.0%` Big Bench Audio, `72.9%` $\tau$-Voice, `90.60` VoiceBench, `59.69` Audio MultiChallenge.
   - **Companion `EmbeddingGemma-2` Router:** A tiny `768`-dim logistic regression head (`router/head.safetensors`, threshold `0.5129`) on normalized `google/embeddinggemma-2` audio embeddings predicts per turn whether extended thinking (`enable_thinking=True`) is needed.
   - **What Duplex Live Adopts vs. Skips:** Adopt the `UltravoxProjector` (`8×` SwiGLU + native `vLLM 0.32` layout), the 4-stage `150k` distillation + spelling curriculum, and the `EmbeddingGemma-2` pre-router (`AudioComplexityRouterHead`) to gate Shadow `S2`. Keep our sparse `3B`-active Qwen MoE Thinker + streaming full-duplex `<|wait|>`/`<|backchannel|>` + dual Talkers rather than replacing `S1` with `SOV-Omni-1-Mini` directly, because `SOV-Omni-1-Mini` is turn-based, dense `31B` (slower per-token TTFA), and text-out only (no built-in Talker). Use it as an off-the-shelf zero-training Audio-In benchmark comparator.
2. **Speechify `Simba Duet` (`speechify.ai/blog/simba-duet`, Early Access):**
   - Generates two-person conversations as **sample-aligned dual-channel tracks in a single pass** from a script + two voice prompts, placing backchannels, interruptions, and overlapping speech at exact scripted words with per-word timestamps (`47.7%` vs `52.3%` blind human naturalness parity against real recordings; `~2.4` timing errors per 100 events). Eliminates source-separation collapse during overlapping speech for both Track A prosody and Track B full-duplex training.

---

## Primary Sources Cited
1. Google Gemini Team, *"Gemini: A Family of Highly Capable Multimodal Models"*, `arXiv:2312.11805` (2023).
2. Défossez et al. (Kyutai), *"Moshi: a speech-text foundation model for real-time dialogue"*, `arXiv:2410.00037` (2024).
3. Wang et al., *"Freeze-Omni: A Smart and Low Latency Speech-to-speech Dialogue Model with Frozen LLM"*, `arXiv:2411.00774` (2024).
4. Xu et al. (Qwen Team), *"Qwen2.5-Omni Technical Report"*, `arXiv:2503.20215` (2025).
5. Kimi Team (Moonshot AI), *"Kimi-Audio Technical Report"*, `arXiv:2504.18425` (2025).
6. StepFun Team, *"Step-Audio 2 Technical Report"*, `arXiv:2507.16632` (2025).
7. Schulman et al. (Thinking Machines Lab), *"LoRA Without Regret"* (Sept 2025).
8. Xu et al. (Qwen Team), *"Qwen3-Omni Technical Report"*, `arXiv:2509.17765` (`Qwen/Qwen3-Omni-30B-A3B-Instruct`, Apache 2.0, 2025).
9. Huang et al., *"DuplexOmni: Real-Time Listening, Seeing, Thinking, and Speaking for Full-Duplex Interaction"*, `arXiv:2606.09186` (2026).
10. Salesforce Sovereign Intelligence, *"SOV-Omni-1-Mini"* (`huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini`, Apache 2.0, 2026).
11. SpeechifyAI Team, *"Simba Duet: two-channel conversation data for full-duplex models"* (`speechify.ai/blog/simba-duet`, Dec 2026).
