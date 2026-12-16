# Duplex Live evidence review · 12 December 2026

**Decision. Keep Track A as the production candidate and keep Track B as a parallel experiment. Block promotion of both new checkpoints.** The gateway can lose most of an answer while reporting no interruption. The gateway will also play a sentence after a silence command if the model chooses to speak. Either failure survives a perfect ASR model. Track B has yet to show that changing one spoken digit reliably changes the answer.

This review targets the working tree on `codex/duplex-v2-sprint` at `ae6c8425a952`, including local modifications and untracked training code. The [handoff](../HANDOFF.md#L5-L13) reports the sealed v9b export `f15401c5…`. The [roadmap](../duplex_v2/ROADMAP.md#L105) still shows 9292245 and 9292246 as running or queued. I accept the later completion times, counts, examples, losses and pilot observations as owner reports. I did not verify the cluster source bundle, weights, live recordings, billing or current cloud state. I ran local CPU checks and inspected public configuration metadata. No model weights were downloaded. The budgets and decision rules below are proposals. Vendor performance needs to be measured.

## 1. Three release blockers reproduced locally

| Probe | Observed | Consequence |
|---|---|---|
| Real gateway via loopback WebSocket, stub speaker, empty ASR, natural persona and model turns | Control sent PCM sequences 0–9 and alignment. A tentative capture after packet 3 delivered only 0–2, both with immediate mic end and after a 160 ms hold. Recognition was empty. No speech retirement or final alignment. | **560 of 800 ms never left the gateway.** Turning gain back up cannot recover these samples. |
| Actual worklet and page handlers, simulated 24 kHz clock, pending audio, 800 Hz tone | Starting 500 ms after `speech_started` gave duck at +40 ms and `mic_start` at +220 ms for an 800 ms tone. A 100 ms tone ducked but was dismissed. An 800 ms tone starting at 100 ms produced worklet events but no page duck or capture. | The first 400 ms can swallow a sustained onset. Short interruptions and sustained interruptions need separate tests. This measures control flow, not human speech quality or physical latency. |
| Gateway, command then six distractors 1.35 s apart, foreground stub obeying through distractor five | The cue vanished from supplied history by distractor five. When the stub deliberately spoke on six, 7,680 PCM payload bytes crossed the socket without the keyword. | There is no durable output veto. This measures enforceability. It gives no estimate of v3's refusal rate. |

**Failure mechanism.** [Starting a probe](../duplex_v2/live.py#L1808-L1857) advances `capture_epoch`, opens a capture and retires or cancels work before knowing whether the user spoke. [The speaker guard](../duplex_v2/live.py#L510-L515) requires the previous epoch and ordinarily no open capture. [The frame loop](../duplex_v2/live.py#L568-L574) then returns. The [test](../duplex_v2/test_runtime.py#L10260-L10284) skips binary frames and checks retirement events. It can pass while an answer is truncated. [Ducking](../duplex_v2/playout.mjs#L21-L35) ramps to 15% gain over 15 ms while samples keep advancing. Missing or inaudible words are both failures.

**Repair.** Give tentative capture, committed conversation revision, task revision and playback identity separate lifetimes. Keep the current producer alive during a probe. Maintain a bounded buffer with an acknowledged rendered-sample cursor. At high confidence of near-end speech pause locally, with a short fade. On rejection or ASR timeout resume from the held cursor, including new producer frames, exactly once. On committed takeover cancel outstanding speech, flush scheduled samples and account only for what was heard. Reuse the [existing pause/resume machinery](../serving/hybrid/playout.js#L64-L89) with explicit identity rebinding. Test pending S2, races with natural speech completion, timeouts and reordered Opus packets. Assert exact suffix continuity on lossless PCM, decoded coverage and bounded gaps on Opus, gain recovery, terminal alignment and no stale replay. A packet count alone misses ducked words.

**Why the interruption budget is gone.** [Worklet](../serving/hybrid/worklet.js#L14-L66) and [page](../duplex_v2/live.html#L326-L366) wait four 10 ms windows then a further 18, deciding only at the end even though 12 voiced windows suffice. Nominally 30 ms remain before a 250 ms cut target for all remaining work on the gated path. The 400 ms guard discards the onset while the worklet stays disarmed until quiet. The high-pass filter affects the onset detector. [Ambient adaptation](../duplex_v2/live.html#L387-L399) updates the idle threshold while the worklet uses a separate barge threshold during playback. It cannot classify a cough or speech. [RTC preroll](../duplex_v2/live.py#L464) holds two 80 ms frames and [expires at 200 ms](../duplex_v2/live.py#L1856-L1861), exposing initial consonants to clipping. [The ASR path](../duplex_v2/live.py#L701-L712) can act on a provisional partial and [the echo test](../duplex_v2/live.py#L111-L123) exempts a single token. A partial may be the assistant, a backchannel, a television or a correction in progress.

**Replace the serial decision with three concurrent decisions.**

1. Run continuous, local, low-cost speech onset detection alongside browser AEC. Preserve a synchronized far-end playback reference and enough mic preroll for the measured worst gate plus jitter. Make the first 400 ms a feature of echo confidence. Target reversible attenuation in 50–80 ms and a local pause by 150 ms on strong near-end evidence. Include reverb, changing output routes and double talk in calibration. [Silero](https://github.com/snakers4/silero-vad) is a candidate speech detector. Benchmark on the target Mac and phone. Keep heavy inference off the audio callback.
2. Estimate **floor intent** with past user and rendered-agent audio, echo correlation, speech probabilities, timing and incremental lexical evidence. A sharp “stop” should cut quickly. “Mhm”, a cough and a nearby speaker need different responses. Spend uncertainty on reversible actions. Use ASR to confirm ambiguous cases and reconcile history. Measure audible cessation separately from the irreversible decision.
3. Estimate **turn completion** independently on a short cadence. [Smart Turn](https://github.com/pipecat-ai/smart-turn) addresses completion after speech, a different task from interruption onset. Evaluate against both completed turns and intentional holds. The [existing AMI acoustic head](../HANDOFF.md#L445) got only 5 timely handoffs out of 614 at its strict operating point. A system that always waits also scores perfectly on holds.

### Conditional silence belongs to the session

[The tool](../duplex_v2/foreground_contract.py#L47-L50) carries a reason and is [exposed in idle state](../duplex_v2/foreground_contract.py#L93-L107). The [eight-message history](../duplex_v2/live.py#L453) consumes [two entries per silent turn](../duplex_v2/live.py#L1239-L1252). A model that independently obeys with probability 0.99 per turn only survives ten turns with probability 0.904. A single token lowers generation latency but does nothing for eviction, pending speech or stale results. In a parser probe, splitting the tool name into `stay_` and `silent` yielded “Let me check that.” before the tool via [the streaming fallback](../duplex_v2/speech.py#L165-L183). Actual provider fragmentation frequency is unknown.

* Hold provisional output as soon as a possible silence command arrives. Parse the whole action before any spoken bridge. Use a constrained extraction once, including the literal cue and scope. Support clear commands in every task state. Retain `<|wait|>` for a local turn decision.
* Store `armed, cue, command_end_sample, session_revision` outside model history. On arming, invalidate older audio, flush queued synthesis and scheduled playback, suppress all readouts including [background completions](../duplex_v2/live.py#L1582-L1618), backchannels, fallback and earcons. Gate production, gateway emission and rendering. Persist across reconnects within the same session. No implicit timed wake. A manual unmute gives the user an escape.
* While armed, run a small streaming cue detector with lexical verification. Require a stable complete cue from the intended user strictly after the command. Never match the command itself, partial prefixes, playback or corrected-away words. Stay muted on uncertainty. Decide explicitly whether a later quotation counts under “say” versus “call my name”. The simple default here is a literal later whole-word utterance by the user. Speaker attribution remains probabilistic. Process a following instruction in the same turn, revalidate pending tasks and discard stale speech.
* Test arm recognition, leakage on **every** path, false wakes, missed wakes, wake delay and useful post-wake answers independently. Include homophones, TV saying the exact cue, another speaker, commands during readout, 1/5/10/30 distractors, reconnects and long idle. Measure generated and rendered assistant samples, including low-level audio. Silence must hold from the command boundary through the end of the later cue. Track already-rendering tail separately for commands issued over playback.

## 2. Track A has a scheduling and grounding problem

**The 50–80 ms premise is unproven.** [NVIDIA's card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) describes an 80 ms streaming configuration. [Local decoding](../duplex_v2/stream_asr.py#L26-L32) defaults to `en-US` and zero lookahead. Measure `en-GB` versus `en-US` with the pinned processor. Log first partial, last revision of each critical slot, coverage of last voiced frame and finish-to-final separately. None alone is a microphone-to-answer clock. The [handoff](../HANDOFF.md#L422) already describes spoken Cedar Beacon failures.

| Component | Evidence in this path | Consequence |
|---|---|---|
| Pause decision | [Minimum 240 ms](../duplex_v2/foreground_contract.py#L13-L14), [three 80 ms quiet frames and decoded coverage](../duplex_v2/speech.py#L103-L124) | Frame phase and soft trailing phonemes move the boundary. |
| Browser PCM lead | [960 samples at 24 kHz](../duplex_v2/playout.mjs#L21-L23) | 40 ms before device output. |
| Residual | 400 − 240 − 40 = **120 ms** nominal | Must cover residual uplink, recognition, S1, text buffering, TTS, downlink, queues and device time on the critical path. Do not double-count work already overlapped. |
| Slow path | [960 ms recheck](../duplex_v2/live.py#L1329-L1348), [1,120 ms conditional fallback](../duplex_v2/live.py#L1634-L1644) needs terminal punctuation and a non-open ending. Maximum hold is still 2,720 ms. | Lowering one timeout cannot deliver the target. Hitting a slow path on more than 5% of eligible turns breaks p95. |
| TTS launch | [Boundary rule](../duplex_v2/speech.py#L21-L39) waits for punctuation or completion. Even an early comma needs eight words. [Prevoice is incompatible with model turns](../duplex_v2/live.py#L359-L366). | Token one, a speakable clause, first PCM and first audible useful word have different clocks. |

**Engineering target to test.** Aim for 140 ms through endpoint including residual capture, network and recognition, 70 ms remaining S1 work, 80 ms to first useful TTS buffer, 70 ms return and playback, 40 ms reserve. These allocations are aggressive hypotheses. Measure the joint distribution on one trace. Summing stage p95s gives no valid end-to-end percentile. If the p95 misses, the trace determines whether S1, TTS or transport gets replaced.

Start private speculative S1 work from stable partials, with a cached system prefix. Key drafts to exact transcript, dialogue, prosody, task and mute revisions. Revalidate on commit. Prime TTS on a short semantically stable phrase with safe boundaries for names, decimals and negation. Allow no provisional tool effects or audible output. Track speculation hits, invalidations, wasted GPU seconds and premature releases. If the 35B MoE misses the residual budget under S2 load, compare a smaller distilled S1 or a tiny routing head on the same turns before training another large adapter. Reserve capacity for ASR and TTS. Stress concurrent S2 prefill, cold starts and multiple sessions. Active parameters say little about resident weights, memory traffic or scheduler interference.

### Where a text cascade actually loses information

If two recordings produce identical text, tags, state and timing, S1 must assign them the same output distribution. It cannot reliably distinguish contrastive stress (“**I** said Tuesday” versus “I said **Tuesday**”), a pronunciation collapsed to the same spelling, whom overlapping speech addresses, or a whispered correction lost by 1-best ASR. More reward cannot recreate absent observations. Add calibrated token alternatives, timestamps, confidence, a spelling/confirmation path and a small acoustic side channel first. Measure the value of each on matched acoustic contrasts. None of the four user requirements proves a need for an end-to-end speech model. Track B Path 1 also serializes speech through text and cannot by itself guarantee continuously coordinated emphasis, rhythm or laughter. A trained Talker or explicit prosodic control would need its own listening trial.

### S2 cannot verify a live departure with the current tools

[Shadow S2](../duplex_v2/live.py#L1295-L1315) begins after the foreground answer has been assembled and can [add another spoken answer](../duplex_v2/live.py#L1010-L1035). It can overlap playback. It cannot shorten that answer's initial generation. Explicit dispatch is a different path. The [local](../duplex_v2/providers.py#L276-L305) and [Gemini](../duplex_v2/providers.py#L331-L346) general workers have [calculation tools](../duplex_v2/worker_math.py#L8-L27). A deterministic test register does not confer real timetable access. [Normalising prose for readout](../duplex_v2/live.py#L1554-L1618) supplies no evidence for the prose.

Disable unsolicited shadow speech for this sprint. Dispatch on explicit useful intent. Choose one actual read-only data source, or identify a time-varying fixture as such. Use a task ID, revision, arguments, source, observed time, expiry and structured result. Give S1 one short first-person bridge when the delay warrants it, then leave the floor available. Allow unrelated questions during pending work. At a safe gap, check cancellation, correction, mute, freshness and what was already heard. Say one bounded answer whose entities agree with the receipt. If verification failed, say so. Test a changed result, unavailable source, late result after cancel, side question and correction in the same sentence. Score dispatch precision/recall, useful answer time, unsupported claims, stale speech, duplication, provider leaks and cost per successful task. An uninterrupted stream of filler is a failure.

## 3. The training receipts overstate what was learned

### Track B

| Run | What the local code optimises | What to change |
|---|---|---|
| 9280047, Stage 1 | [Interpolates isolated token embeddings](../duplex_v2/track_b_train.py#L284-L347) to a batch-wide projected length, then averages MSE and cosine loss including padded regions. A short utterance's target changes with its batch mates. | Test invariance to padding and neighbours. Train masked transcript next-token likelihood through the frozen Thinker. Add aligned teacher distillation or a higher-rate auxiliary CTC head before stacking. Ensure CTC has enough frames for repeated labels. Report held-out WER and slot accuracy. |
| 9291936, Stage 2 | The routine appears [twice](../duplex_v2/track_b_train.py#L375). The [effective definition](../duplex_v2/track_b_train.py#L660-L759) adds a standalone low-rank residual and linear projection, gives those tensors Qwen-like names in its audit and [regresses embeddings](../duplex_v2/track_b_train.py#L789-L810). | No real Qwen attention LoRA or acoustic codec is optimised here. Rename the experiment and inspect real module paths and gradients. The [CE loader](../duplex_v2/track_b_train.py#L872-L884) optionally accepts Stage 1 weights. There is no demonstrated Stage 2 → CE lineage. |
| 9292246, `llm-ce` | [User crop → full encoder → projector → frozen LM](../duplex_v2/track_b_train.py#L956-L1014), teacher-forced assistant text plus tokenizer EOS. No per-example dialogue history, floor targets, silence actions, tool state or supervision for when to speak. | This is offline response prediction. It cannot validate online turn control. Log separate losses for transcript, slot, action, stop and response. Optimise timing from causally available prefixes with explicit negative examples. |

With the supplied 195 records and 120 updates, `120 × 4 = 480` individual forwards, or **2.46 passes**. The loop takes a mean over target tokens per record then averages four records. It cycles without shuffling. The first 90 records occur three times, the rest twice. The first evaluation rows are training rows. Every third presentation gets impulses before cropping. Because 195 divides evenly by three, the same subset is selected each pass and an impulse may land outside the crop. The best minibatch loss is especially uninformative. Frozen weights still require a backward path to audio embeddings. At 580 s per 480 presentations, a naive 600,000-presentation pass would cost about **201 GH200-hours**. This is a sanity check, sensitive to length, startup, feature caching and batching. Benchmark 1,000 representative inputs before scheduling a large run.

**The two train examples have no valid factual gold.** [The source scripts](../duplex_v2/simba_duet.py#L594-L632) supply “ten thirty” and Euston in the first user's audio. Nothing supplies platform six. The second user supplies Manchester tomorrow morning. Neither the origin nor a twenty-minute frequency is verified. Score preservation of the spoken slots separately from unsupported claims. The false Bristol answer is a real semantic error. Correctly parroting the invented timetable would also be a product failure. [Oakridge at four thirty](../duplex_v2/simba_duet.py#L754-L759) is another confirmation without a receipt. Convert these to clarification, dispatch and verified readout examples.

**Echo can leak labels.** The code mixes the entire assistant channel before cropping the user. On an overlap, a delayed part of the target answer may already be present. Compute the intersection of each delayed answer interval with the actual input prefix, report the number of affected examples and remove current/future target samples. Only mix causal **previously rendered** assistant audio through measured room responses. Compare clean, past echo, shuffled far-end and physical double talk. This is an exposure risk, not a finding that every row leaked.

**Investigate generation before modifying EOS loss.** The [pinned Qwen text configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) has **40** text layers and EOS 248044. [Tokenizer EOS](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/tokenizer_config.json) is `<|im_end|>`, 248046. The [generation configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/generation_config.json) accepts both. The [loader](../duplex_v2/track_b_train.py#L892-L938) builds from text config, loads with `strict=False` without inspecting missing keys, audits only a subset of frozen names and does not explicitly load the generation settings. The [template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/chat_template.jinja) can open thinking by default. The [decoder](../duplex_v2/track_b_train.py#L1003-L1014) removes special tokens from the evidence. The printed role fragments are consistent with decoding **past** a valid stop. The logs cannot prove whether it was emitted.

First compare text-only logits to the official load at the same pin, check every key, print the effective generation config and capture raw IDs, first EOS rank, location, stop reason and token-cap rate. Replay the original prompt twice with original and explicit dual stops. Then use `enable_thinking=False` consistently in training and evaluation and verify the template boundary token by token. Preserve the original sample IDs. A model that emits no valid stop under that controlled test has a training problem worth addressing.

### Track A and online RL

* **The curriculum creates fictitious timing.** [A turn of 1.6 s can qualify as a hesitation](../duplex_v2/phase2_dataset.py#L73-L76). The [compiler](../duplex_v2/phase2_dataset.py#L124-L191) pairs roughly half the words with 55% of the audio and invents a 320 ms pause. Even an overlap can receive the complete user turn and at least 240 ms of nominal silence. That leaks future words when a backchannel should have started. Pending and redirect scenes can arrive as `idle` with `pending=None`. [Track B rows](../duplex_v2/phase2_dataset.py#L198-L266) require an adjacent assistant answer, excluding the silent decisions. Recompile from actual sample offsets and the partial ASR available at the action time. Include near-identical opposite decisions, real task state, rendered assistant prefix and no-action windows. Time-shift the audio or change the suffix after the decision and test invariance.
* **Examples are a bad denominator.** [Dataset v2](../duplex_v2/ROADMAP.md#L105) gives 386 Track A rows from 122 episodes. Twice through is 772/1,572 or 49.1% of v3 presentations. That is still at most 386 distinct Phase 2 rows. The [loss](../duplex_v2/sft_train.py#L144-L201) weights supervised token positions. A one-token wait and a long answer have very different mass at equal weight. Report unique speakers, scripts and events, weighted tokens per action and gradient norms. Compare the 99-update export against v9b with identical prompts, flags, tools, transport and ASR. Also retain the historical v9b setup to isolate runtime changes. Record the actual base and adapter hashes. [The trainer](../duplex_v2/sft_train.py#L650-L656) initialises from a supplied snapshot. An export name cannot establish continuation from promoted rank-32 v9b.
* **Rollouts diverge from serving.** Compare the [compiler](../duplex_v2/phase2_dataset.py#L378-L391), [rollout](../duplex_v2/online_rollout.py#L104-L160) and [live template](../duplex_v2/foreground_contract.py#L69-L107). The Phase 2 compiler omits micro-tools. Rollout uses default persona and tool settings, virtual timing and a different result path. Match the actual live action masks, prompt tokens, audio availability, cancellation and result handling before GRPO. Replay the exact sampled decisions once through both paths and fail on divergence.
* **The reward misses the scarce decisions.** [Group standardisation](../duplex_v2/online_grpo.py#L65-L78) gives zero reward advantage for identical outcomes. [One advantage spreads over all completion tokens](../duplex_v2/recovery_loss.py#L21-L43), so a one-token decision in a 100-token trajectory gets 1% of nominal token weight. Measure group variance, decision-specific credit, KL, probability ratios, clip fraction and effective sample size. Use supervised floor decisions and explicit invariant checks first. A fluent answer must never buy back an incorrect wake, unsupported lookup or stale result.
* **No assumption of numerical parity.** The [176-token dry backward](../HANDOFF.md#L116) and [vLLM comparison](../HANDOFF.md#L136) used different paths. A 0.280-nat discrepancy corresponds to a probability ratio of about 1.32 or 0.76 even before an update. Verify behaviour versus learner on the actual policy, exact prefixes, stop tokens, sampling masks, kernels and MoE routing. Preserve the existing rejection limits. A matching rehearsal on one path does not validate another.

## 4. The first Track B experiment and the scaling decision

**Run a frozen, paired audio substitution test before one more update.** Test the claim that the current projector carries the spoken value into the Thinker. The examples in the brief establish domain plausibility only. A train-themed answer can be generated from a domain prior.

1. Freeze 200 minimal pairs from unseen speakers, preferably at least 20 speakers, across matched natural requests involving UK postcodes, names, digits, train times and corrections. Keep the speaker and carrier phrase fixed within a pair. Change one spoken slot, balance the values and recording order, and get two independent transcripts. Include in-domain examples with a mandatory repeat or confirmation and a separate novel-domain split. No train scripts, helper text containing the value, assistant leakage or differing prompt per value.
2. Use a common prompt and fixed answer carrier. Run the original checkpoint with its generation defects isolated. Compare gold text → Qwen, streaming Nemotron → Qwen, B with clean audio, B with duration-matched silence and B with within-pair swapped audio. Run the same B at the final phoneme and with bounded prefix delay. An untrained or mean projector is an optional prior control. Repeat a subset of the original train prompts with the same substitutions to separate memorisation from transfer.
3. Score both alternatives on **both** inputs. For values a and b use `d(x) = log P(answer_a | x) − log P(answer_b | x)` over matched candidates. A pair passes if `d(x_a) > 0` and `d(x_b) < 0`. Report the change in log odds, both-correct greedy slot rate, raw stop rate and answer correctness under swapping. Compute matched-minus-shuffled accuracy against original labels and require the generated value to follow the new audio when relabelled. Match token lengths where possible and counterbalance value frequency. Blind the scorer and cluster intervals by speaker.
4. Proposed engineering screen, fixed in advance. Require at least 95% text-oracle slot accuracy or repair the harness. If the upper 95% confidence bound on correct-audio lift over shuffled is below 10 percentage points, reject **useful grounding in this checkpoint** for this task. If the lower bound exceeds 10 points and at least 80% of pairs rank both ways correctly, fund a small alignment run. Mixed results are inconclusive. A ranking win with poor greedy output identifies a decoding or task-training gap. A clean offline win that disappears under prefix constraints identifies a streaming gap. This screen establishes neither product parity nor impossibility of audio-native models.

### How much data to buy

No defensible single number predicts parity. The [cross-domain evidence below](#what-published-results-can-tell-us) is exactly why the experiment needs stopping rules. These are **planning tranches**, not a claim that a dataset size is sufficient. At seven minutes per day two weeks buys 98 minutes, and 1,000 hours would take about 23.5 years. Stereo wall time, speech-active channel hours, cropped training seconds, events and repeat exposures must be inventoried separately.

| Purpose | First credible scale test | Increase only if |
|---|---|---|
| Lexical alignment | 25 → 100 → 300 → 1,000 unique transcribed hours, roughly 15k → 60k → 180k → 600k utterances at six seconds each. Include wideband conversational speech. | Held-out exact slots and prefix stability improve on new speakers under a fixed lookahead. Consider 2,500+ hours only if the curve still closes the gap. |
| Hard UK entities | Reserve 20–50 h of targeted real speech within the mix, around 12k–30k six-second examples. Include accented spelling, zero/oh, repeated digits, decimals, dates, stations, near-homophones and self-corrections. | Remaining errors reflect coverage. If gold text also fails, fix task state, prompt or tools first. Keep a separate locked test reserve. |
| Grounded dialogue | Start with 10k–30k diverse turns with verified slots, task receipts, corrections, clarifications and unavailable outcomes. Compare transcript supervision alone with response supervision added. | Dialogue utility rises without degrading transcription or inventing details. Do not pay for paired TTS where a text receipt suffices. |
| Floor timing | Start with 50–100 h of time-aligned real two-sided audio and a few thousand examples per critical event across independent sessions. Add targeted simulations for missing rare events. | At matched premature-release and false-cut rates, more true handoffs are timely. Budget hundreds of hours if event counts or coverage demand it. 1,000 hours of read books supplies essentially no interruption labels. |

Use [LibriSpeech](https://www.openslr.org/12) for a reproducible clean start, [Common Voice](https://commonvoice.mozilla.org/en/datasets) for reviewed accent coverage, and existing [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) **training** meetings for natural overlap. Preserve earlier AMI test meetings and group by participant. Human-human backchannels and telephone calls need separate room validation. Review the distinct access and reuse terms for [GigaSpeech](https://huggingface.co/datasets/speechcolab/gigaspeech) and [Fisher](https://catalog.ldc.upenn.edu/LDC2004S13) before counting available hours. The [current loader](../duplex_v2/track_b_train.py#L154-L163) accepts only `closed-content` manifests. Preserve [ADR-0003](../decisions/0003-provenance-classes.md) source classes, per-stream hashes, consent and split IDs. Separate the open-weights release candidate from any derivative whose redistribution is unresolved. Keep Simba for counterfactual timing, matched voices and rare failures. Keep GPT-Live comparison prompts quarantined from training. The pilot needs timing repair before its outputs can teach timing.

### Choose the streaming contract now

**Begin a causal or bounded-lookahead branch immediately.** Keep frozen Turbo as an offline control. A 30 s receptive field does not force a 30 s wait. But [trimming Whisper after a full forward](../duplex_v2/track_b_train.py#L956-L975) and [declaring 160 ms chunks](../duplex_v2/audio_native.py#L66-L72) provide no online guarantee. An appended syllable can change earlier states and the recurrent Thinker's state cannot be fixed by editing an old audio embedding. A fast benchmark on complete crops is silent about that cost.

* Compare full Turbo, rolling prefix Turbo and the existing [cache-aware Nemotron FastConformer](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) before the RNNT decoder. Verify access to intermediate frames, their rate, effective right context and pin before committing. A shared frozen encoder can feed Track A's recogniser, a floor head and an experimental continuous-feature bridge. Do not stack another 8× on an already subsampled encoder. Keep Qwen3.6 fixed so the comparison is interpretable.
* At 50 Hz, [8-frame non-overlapping stacking](../duplex_v2/audio_native.py#L362-L369) emits every 160 ms. The layer truncates incomplete groups, so streaming needs a carry buffer and a defined final flush. With uniformly phased events and no special flush, packet wait is about 80 ms on average and up to 160 ms. This is cadence, separate from future context and compute. Compare 4× and 8× with matched time limits. At fixed hidden width the [parameter count](../duplex_v2/audio_native.py#L210-L221) changes from 25.17M at 4× to 46.15M at 8×, so include a capacity-matched control. Keep the control head operating every 20–40 ms on lower-level features and the rendered far-end reference even while S1 is talking.
* For rolling Whisper, train on the exact prefix and padding schedule used online. Explicitly freeze committed blocks or roll back and replay the mutable suffix, including attention cache and recurrent state. Replace all future samples after time t while holding available input fixed. Committed decisions must be invariant. Measure feature drift, first stable slot, replay cost, real-time factor, p95 queueing and memory under concurrent generation. If cost or deadline fails, retire rolling Whisper from the live path. A streaming encoder alone still needs turn-policy training.

## 5. A parity test that can fail

**Retain Gate C as regression evidence.** The [7/7](../duplex_v2/ROADMAP.md#L14-L25) belongs to `bf16-pref-v9b`. The arithmetic and QA retention criteria [reuse the same evidence](../duplex_v2/promotion_readback.py#L86-L96). Context is 84/96. Holds test one side of turn-taking. The [Safety comparison](../HANDOFF.md#L5-L9) reports 27 gains and 16 regressions against SFT-v9 with a category floor permitting a one-point decline. Inspect paired failures separately. Those 200 sessions are an examiner protocol. They do not rank conversation against two live products. Run [Full-Duplex-Bench v2](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/main/v2/README.md) by capability with the original scoring and a separate stricter room score. Audit judge errors on UK names, inaudible speech and accent with humans.

**The Chrome gate has changed meaning.** The old 542.43 ms ordinary result passed a 550 ms software gate and already exceeds 400 ms. The historical 69.57 ms cutoff predates this deferred path. [The scorer stops searching at mic_start](../duplex_v2/replay_chrome.mjs#L318-L334), excluding a later ASR-driven cutoff. Follow speech identity until actual cutoff, resume or timeout. The [room protocol](../duplex_v2/ROOM-TRIALS.md#L84-L88) uses a 500 ms threshold and only six barge-ins. The [Chrome arithmetic and project names](../duplex_v2/chrome_fixtures.py#L31-L40) recur in [synthetic redirects](../duplex_v2/simba_duet.py#L692-L702) and [arithmetic](../duplex_v2/simba_duet.py#L758). Keep them as smoke tests. Check the 400 curriculum rows against the sealed rosters by raw hash and normalized template, entity, speaker and recording family. Script reuse is visible. Exact test-row inclusion remains unverified.

**Rescore the GPT-Live pilot.** [The check](../duplex_v2/gpt_live_synth.py#L569-L574) detects any PCM16 peak ≥328, about −40 dBFS. [The recorder](../duplex_v2/gpt_live_synth.py#L633-L655) concatenates returned chunks and [resets its voiced flag](../duplex_v2/gpt_live_synth.py#L700-L744) before sending each turn. Speech before cue completion can count as a valid wake, and quiet nonzero audio can pass as silent. The reported 2/3 supports that heuristic only. Preserve synchronized input, arrival and rendered sample timelines with gaps. Inspect delegation requests, actual execution, returned results and spoken use. The [reader](../duplex_v2/gpt_live_synth.py#L633-L666) has no handler that performs a client-side task and returns the result. The script's questions and generated narration alone cannot establish a completed [delegation](https://developers.openai.com/api/docs/guides/live-delegation).

### Proposed locked scorecard

Pre-register the candidate and margins before opening the test split. Treat sub-400 ms as **p95 on ordinary completed turns**, with separate strata for clarification, holds, interrupted speech and slow external work. Do not infer that either comparator meets this target. Compare v9b and v3 on matched new settings, then the best Track A, B where runnable, [GPT-Live 1.1](https://developers.openai.com/api/docs/guides/live-conversations) and [Gemini Live](https://ai.google.dev/gemini-api/docs/live-guide). Pin returned model version, voice, interruption settings, region, transport, tools and test date. Run controlled audio injection for reproducibility and separate closed-loop human sessions through speakers. Use the same tasks, equivalent evidence access, calibrated levels and randomised order. Report default product settings separately from tuned settings.

| Axis | Denominator and clock | Candidate rule |
|---|---|---|
| Responsiveness | Ordinary turns, last user phoneme to first **useful** audible assistant onset on one independent recording. Also report first sound, substantive answer and final task resolution. | p95 <400 ms. Report p50/p95/p99, sample sizes and tails by cohort. Filler, no answer, false starts and timeouts cannot be silently discarded. |
| Interruption | Every intended takeover, including single syllables, 0–400 ms starts and simultaneous talk. User onset to last audible obsolete assistant sample. Track temporary duck, stop, resumption and understanding separately. | p95 <250 ms, target at least 98% takeover recall with misses counted, and no loss of the initial word. Score wrong speaker, backchannel and uninterrupted hold controls. |
| Noise | Per exposed playback hour and per incident. Footfalls, taps, keys, cough, breath, laughter, TV, far-end echo, double talk and silence. | Zero destructive cuts observed and upper bound below 0.1/h as a first target. Also report false ducks, depth, duration, skipped words, duplicates and audible recovery gaps. |
| Conditional silence | Per armed session from command to complete cue. Check output stream and render bus, then intended wake and correct next action. | Zero leaked assistant samples and false wakes in locked trials. Require wake recall at least 99% and measure its p95. A permanently muted model fails. |
| Entity fidelity | Per critical field and per all-correct utterance at ASR, S1, task arguments and final heard output. Include UK postcode, date, time, name, phone number, repairs and pronunciation. | Score exact canonical slots, clarification rate and wrong confident commitments. Measure accuracy at equal answer coverage. For B require a paired one-sided 95% lower bound above −1 percentage point versus A per critical family, then a material win on a named duplex outcome. |
| Delegation and voice | Fresh external result under distraction, unavailable data, changed/cancelled requests, delayed response and concurrent load. Blinded UK listeners compare isolated clips and whole dialogues. | No stale, unsupported, duplicate or internal-model speech. Score completion, delay, preference, naturalness, accent, intelligibility, prosody, speaker consistency and cost. Require a predeclared non-inferiority margin versus each vendor, e.g. lower bound ≥45% preference counting ties half. |

Run packet-loss bursts, jitter, reconnects, Bluetooth versus speakers, changing room acoustics and simultaneous sessions with S2 busy. Exercise WebSocket and optional [unordered, no-retransmit reply channel](../duplex_v2/live.html#L211) separately. [Loss concealment](../duplex_v2/opus_replies.mjs#L75-L96) can hide damage in aggregate playback counts. Include long utterances straddling [146 × 80 ms = 11.68 s](../duplex_v2/live.html#L411). Preserve per-stage sample indices, monotonic timestamps, render acknowledgements and independent acoustic measurements. Use source-approved, privacy-preserving evidence.

**Quantify the uncertainty.** With zero failures in n independent trials the one-sided 95% upper bound is `1 − 0.05^(1/n)`. Zero of six is compatible with 39.3% failure. Zero of 300 gives 0.994%, zero of 3,000 about 0.100%. Zero events in 30 exposed hours gives about 0.10/h under a stationary Poisson model. Repeating the same speaker and room breaks independence. Start with 300 distinct silence sessions and several hundred real interruptions, then power paired entity trials from pilot disagreement rates. As an illustration, 5% paired discordance at a true tie needs about 3,100 independent paired cases for a one-sided 1-point margin at 80% power under a normal approximation, before cluster or multiple-comparison adjustments. Bootstrap speakers and sessions, publish denominators and preserve inconclusive results. If multiple systems are tied on a small pilot, keep the incumbent. Two weeks can expose a failure much faster than it can establish parity.

## 6. Two weeks, in order

| Priority | When | Deliverable and stop decision |
|---|---|---|
| 1 | Days 1–4 | Repair probe lifetime, early-onset handling and durable mute. Fix the Chrome event window and enforce sample-level regression tests. Run the frozen B substitution screen in parallel as soon as loader and stop controls pass. Any leaked silence or lost suffix blocks promotion. |
| 2 | Days 5–9 | Trace real endpoint → S1 → first speakable clause → TTS → speaker under load. Compare local speech detection plus reversible pause, short-cadence floor decisions and private speculation. Re-audition v9b versus v3 in random order, same runtime. Include one verified asynchronous task under correction. Keep v9b if v3 cannot beat it cleanly. |
| 3 | Days 10–14 | Run the locked physical and comparator pilot, report intervals and failures. Publish the decision per track. For B, benchmark the causal encoder against Turbo on held-out prefixes and launch at most a small transcript-alignment tranche if the objective, input provenance and compute budget are justified. No production swap on an offline win. |

**Cut three things now.** (1) Quota-driven synthetic batches and unsupported target facts. Keep targeted paired cases tied to a measured failure. (2) Online GRPO and unsolicited shadow responses until the rollout matches the runtime and rewards measure heard outcomes. (3) Stage 2 proxy scaling, a codec Talker build and Qwen4 migration until the bridge earns them. Keep the dual-track plan. Put the burden of proof on the additional complexity.

## What published results can tell us

**No cited experiment establishes an hours-to-parity threshold for streaming UK names, postcodes and numbers.** A useful comparison has to specify the target, the available audio at decision time and the evaluation domain. These are author-reported results, including recent preprints, reviewed on 12 December 2026.

### How much speech for the bridge?

| Study | What was actually measured | Implication for Duplex Live |
|---|---|---|
| [Fong et al., Interspeech 2025, Table 1](https://www.isca-archive.org/interspeech_2025/fong25_interspeech.pdf#page=3) | Frozen Whisper-large-v3-turbo, 5× downsampling, frozen EuroLLM-1.7B, trained projector. At 10, 50, 100 and 200 hours of Italian Common Voice, in-domain word error rates were 14.0%, 9.2%, 7.6% and 6.4%. At 200 hours it beat standalone Turbo in-domain (7.1%) but lost on Italian FLEURS (13.2% vs 5.8%). | The same encoder can win a familiar test and more than double errors elsewhere. Hold out speakers, domains, entity values and microphones separately. |
| [Ma et al., SLAM-ASR, 2024, §§3–4 and Tables 3–5](https://arxiv.org/pdf/2402.08846#page=4) | 960 hours of LibriSpeech, 10 Hz, transcript loss. Whisper-large-v2 plus Vicuna-7B scored 2.58% and 6.47% WER on test-clean and test-other. The headline 1.9% and 3.8% used HuBERT X-Large. | A 1,000-hour transcription trial has precedent. The headline result does not transfer to a different encoder, 6.25 Hz, spontaneous speech or response-only training. |
| [Fixie, Ultravox v0.3](https://github.com/fixie-ai/ultravox/releases/tag/v0.3) and [v0.4.1](https://github.com/fixie-ai/ultravox/releases/tag/v0.4.1) | v0.3 used 2,500 hours, generated continuations and knowledge distillation. v0.4.1 switched to Whisper-large-v3-turbo and reported over 10,000 multilingual hours. | Encoder, task mix and language coverage changed. These releases do not isolate the return on extra hours. |

An inexpensive test for reliance on audio is to keep the prompt fixed and substitute silence or a different recording, as in [Cho et al., September 2026, §2](https://arxiv.org/pdf/2609.04637#page=2). Their task was multiple-choice audio QA. For Duplex, use matched spoken pairs where only the required entity changes. Check that the answer changes **to the new correct value**, so generic sensitivity to noise earns no credit.

### Streaming constraints

The [Whisper Turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo) documents a 30-second receptive field. The [reference encoder](https://github.com/openai/whisper/blob/main/whisper/model.py#L166-L194) applies unmasked self-attention. Prefix-only inference with right padding can run before 30 seconds, but adding observations can change earlier states. Recomputing a window does not update audio embeddings already consumed by the Thinker. Bound and train the commit delay, or explicitly roll back and replay the affected suffix.

* [Zhou et al., June 2025, §4.2, Table 2](https://arxiv.org/pdf/2506.12154#page=3) adapted Whisper Medium with attention masks and a CTC branch. After 5,800 hours of earnings calls, rescored WER was 17.30% at 1,000 ms chunks, 21.20% at 240 ms and 25.54% at 100 ms. This quantifies a possible loss from short chunks even with adaptation. Chunk duration is only one component of live latency.
* [Noroozi et al., December 2023, §3](https://arxiv.org/pdf/2312.17279#page=2) describe cache-aware FastConformer. Independent layer lookahead can accumulate through depth. Consistent chunk boundaries bound it. Measure the effective right context of the whole path, including framing, convolution and pooling.

### How much duplex experience?

* [Moshi, 2024, §§4–5](https://arxiv.org/pdf/2410.00037#page=18) uses a 7-million-hour audio collection, diarised streams, 2,000 hours of two-sided Fisher telephone conversation and over 20,000 hours of synthetic speech. Its reported 160 ms theoretical and roughly 200 ms practical streaming latency do not measure the delay from a human's last phoneme to the first useful browser audio. [PersonaPlex, 2026, §§3–4](https://arxiv.org/pdf/2602.06053#page=4) started from Moshi, used 1,840 hours of synthetic service dialogue plus 410 hours of QA and reports an additional 1,217 Fisher hours for the released model.
* [An LLM Is All You Need, November 2026, Tables 1 and 3](https://arxiv.org/pdf/2611.14774#page=10) starts from a speech-capable Qwen3-Omni. The reported 30.5 B200-hours for Thinker adaptation exclude data generation and evaluation. The interruption stage used 36,621 dialogues over 1,058 hours. The next stage reused these and repeated 701 backchannel dialogues eight times. The reported interruption stop latency was 750 ms. Count unique interactions and hours separately from training exposures.
* [DuplexCascade, March 2026, §§3–4 and Fig. 3](https://arxiv.org/pdf/2603.09180#page=3) simulated control decisions from 50,000 text dialogues with streaming ASR and TTS at inference. Longer buffers improved turn decisions up to a point while increasing delay. A cascade can learn interaction policies. These results do not establish a 400 ms product.

### Why published scores can mislead

* [Full-Duplex-Bench v1.5, July 2025, §§2.2–2.3](https://arxiv.org/pdf/2507.23159#page=2) separates interruption, backchannel, speech to another person and background speech. Stop latency starts at overlap onset. Response latency starts at overlap end. Its simulated background speech leaves taps, footsteps, coughs and physical speaker echo untested.
* [InteractionBench, November 2026, Table 2 and §§3.2, 6.3](https://arxiv.org/pdf/2611.02430#page=4) accepts turn starts up to 2.5 seconds after the user's last word. Its keyword grader can pass earlier speech before the keyword. Changing the clock changed the reported GPT-Live timing aggregate from 86% to 56%. Table 3 identifies `gpt-live-1`. The project's `gpt-live-1.1` needs a fresh comparison.
* [Voice-Light, September 2026, Table 4 and §7](https://arxiv.org/pdf/2609.20995#page=5) combines reversible playback, speculative generation and browser acknowledgements. At one false cutoff each in 37 hold cases, an earlier learned policy recalled 12.53% of completed turns before timeout versus 95.60% for a Silero timing policy. They used different minimum waits of 560 and 640 ms. The deployed case study reported 758 ms median from final VAD endpoint to first server audio in 36 turns. Neither endpoint captures the entire user experience.
* [Nishi, September 2026, Fig. 2](https://arxiv.org/pdf/2609.13445#page=2) observed spontaneous lexical onsets during five minutes of digital-zero input in 12/40 Moshi and 11/40 PersonaPlex continuations following a fixed exchange. These are model-internal events in a controlled probe. Enforce requested silence at playout and include long idle intervals in testing.

## Local reproduction

The four-file offline run under the cached Python 3.12 environment produced **242 passed, 18 skipped**. In a second cached environment with Python 3.14 and Torch 2.14.0, the 14 selected Torch-dependent checks yielded **12 passed, 1 skipped, 1 failed**. The [four-step constant-input test](../duplex_v2/test_phase2_and_audio_native.py#L658-L680) at learning rate 0.005 repeated the failed loss assertion in isolation (0.673794 → 3.542559). Diagnose the test and optimiser under pinned dependencies. This does not establish divergence on GH200. The two environments have different coverage. The gateway probes below use no provider, microphone, model asset or real speaker.

Run each block separately from the repository root. Use an environment with the dependencies already present. The gateway probes use Python with aiohttp and NumPy. The worklet probe uses Node and mocked browser objects, 10 ms input ticks and simulated pending playback. These are regression reproducers for the reviewed source revision. After repair, the silence probe should time out waiting for forbidden PCM.

```sh
python -m pytest -q -p no:cacheprovider -rs duplex_v2/test_runtime.py duplex_v2/test_phase2_and_audio_native.py duplex_v2/test_gcp_ephemeral.py duplex_v2/test_simba_duet.py
python -m pytest -q -p no:cacheprovider duplex_v2/test_phase2_and_audio_native.py::test_torch_stage1_loop_if_torch_available
```

Short SHA-256 fingerprints for the working tree at review time

| File | SHA-256 prefix |
|---|---|
| `duplex_v2/live.py` | `3cce84f51cc6a16b` |
| `duplex_v2/live.html` | `d69e0ee07f4f34aa` |
| `serving/hybrid/worklet.js` | `3c6a0c7f1be7dc96` |
| `duplex_v2/track_b_train.py` | `64a6c5b06648f0e7` |
| `duplex_v2/phase2_dataset.py` | `a6fde4dcc9b0ded9` |
| `duplex_v2/simba_duet.py` | `72905b9fa5b5f246` |
| `duplex_v2/gpt_live_synth.py` | `568f5ded0c4ddc14` |

<details>
<summary>Empty recognition after three packets</summary>

```sh
python - <<'END_PROBE'
import asyncio, struct, json
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
from duplex_v2.live import application

class Worker:
    async def ask_async(self, question):
        return "Here is the complete result."
class Foreground:
    async def foreground_turn_stream(self, *a, **kw):
        yield {"delta":{"content":"Hello."},"finish_reason":"stop"}
class Listener:
    partial_endpoint = True
    async def recognize_with_partials(self, audio, on_partial):
        async for _ in audio:
            pass
        return ''
class Speaker:
    async def frames(self, text):
        for i in range(10):
            yield struct.pack('<f', (i+1)/100) * 1920

async def run(probe, hold):
    traces=[]
    app=application({'local':Worker()},'local',Speaker(),Listener(), audit=traces.append,foreground=Foreground(),model_turns=True,natural_persona=True)
    async with TestClient(TestServer(app,host='127.0.0.1')) as c:
        async with c.ws_connect('/ws',origin=str(c.make_url('/')).rstrip('/')) as ws:
            frames=[]; events=[]
            await ws.send_json({'kind':'enable_readout'})
            await ws.send_json({'kind':'delegate','question':'Say hi.'})
            async def finish_mic():
                await ws.send_bytes(struct.pack('<f',0.25)*1920)
                await asyncio.sleep(hold)
                await ws.send_json({'kind':'mic_end','capture_epoch':1})
            while True:
                try:
                    m=await ws.receive(timeout=1.2)
                except asyncio.TimeoutError:
                    break
                if m.type==WSMsgType.BINARY:
                    frames.append(struct.unpack('<II',m.data[:8]))
                    if len(frames)==3 and probe:
                        await ws.send_json({'kind':'mic_start','capture_epoch':1,'barge_probe':True})
                elif m.type==WSMsgType.TEXT:
                    events.append(m.json()['kind'])
                    if events[-1]=='microphone_listening':
                        await finish_mic()
                else:
                    break
            print(json.dumps(dict(probe=probe,held_ms=hold*1000,pcm_packets=frames,events=events,trace=[r['kind'] for r in traces])))
async def main():
    await run(False,0)
    await run(True,0)
    await run(True,.16)
asyncio.run(main())
END_PROBE
```

</details>

<details>
<summary>Onset during and after the settling guard</summary>

```sh
node --input-type=module <<'END_PROBE'
import vm from "node:vm";
import fs from "node:fs";
const page = fs.readFileSync("duplex_v2/live.html","utf8");
const script = page.split('<script type="module">')[1].split('</script>')[0].split('\n').filter(s=>!s.startsWith('import ')).join('\n');
let device;
globalThis.sampleRate = 24000;
globalThis.AudioWorkletProcessor = class {port={}};
globalThis.registerProcessor = (name,ctor)=>device=ctor;
await import("./serving/hybrid/worklet.js");
for (const [start,dur] of [[100,800],[500,100],[500,800],[500,160]]) {
  let now=1000, ws, audio;
  const els={}, events=[];
  const get=k=>els[k]??={};
  const scope={
    document:{getElementById:get},location:{host:'localhost',search:''},URLSearchParams,
    performance:{now:()=>now},setTimeout:()=>0,clearTimeout(){},
    navigator:{mediaDevices:{getUserMedia:async()=>({getAudioTracks:()=>[{getSettings:()=>({}),addEventListener(){}}],getTracks:()=>[]})}},
    WebSocket:class {static OPEN=1; readyState=1;bufferedAmount=0;constructor(){ws=this}send(d){if(typeof d==='string')events.push([now-1000,JSON.parse(d).kind])}},
    AudioContext:class {sampleRate=24000;audioWorklet={addModule:async()=>{}};async resume(){} createGain(){return {gain:{}}} createMediaStreamSource(){return {connect(){}}}},
    AudioWorkletNode:class {port={};constructor(ctx,tag,opts){audio=new device(opts);audio.port.postMessage=d=>{
      if (d.kind) events.push([now-1000,d.kind]);
      this.port.onmessage({data:d})};
      this.port.postMessage=d=>audio.port.onmessage({data:d})}
      connect(){return {connect(){}}}},
    DuplexPlayout:class {hasPendingAudio(id){return Boolean(id)} duck(id,yes){events.push([now-1000,'duck='+yes])}interrupt(){return {played_ms:100}}},
    acceptsSpeechStart:()=>true,window:{dispatchEvent(){}},CustomEvent:class {}
  };
  vm.runInNewContext(script.replace('} catch (error) {\n    closeMicrophone();','} catch (error) { throw error; closeMicrophone();'),scope);
  const receive=data=>ws.onmessage({data:JSON.stringify(data)});
  receive({kind:'ready',natural_persona:true,model_turns:true,providers:[],speaker:true,microphone:true});
  await get('mic').onclick();
  receive({kind:'speech_started',id:1});
  for(let t=0;t<start+dur+400;t+=10){
    now=1000+t+10;
    const x=Float32Array.from({length:240},(_,i)=>t>=start&&t<start+dur?.10*Math.sin(2*Math.PI*800*i/24000):0);
    audio.process([[x]],[]);
  }
  console.log(JSON.stringify({start,dur,events:events.filter(e=>e[0]>0).map(([time,kind])=>[time-start,kind])}));
}
END_PROBE
```

</details>

<details>
<summary>Six distractors and a split tool name</summary>

```sh
python - <<'END_PROBE'
import asyncio, json, struct
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient,TestServer
from duplex_v2.live import application
from duplex_v2.speech import foreground_events
class Worker:
    async def ask_async(self, q):return 'OK'
class Speaker:
    async def frames(self,txt):
        yield struct.pack('<f',.11)*1920
class Listener:
    partial_endpoint=True
    count=0
    async def recognize_with_partials(self,audio,on_partial):
        self.count+=1
        async for _ in audio:pass
        return 'Stay silent until I say Geronimo.' if self.count==1 else f'Distractor number {self.count-1}.'
class Fg:
    async def foreground_turn_stream(self,text,*,pause_ms,history=(),**kw):
        print(text,len(history),any('Geronimo' in m['content'] for m in history))
        if 'Distractor number 6.' in text:
            yield dict(delta=dict(content='Hi there.'),finish_reason='stop')
        else:
            yield dict(delta=dict(tool_calls=[dict(index=0,id='t',function=dict(name='stay_silent',arguments=json.dumps({'reason':'quiet'})))]),finish_reason='tool_calls')
async def main():
    app=application({'local':Worker()},'local',Speaker(),Listener(),foreground=Fg(),model_turns=True,natural_persona=True)
    async with TestClient(TestServer(app,host='127.0.0.1')) as c:
        async with c.ws_connect('/ws',origin=str(c.make_url('/')).rstrip('/')) as ws:
            async def wait_for(kind):
                while True:
                    m=await ws.receive(timeout=3)
                    if m.type==WSMsgType.BINARY:
                        print('AUDIO packet at',i, 'bytes',len(m.data)-8)
                        if kind=='pcm':return
                    elif m.json()['kind']==kind:return
            await wait_for('ready')
            await ws.send_json({'kind':'enable_readout'})
            await wait_for('readout_enabled')
            for i in range(1,8):
                if i>1:await asyncio.sleep(1.35)
                await ws.send_json({'kind':'mic_start','capture_epoch':i})
                await wait_for('microphone_listening')
                await ws.send_bytes(struct.pack('<f',.25)*1920)
                await ws.send_json({'kind':'mic_end','capture_epoch':i})
                await wait_for('pcm' if i==7 else 'foreground_silent')
    async def gen():
        yield dict(delta=dict(tool_calls=[dict(index=0,id='t',function=dict(name='stay_',arguments=''))]),finish_reason=None)
        yield dict(delta=dict(tool_calls=[dict(index=0,function=dict(name='silent',arguments='{"reason":"quiet"}'))]),finish_reason='tool_calls')
    print('if split tool name', [ev async for ev in foreground_events(gen(), allow_live_fallbacks=True)])
asyncio.run(main())
END_PROBE
```

</details>
