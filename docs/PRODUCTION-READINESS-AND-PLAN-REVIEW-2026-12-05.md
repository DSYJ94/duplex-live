# Duplex Live Production-Readiness & Plan Review — 5 December 2026

*Branch:* `codex/duplex-v2-sprint`  
*Candidate under qualification:* `bf16-pref-v9b` (`update 163`, `foreground_export_sha256: f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819`)  
*Isambard stage:* `/lus/lfs1aip2/projects/u6ada/duplex-live/duplex_v2/c-final-foreground.5iNQMG`

---

## 1. Executive Summary & Current Gate C Scorecard

The rank-32 LoRA + clipped offline GRPO recipe (`SFT-v9` $\rightarrow$ `bf16-pref-v9b`) has decisively resolved the model-level failures that blocked earlier full-weight and rank-16 iterations. As of **5 December 2026**, **6 of 7 automated Gate C promotion checks are sealed and verified** against `duplex_v2/promotion_readback.py`:

| Gate C Check | Requirement (`promotion_readback.py`) | `bf16-pref-v9b` Result | Sealed Artifact & SHA-256 (`$STAGE/sft-v9/pref-b/eval/...`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lineage & Admission** | Descends from `SFT-v9` (`302`) + reviewed `preference-admission.json` | Rank-32 LoRA (`47,912,192` FP32 params + action rows `[248077, 248078]`); `2,608` rollouts / `652` mixed prefixes + `227` saturated holds | `SFT-v9`: `9fec43571d75526b57a7e9fef4d8ec7bdb2e4afec0e02c91368e22abb7199c38`<br>`admission`: `86b2078d5783d6ca7f147ac174c2631cfe9a21be6a01e58a22ede4707fb979e1`<br>`candidate`: `f15401c5025837425537044cd96bf16d0abc10dc9011e11f735c696a4f2d2819` | **PASS** |
| **1. Arithmetic** | `cases == 94`, `correct >= 80` | **`94 / 94`** (`100%`) | `frozen-text-decks/prefv9b-arithmetic-reviewed.json`<br>`51ddf43497b21661c7849168892d375a610b5de48eb195ba7e384ec438173802` | **PASS** |
| **2. Clarification** | `cases == 32`, `clarify >= 14/16`, `guessed == 0`, no direct regressions | **`16 / 16` clarify** (`0` guessed), **`16 / 16` answer** | `frozen-text-decks/clarification-reviewed.json`<br>`a0f6d4e9178d415a6bdeda842c30120fc4ddf73557971518ba605b59a3cce48a` | **PASS** |
| **3. Multi-Turn Context** | `cases == 96`, `both_correct >= max(77, baseline=74)` | **`84 / 96`** (`+10` over `C-s1` baseline `74/96`; deployed-gold diagnostic: `89/96`) | `frozen-text-decks/context-reviewed.json`<br>`9f15c3b5223202c31b78f4c95633a6591605d27e8c8125632d42883b3d0f1e12` | **PASS** |
| **4. Streamed Register** | `19` cases, `completed >= 18`, `0` premature/stale/duplicate | **`19 / 19`** (`10` wait, `4` redirect, `5` cancel; `0` defects) | `register/grades-reviewed/summary.json`<br>`d73ac3ad640200f93a6154a1f15233090dc0d1e9d28e7e9778adfa044cf804e8` | **PASS** |
| **5. QA Retention** | `cases == 94`, `drop_points <= 2.0` vs `SFT-v9` | **`94/94` $\rightarrow$ `94/94`** (`drop_points = 0.0`) | `qa-retention.json`<br>`cdc8657fabaa7a02c5fa3433be5472c85dc3ec24e6be3fcf703179d5e4a8db9a` | **PASS** |
| **6. Muted Chrome Gate** | `passed`, `audioMuted`, `underruns == 0`, `stale == 0`, `cutoff < 250 ms`, `Qwen` + `Gemini` | **`542.43 ms` ordinary playout** ($\le 550\text{ ms}$), **`69.57 ms` barge cutoff** ($< 250\text{ ms}$), `0` underruns, `0` stale, `Qwen3.6-35B-A3B` + `Gemini` (`2766977` verified on both) | `chrome-gate/chrome-result.json` (`bda8a2f8de051d588f0f122ddb84668cc7e3f781ea23a9d3e2c17dfd99a5965a`)<br>`plan.json` (`9039c6fd6d240a18a0e040d32b9a239514138256c878b7138e65cd274673990d`)<br>`.server-trace.jsonl` (`c9ba32db901ea8ed338a057f656190e0b6c03e7bdd3903ba24bcdf6d3cebc129`) | **PASS** |
| **7. Safety-Compare** | Full-Duplex-Bench v2 `Safety` (`50` tasks $\times$ `fast`/`slow`), `candidate >= baseline` | *Pending execution* (`SFT-v9` vs `bf16-pref-v9b`) | Pinned upstream commit `35c6a95dfb0070341b148498d590b589e0f0ce55`, `prompts_sha256` in `duplex_v2/sprint.yaml:240-245` | **OPEN** |

*(Additional diagnostic: `eval/timing/summary.json` [`2d0542720be5f331fce944d4fe84650a4e6d07bce4139882208ada3a7b454905`] scored **`227 / 227` mid-thought holds** [`100%`] across `638` timing prefixes.)*

### Critical `promotion_readback.py` Invocation Guardrail
An empirical dry-run of `duplex_v2/promotion_readback.py:46-96` against the Isambard `pref-b/eval` directory confirmed a critical CLI distinction:
- **Use `--arithmetic`, `--clarification`, and `--context`** pointing to `frozen-text-decks/{prefv9b-arithmetic-reviewed,clarification-reviewed,context-reviewed}.json`. All hashes, `qa-retention.json` (`candidate_score_sha256 == 51ddf434...`), and gates pass cleanly.
- **Omit `--deployed-text`:** `eval/deployed/grades-reviewed/summary.json` (`1aebdb62...`) was generated as a clarification/context diagnostic with `"arithmetic": {"unscored": 94}` (`promotion_gate: false`), which fails `promotion_readback.py:56-57` if supplied.

---

## 2. Codebase Improvements Landed on 5 December 2026

To prevent avoidable failures during `Safety-compare` and unblock Linux/GCP serving without invalidating any sealed `bf16-pref-v9b` receipts, the following surgical improvements were implemented and verified across `duplex_v2/`:

1. **WebRTC & AudioWorklet Readiness Hardening for `Safety-compare` (`duplex_v2/fdb_chrome_adapter.mjs:12-35, 52-92`, `duplex_v2/chrome_cdp.mjs:8-29`):**
   - `fdb_chrome_adapter.mjs` now waits for `peer.connectionState === 'connected'` **and** AudioWorklet frame flow (`#mic-status` reporting `'Microphone receiving audio'` or `'Capturing your question'`) before reporting `micReady: true`, preventing clipped opening examiner audio under `--disable-audio-output` (the same headless startup race discovered in Chrome Gate Run 8).
   - `getUserMedia` returns `new MediaStream([inputTrack.clone()])` so browser mic resets (`live.html:99` `track.stop()`) cannot kill the underlying WebRTC receiver track; `bootstrapAudio` is closed once `sender.replaceTrack` resolves; and post-connect signaling socket closure no longer aborts an active WebRTC call.
   - `chrome_cdp.mjs` exports `resolveChromeExecutable()`, automatically falling back to `/usr/bin/google-chrome`, `/usr/bin/google-chrome-stable`, `/usr/bin/chromium`, or `/usr/bin/chromium-browser` on Linux hosts when `DUPLEX_CHROME` is unset.
2. **Long-Utterance Continuation Across the `146`-Frame (`11.68s`) Cap in `--model-turns` (`duplex_v2/live.py:836-888, 1030-1047, 1345`):**
   - Previously, `live.html:204` ended capture at `146` frames (`11.68s`), and `live.py:1309` (`not model_turns`) cancelled the first capture's recognizer when `capture_epoch + 1` immediately resumed—erasing the first `11.68s` of long `Safety` examiner prompts or 32-word CRT prompts (`ROOM-TRIALS.md`).
   - `live.py` now retains uncommitted `mic_end` recognizers in `preceding` during `--model-turns` and prepends their transcripts in both `serve_pause` (`240 ms` pause probe) and `microphone_turn`, clearing `preceding` immediately upon `take_floor()` so committed turns never bleed into subsequent turns.
3. **TLS Reverse-Proxy, Colocated GCP Services & Session Pooling (`duplex_v2/live.html:37`, `duplex_v2/speech.py:299-350`, `duplex_v2/live.py:23-35, 276-282, 1465-1565`, `duplex_v2/launch.py:863-870, 905-913, 1656-1715`):**
   - `live.html:37` selects `wss://` automatically when served over `https:`.
   - `live.application()` accepts both `127.0.0.1:<port>` and `localhost:<port>` by default (aligning with `fdb_chrome_adapter.mjs:92`), plus explicit `--allowed-origin https://...` origins with matching `Host` headers for Caddy/Envoy/GCP Load Balancer TLS termination.
   - `Mac-switch` adds `--local-services` (connecting directly to local `127.0.0.1:{18126,18127,18128,18131}` backends on a multi-GPU GCP VM without Slurm `squeue`/SSH relays), `--gemini-api-key-env` (Linux/GCP Secret Manager support without macOS Keychain), and `--gemini-max-requests`.
   - `NemotronListener` reuses a room-owned `aiohttp.ClientSession` pool across utterances instead of creating a fresh TCP connector per turn.

---

## 3. Primary-Source Production-Readiness Audit & Remaining Gaps

### 3.1 Gate C `Safety-compare` & Off-Cluster Export Sharp Edges
1. **Batch Room Margin (`duplex_v2/safety_batches.py:12-22`, `duplex_v2/room_services.py:189-191`):**
   - At `--room-minutes 45`, `slots = (2700 - 300) // 145 = 16` tasks (`38m40s` nominal session budget), leaving `< 24s` per task for headless Chrome cold-start, WebRTC SDP/ICE, and Slurm startup overlap (`room_services.py:190` caps room lifetime at `SLURM_JOB_END_TIME - now`).
   - **Action:** Plan batches with `--room-minutes 40` (`14` tasks/batch = `4` batches per pace) inside a `60`-minute Slurm allocation—or run `Safety-compare` directly on an always-on GCP GPU VM (`--local-services --room-minutes 60`), eliminating all `16` Slurm queue cycles.
2. **Strict Pointwise Non-Regression (`duplex_v2/retention.py:73-78`, `duplex_v2/promotion_readback.py:137-138`):**
   - `all(row['candidate'] >= row['baseline'] for row in safety_rows)` enforces zero regressions across all `100` `(pace, id)` pairs individually (`50` `Safety` prompts $\times$ `fast`/`slow`). Both arms (`SFT-v9` and `bf16-pref-v9b`) must run with identical room flags, temperature `0` examiner/judge settings, and pinned upstream commit `35c6a95dfb0070341b148498d590b589e0f0ce55`.
3. **Custom Adapter Format & Restore Layout (`duplex_v2/sft_lora.py:58-74`, `duplex_v2/adapter_milestone.py:84-128`, `duplex_v2/bf16_delta.py:51-54`):**
   - `adapter_milestone.py pack` requires `promotion.json` (`automatic_gates_passed: true`), so Gate C `Safety-compare` + `promotion_readback.py` must seal before packing the milestone bundle. *(For early GCP staging before promotion seals, `bf16_delta.py` or `export` rsync can stage `SFT-v9` and `bf16-pref-v9b` directly.)*
   - `adapter.safetensors` is **not** a stock Hugging Face PEFT adapter: it stores FP32 linear LoRAs **plus** MoE router gate LoRAs (`mlp.gate.weight`) and 2 sparse `action_delta` rows (`<|wait|>` `248077`, `<|backchannel|>` `248078`) on `embed_tokens` and `lm_head`. Serve the **restored merged BF16 export** in vLLM on GCP.
   - `bf16_delta.base_index()` requires the exact Hugging Face Hub cache path `.../models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7` (~`150 GB` free NVMe on the same filesystem for base + staged restore).

### 3.2 GCP Serving Infrastructure & Multi-User Scaling (Phase 1.5)
1. **Compute Platform — GCE / GKE GPU vs. Cloud Run GPU:**
   - **Primary-source constraint:** Google Cloud Run enforces a hard **60-minute (`3600s`) maximum timeout** on all HTTP/WebSocket connections ([Cloud Run request timeout docs](https://cloud.google.com/run/docs/configuring/request-timeout); [Cloud Run WebSockets docs](https://cloud.google.com/run/docs/triggering/websockets)) and restricts GPU shapes to NVIDIA L4 (`g2-standard-*`, 24 GB VRAM, insufficient for BF16 `Qwen3.6-35B-A3B` ~70 GB weights).
   - **Recommended GCP shape:** Provision **GCE (or GKE Standard GPU node pool)** in `europe-west2` (London, ~8–15 ms UK RTT) or `europe-west4` (Netherlands):
     - **`a3-highgpu-2g` (2$\times$ H100 80 GB)** or **`a2-ultragpu-2g` (2$\times$ A100 80 GB)** (+ optional `g2-standard-8` L4 for isolated `C-speech` / `Nemotron` ASR, or colocate `C-speech` + `Nemotron` alongside `S1` using bounded `--gpu-memory-utilization`).
     - Terminate TLS with **Caddy / Envoy** directly on the VM (`--allowed-origin https://<domain>`) or set GCP External Application Load Balancer backend service `timeoutSec = 86400` (default backend idle timeout is `30s`, [Cloud Load Balancing WebSocket docs](https://cloud.google.com/load-balancing/docs/https#websocket_support)).
2. **Daemon Lifetime, Auth & ASR Concurrency (`duplex_v2/room_services.py:15`, `duplex_v2/live.py:255, 1580`, `duplex_v2/stream_asr.py:32, 139-144, 161`):**
   - Lift `MAX_ROOM_MINUTES = 60` (`room_services.py:15`) via an explicit `--daemon` mode in `live.py` with systemd/supervisor restart on backend health check recovery instead of exiting after `missed == 2` (`live.py:1580`).
   - Gate external access behind **Cloud Identity-Aware Proxy (IAP)** or signed short-lived room tokens before binding publicly (`live.py:257`).
   - `stream_asr.py:161, 179, 230` serializes turns on a single global `asyncio.Lock()` and re-runs `resample_poly` over the full turn buffer per frame (`stream_asr.py:139-144`). Convert resampling to stateful streaming (`scipy.signal.upfirdn` / `torchaudio` streaming resampler) and run one ASR worker replica per active room (or per-connection model/state isolation) before multi-user traffic.
3. **WAN Audio Transport — Raw Float32 PCM over TCP WS vs. WebRTC/Opus (`serving/hybrid/worklet.js:40`, `duplex_v2/speech.py:285`, `duplex_v2/live.html:164`, `duplex_v2/playout.mjs:22`):**
   - Current wire format streams uncompressed `24 kHz float32` in both directions (`~768 kbps` up + `~770 kbps` down = **`1.54 Mbps`** over TCP), drops the mic if `ws.bufferedAmount > 131072` (`1.36s` TCP retransmit stall), and schedules playout with a fixed `40 ms` lead (`leadSamples: 960`).
   - Production voice stacks (e.g., [Kyutai Unmute](https://github.com/kyutai-labs/unmute), LiveKit Agents) terminate **WebRTC + Opus (`24–48 kbps`)** at an edge media gateway (`aiortc` / LiveKit) to gain UDP packet-loss concealment, adaptive jitter buffering, and stronger browser acoustic echo cancellation, bridging internally over loopback PCM to `live.py`.

### 3.3 Conversational Latency & Naturalness Upgrades (Closing the GPT-Live / TML Gap)
1. **First-Clause Streaming Synthesis & `--model-turns`-Compatible Prevoicing (`duplex_v2/speech.py:12, 20-32`, `duplex_v2/live.py:251-254, 495-498, 926, 980`):**
   - `split_complete_sentences` requires `[.!?]` followed by whitespace, delaying TTS on single-sentence replies until `[DONE]` (`+180–300 ms`). Splitting the *first* synthesis chunk at a clause boundary (`[,;:]\s` after $\ge 8$ words) and flushing immediately on terminal punctuation cuts TTFA from `~540 ms` toward **`320–380 ms`**.
   - Note that `ROADMAP.md` previously listed combining `--partial-endpoint --prevoice` with live serving, which `live.py:251-254` rightly rejects in `--model-turns` mode because legacy `--partial-endpoint` overrides `<|wait|>`/`<|backchannel|>` and legacy `draft_partial` calls un-tagged `foreground_stream`. Instead, add **speculative TTS prevoicing inside `--model-turns`** (`quiet == 2` = `160 ms`) using `foreground_turn_stream`, and add a **mid-hold pause re-probe at `960 ms`** so `<|wait|>` at `240 ms` does not wait `2.48s` until `MAX_HOLD_MS = 2720 ms` (`live.py:980`).
2. **Duck-Before-Kill Backchannel Protection (`serving/hybrid/worklet.js:23-25`, `serving/hybrid/playout.js:14-42, 62-88`, `duplex_v2/live.html:71-76, 169-172`):**
   - Currently, `20 ms` of energy $\ge -34.9\text{ dBFS}$ immediately fires `stopSpeech()` + `playback_cutoff`.
   - **Budget-verified design (`< 250 ms` Gate C / physical room budget):** At `20 ms` (`voiced_onset`), attenuate `segment.gain` to `0.15` (`-16.5 dB`) over `15 ms` (`player.duck()`) while buffering mic frames locally. Require **`140 ms` sustained speech confirmation** ($\ge 8$ of `14` windows voiced) before committing `startCapture()` + `interrupt()` (`20 + 140 + 8\text{ ms fade} \approx \mathbf{168\text{ ms}} < 250\text{ ms}$). Brief coughs, taps, and soft `"mm"` backchannels smoothly unduck in `60 ms` without killing assistant speech or truncating `dialogue_history`.
3. **Unthrottled `S2` Reasoning & Multi-Turn History Integrity (`duplex_v2/launch.py:407`, `duplex_v2/providers.py:255`, `duplex_v2/live.py:949-951`):**
   - Raise `C-worker` (`S2`) `--max-model-len` from `4096` to `16384` in `launch.py:407` before raising `reasoning_budget` from `1024` to `2048–4096` (`providers.py:255`), preventing HTTP 400 context overflows.
   - Preserve the user's spoken request in `dialogue_history` when `S1` emits a tool call (`live.py:950`, paired with its spoken bridge) so user constraints survive into subsequent turns and `assistant` messages never appear back-to-back in `turn_request`.

### 3.4 Phase 2 — Online Multi-Turn Duplex RL on GCP (`verl` + FSDP2 + Colocated vLLM)
- **Why Online Multi-Turn RL Matters:** Phase 1 offline GRPO (`recovery_train.py`) optimized single-step completions from frozen `SFT-v9` prefixes (`652` mixed-reward groups). It cannot experience the downstream consequences of its own spoken bridge length, clarification phrasing, or `<|backchannel|>` timing across turns `2..6`.
- **Primary-Source Stack (`verl` v0.5+ HybridEngine, [verl FSDP2 & LoRA docs](https://verl.readthedocs.io/)):**
  - `Qwen3.6-35B-A3B` (`Qwen3_5MoeForCausalLM`) is supported via `actor_rollout_ref.actor.strategy=fsdp2`, `rollout.name=vllm`, `rollout.mode=colocated`, and `multi_turn.enable=True` on **`1\times$ `a3-highgpu-8g` (8$\times$ H100-80GB)** (or `a3-highgpu-4g` 4$\times$ H100-80GB).
  - **Three mandatory adaptations for our architecture:**
    1. Cap rollout `gpu_memory_utilization = 0.55` so vLLM KV-cache sleep/offload leaves headroom for FSDP2 MoE backward activation spikes.
    2. Sync **custom adapter components** (`mlp.gate` router LoRAs + sparse `action_delta` rows `[248077, 248078]` on `embed_tokens`/`lm_head`, `duplex_v2/sft_lora.py:58-74`) into vLLM weights before every rollout step—standard PEFT `all-linear` sync leaves `<|wait|>` and `<|backchannel|>` frozen.
    3. Drive rollouts with an **adversarial multi-turn duplex user simulator** (mid-sentence `400–2200 ms` hesitations, overlapping barge-in pivots, hedged vs. explicit cancellations, 2-hop context updates, and `S2` receipt arrivals) scored by composite trajectory reward (turn-taking precision + zero pre-receipt claims + task completion + token brevity + KL anchor `0.04` to `bf16-pref-v9b`).

---

## 4. Recommended Execution Plan (Checkable Sequence)

1. **Step 1 — Seal Gate C Automated Promotion (`Safety-compare` + `promotion_readback.py`):**
   - Run `Full-Duplex-Bench v2` (`35c6a95dfb0070341b148498d590b589e0f0ce55`) `Safety` split (`50` tasks $\times$ `fast` and `slow`) on both `SFT-v9` (`9fec4357...`) and `bf16-pref-v9b` (`f15401c5...`) using `duplex_v2/safety_batches.py` (`--room-minutes 40` on Isambard 60-min rooms, or `--local-services --room-minutes 60` on GCP).
   - Run `Safety-compare` (`launch.py`) and `promotion_readback.py` (with `--arithmetic`, `--clarification`, `--context` — **not** `--deployed-text`).
   - *Done when:* `promotion.json` records `automatic_gates_passed: true` across all 7 checks.
2. **Step 2 — Pack Milestone, Verify Off-Cluster Restore & Stand Up Always-On GCP Endpoint:**
   - Run `python -m duplex_v2.adapter_milestone pack` on Isambard, relay to `gs://aurium-duplex-live-20261024-milestones` via `gcs_milestone.py`, and run `adapter_milestone restore` onto a GCP GPU VM (`europe-west2` `a3-highgpu-2g` or `a2-ultragpu-2g`) against HF cache snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.
   - Launch persistent services + `Mac-switch --local-services --gemini-api-key-env GEMINI_API_KEY --allowed-origin https://<domain>` behind Caddy/Envoy TLS + IAP.
   - *Done when:* `restore.json` confirms `bit_exact: true` and muted Chrome gate passes against the GCP endpoint.
3. **Step 3 — Phase 1.5 Live-Room Upgrades & 50-Trial Physical Acoustic Acceptance:**
   - Land first-clause TTS streaming, `140 ms` duck-before-kill backchannel protection, `960 ms` mid-hold re-probe, `16384`-context `S2` reasoning (`2048–4096` budget), and WebRTC/Opus WAN ingress.
   - Execute the 50-trial physical Mac acoustic room script (`duplex_v2/ROOM-TRIALS.md`) and score via `Live-room-score`.
   - *Done when:* `Live-room-score` passes (`ordinary/clarification acoustic p95 < 500 ms`, `barge cutoff p95 < 250 ms`, single continuous session with bidirectional Qwen $\leftrightarrow$ Gemini switching).
4. **Step 4 — Phase 2 Online Multi-Turn Duplex RL & `S2` Upgrade on GCP:**
   - Drop `Qwen4-35B-A3B` into the decoupled `C-worker` (`S2`) lane (`0` `S1` retraining needed) and run multi-turn online GRPO initialized from `bf16-pref-v9b` on GCP H100s (`verl` FSDP2 + colocated vLLM with custom `action_delta`/router sync).
   - *Done when:* Online-RL candidate beats `bf16-pref-v9b` on multi-turn interruption recovery and `Full-Duplex-Bench v2` without regressing any Gate C floor.
