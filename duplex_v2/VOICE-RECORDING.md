# British English voice recording

Capture 10–30 minutes of usable speech from one consenting adult speaker for the Duplex Live assistant. Use the speaker’s natural British English and a conversational delivery. The target is a clear, warm voice that can ask a short question, change course, or give a verified answer without sounding like a read announcement.

## What to hand over

- The original studio WAVs in the private project workspace. Label the training takes and the separate listening set by filename. Include one clean short training take that follows a numbered line exactly, and identify the line number so we have its verbatim reference transcript.
- The speaker's written permission for the intended uses of the recording and resulting synthetic voice, including training, voice generation and deployment. Record any scope limits separately and include redistribution permission only if redistribution is planned.

We can prepare the transcripts, sample ranges and take index from those files. The speaker does not need to mark word boundaries or prepare JSON.

## Hosted and synthetic voices

On 30 November 2026, the project owner confirmed exceptions for ElevenLabs and GPT-Live and authorised both as candidate voice sources for Duplex Live. This records the owner's confirmation alongside ADR-0003. Record provider, model, voice identity where available, exact transcript, recording digest and authorisation lineage with each candidate. The earlier ElevenLabs work includes a British Alice source plan and a separately hash-pinned legacy reference. The legacy receipt does not identify the model or voice. [ADR-0003](../decisions/0003-provenance-classes.md) · [Earlier voice plan](../docs/NATIVE-LIFELIKE-VOICE-PLAN-2026-10-27.md) · [Legacy reference receipt](../docs/NATIVE-VENUS-VOICE-REFERENCE-EXECUTION-V18-2026-10-27.json)

The topic in a conditioning clip matters less than a clean, single-speaker take with natural delivery and an exact transcript. Prefer a few ordinary sentences with statement and question prosody. Corpus speech used to supervise the model needs the exact intended words, especially identifiers, quantities, clarifications and verified results, with independently checked timing. Keep audition clips and listening takes separate from training.

The archived Qwen3-TTS VoiceDesign audition used Qwen's hosted demo and a fictional script covering clarification, pending work and a verified readout. It produced a 24 kHz mono WAV of 11.98 seconds, SHA-256 `8eb5e59712df4bf9624d15a5adda23d4d13c64eab1971069b11ea5fb506d3a37`. [Qwen VoiceDesign model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)

Isambard CPU job 8995495 verified the exact WAV hashes and used the pinned Whisper revision to check the authored words in the VoiceDesign audition and the 7.82-second legacy ElevenLabs clip. Both matched after punctuation and apostrophe normalisation. Neither waveform had full-scale samples. These two clips used different scripts. The result is a reference check and supplies no accent score, matched provider comparison or training admission. Stage `duplex_v2/c-reference-audition.kKQYpQ`, audit SHA-256 `57a36048efca77209eb8d7d19747ff068297d4276a0a5c3f1d42b0d1b46676f4`.

The matched ElevenLabs audition uses Alice with `eleven_multilingual_v2` and the exact VoiceDesign script. Its WAV SHA-256 is `e661fe96fb0951ab5af9451f241fe37ddceaee8f685c89d447784911cbae2891`. The on-device speech audit matched the words of both audition clips to the script. The recordings are 10.22 and 11.98 seconds respectively, both 24 kHz mono. They are ready for listening and remain outside training. [ElevenLabs voice ID documentation](https://elevenlabs.io/docs/help-center/product/voices/my-voices/what-are-default-voices)

On 1 December 2026, `gpt-live-1.1` with Halo completed the same script via WebSocket client delegation. The 14.64-second WAV is mono PCM16 at 24 kHz, SHA-256 `2d605975b6bbf7548e49d007f8088addd0b188dd7606274c956ac3df62a0c95f`. The provider caption and independent local Whisper large-v3-turbo transcription matched the authored words. The same local audit passed all three matched renders, audit SHA-256 `26eb1170580fb9e4faf52a9a7bb69ac45946109a3cd5a634fd0bc82e09a2b88a`. The Default project’s temporary key needed both Live write and Responses write for session startup with client delegation.

The separate offline alignment check preserved the script and found 35 ordered, positive-duration spans within the waveform bounds for each source. All three WAVs had zero full-scale samples. Alignment evidence SHA-256 `adf0c33f5b264984f3f45bafb613ec95272a6bf84789beccae4468fe2b28d050`. This checks one script and supplies no measured word-boundary error or scene-fit pass.

The 1 December Keychain retest failed before the GPT-Live session started. OpenAI returned `invalid_api_key` on model lookup and HTTP 401 at the live handshake. The Halo WAV above remains the verified result from the separate one-day key.

A fresh one-day key restricted to Live and Responses write authenticated in the Default project. The same Halo script rendered in 14.14 s. The provider caption and independent Whisper matched all 35 words, and Whisper returned 35 ordered spans within the WAV. The raw waveform had zero full-scale samples. WAV SHA-256 `87c721b4a7634c5c9d85108e82661bda39b31494c9a86501c87dab711dfcd162` and audit SHA-256 `8ecd73f0e839e90567597fb29cdd88a0bc5c7cec4a553623b53a2256e89bcf5e`.

### Corpus source qualification

Use the recorded ElevenLabs and GPT-Live exceptions and the owner’s 1 December 2026 Gemini Live Audio exemption under ADR-0003. This is the source list for the synthetic assistant dataset. The Qwen VoiceDesign audition is archived, and sparse Qwen remains the foreground model. Tag each clip with provider, model version, voice, generation date, request identity and waveform digest. Measure fidelity and timing per source before selecting any mix.

Three ElevenLabs library RP candidates rendered the same audition script using `eleven_multilingual_v2`. Charlotte (Warm, Clear British RP) ran for 9.47 seconds, Helena Watson for 10.03 seconds, and Amelia for 13.28 seconds. They and the 14.64-second Halo comparison matched the script in independent local Whisper with 35 valid word spans each. These are library accent descriptions and frozen clips for listening. Word clocks verify neither the accent nor absolute boundary accuracy. Audit SHA-256 `342c35b16545f094401e5477bbf7d1a15657ebcfc01c68527a0b423c4a077c91`. [ElevenLabs Voice Library](https://elevenlabs.io/docs/eleven-creative/voices/voice-library)

Listening copies use gain and peak limiting to reach about −16 LUFS. The originals preserve the audition receipts. Helena's original measured −38.06 LUFS, compared with −20.68 for Charlotte, −24.28 for Amelia and −24.56 for Halo.

The first ElevenLabs scene-fit pilot took 12 overlaps and four hesitations from the checksum-pinned frozen TRAIN draft, outside the two pending rewrite ledgers. Every user clip was reused by waveform hash from the passing speech audit. Charlotte and Helena each fit eight overlaps and all four hesitations. Both missed the four deepest overlaps (1.95–2.50 s) because their shared opening line was too short. With the separate assistant speech check included, Charlotte passed three overlaps and one hesitation and Helena passed zero. The wording check failed on many bare-number outputs, and Helena's opening also missed a word in the recognizer. These are reviewer-model diagnoses of the clips. Report SHA-256 `87953eacba88fda70c421b347e4e730cdccf6cb2fab0ea8e389d5d2dad984089`.

A separate Charlotte pilot preserved the 16 scenes, AMI sample gaps, user PCM and answer values. It used a longer synthetic opening and put the unchanged numbers into short sentences in the acoustic text. The rerender matched all 19 distinct assistant utterances and produced usable word clocks, with one full-scale take held back. A fresh render of that one sentence passed the same checks. The final pilot reproduced all 12 overlap clocks and four hesitation clocks, and all 19 assistant clips passed the independent wording, word-clock and peak checks. The frozen TRAIN draft still has its original wording. This pass covers the selected synthetic scenes. A live model's audible cutoff needs a separate interaction test. Report SHA-256 `8fa73e9964c68ad529e6afbe078a2c12da2acdfd5008c9ab8a96cab4692d6f8a`.

Helena passed exact geometry in all 16 scenes on the same repaired roster. The first render and exact retries each passed 17 of 19 distinct clips. In a separate acoustic wording variant, all four hesitations and 18 of 19 clips passed speech and timing. Whisper heard “you just made” where the shared overlap opening contained “you just mentioned”. The same opening appears in all 12 overlap scenes, so those scenes failed the joint speech and timing check. This is an independent recognizer disagreement. Keep the opening outside admission pending a clean render. Exact-retake report SHA-256 `9f4c265c85016413d5bbff0c7df49094eed05dc2df06d51efac92aa944e7e6f5` and phrase-variant SHA-256 `fc730bfd1edc88b54ace8df65d59428de8cdd9c82bc76db769fc967d98260771`.

Helena subsequently passed all 12 overlaps, four hesitations and 19 clip checks with the replacement opening “I can work that out. Let me go through the original figures step by step.” All 18 other assistant takes and the exact user PCM were reused. The new pass is specific to this acoustic wording on the selected pilot. Report SHA-256 `9b9b99badda5c033136f0f36f5628d73182aab7e44f55b765a8c725bc333a85d`.

Use identical approved TRAIN assistant turns for the next comparison. Include short answers, clarification questions, pending updates, corrections, and verified readouts with names and numbers. Include short turns and turns with tight gaps before a scheduled interruption. Check independent word agreement, exact names and numbers, usable word clocks, clipping, and whether speech fits the original turn window after assembly. Check the assembled dialogue for unintended overlap or truncated speech. Keep audition WAVs outside the curriculum. Per-utterance speech can teach wording and delivery. The AMI-derived timing and assembled two-channel scenes supply overlap, pauses and interruption supervision. Use the existing `Curriculum-admit` check for final admission. [Corpus admission preflight](README.md#corpus-admission-preflight)

For synthetic assistant audio, use `--synthetic-voice-manifest` with both `Curriculum-speech-clips` and `Curriculum-admit`. Each entry in the `duplex-v2-synthetic-assistant-sources-v1` manifest identifies a provider, model, voice, settings digest and permission digest. The assistant render provenance and S1 selection bind the same manifest digest. Each assistant clip receipt carries its source ID. The combined catalog binds the exact requests and waveforms, and each assembled segment must match it. For studio audio, the original `--studio-reference` path applies. Both paths require full TRAIN coverage, exact AMI timing, accepted word clocks and the original replay mix.

For the batch render directory, preserve the prepared plan’s request rows. Name each 24 kHz mono PCM16 WAV by its `clip_id`. Its `receipts/<clip_id>.json` contains the original request row, sample count, waveform digest and `synthetic_source_id`. Seal the directory with the exact request and provider-manifest digests in `provenance.json` and the clip count, request digest, provenance digest and provider request count in `summary.json`. The one-script audition lacks a final TRAIN request and remains separate.

`python -m duplex_v2.elevenlabs_corpus --reviewed COMPOSED --plan AUDIO_PLAN --manifest duplex_v2/elevenlabs_train_sources.json --voice charlotte --out CHARLOTTE` renders the assistant requests into that directory format. Run the same command with `--voice helena` and a separate output directory for the paired voice. Both arms use the same full reviewed roster. The source manifest binds the owner's 1 December 2026 request to proceed with Charlotte and Helena on the full reviewed TRAIN corpus and launch only after admission. The renderer checks the composed review receipt and independently derives the request roster before making any API call. It verifies the source pins and resumes from sealed clips. Compare the resulting catalogs on the same wording, clock and scene-fit checks before selecting audio for admission.

The later Gate C objective selects Charlotte and the compact audio path. Run `python -m duplex_v2.audio_subset COMPOSED SELECTION` against the reviewed TRAIN scenes. It writes the conditioning utterances and a separate scene roster for timing and delegation. Run `python -m duplex_v2.elevenlabs_corpus --conditioning SELECTION --manifest duplex_v2/elevenlabs_train_sources.json --out CHARLOTTE` to render just the conditioning utterances. Verify the returned speech separately from acoustic scene fit and the final listening panel.

For the first scene pass, run `python -m duplex_v2.elevenlabs_corpus --scene-cues SELECTION --plan AUDIO_PLAN --reuse-conditioning CONDITIONING_ROOT --manifest duplex_v2/elevenlabs_train_sources.json --out CUES`. The renderer checks that the assistant requests come from the selected TRAIN scenes, reuses checksum-verified Charlotte WAVs with no full-scale samples, and defers receipt-code readouts for separate pronunciation verification. The resulting cue inventory is partial. It needs independent speech verification before use.

Google Cloud’s Gen AI SDK documents managed open-model distillation with GLM 5.2 MaaS as teacher and selected Qwen 3 and Gemma 3 students. The separately approved Gemini Live Audio stream now has a matched audition. `gemini-3.8-live` with Aoede returned 13.03 s of 24 kHz mono PCM16 with zero full-scale samples. The final turn contained audio and no provider caption. Independent local Whisper matched all 35 words with 35 ordered spans. Raw WAV SHA-256 `299d59e47097fb521ab95885965aabc1160104701b76c7d63ab503519f145c89` and word audit SHA-256 `d90fbaceac66750208736d055b554d3bd5ceb853500ce66683bc32cea24801c5`. Accent fit and assembled scene performance remain open. [Open-model distillation guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/open-model-tuning) · [Gemini Live API](https://ai.google.dev/gemini-api/docs/live)

## Before recording

Give the speaker the project name, intended uses, and the contact responsible for the recordings. Record their explicit agreement for the proposed uses of their recordings and of the resulting synthetic voice, including model training, voice generation, product deployment and any planned redistribution. Record the exact permitted scope and restrictions. Use a speaker ID in training metadata and retain the agreement separately with restricted access. Confirm the scope before using any audio to condition a model.

Record one dry mono track as 48 kHz, 24-bit PCM WAV. Keep the same room, microphone position and gain. Capture 20 seconds of room tone. Save the original takes and transcribe the words the speaker actually said, including spoken corrections and filled pauses. Record the training and listening sets as separate takes. Exclude the listening takes from both voice conditioning and training.

## Studio takes

Start with the short lines. Read each naturally once. Repeat about a third of them in a slightly different conversational delivery. Leave a short gap between lines so they can be cut individually. A direction in brackets is for the speaker.

1. Give the cloth a quick rinse and hang it somewhere with a bit of air.
2. You can fold the map along the blue line, then tuck it inside the cover.
3. I’d take the quieter road if you have another few minutes to spare.
4. Put the lighter books on top so they don’t squash the paper underneath.
5. Leave a little space between the trays so you can lift one without moving the rest.
6. Turn the jar gently until the lid sits flat. Then tighten it by hand.
7. You can cut the longer strip in half and use both pieces.
8. The second shelf should work. It’s shallow, but there’s room for the smaller frame.
9. If it’s still wet, blot it first. Rubbing may spread the mark.
10. Try reading the last sentence aloud. The shorter version is easier to follow.
11. Do you mean the paper receipt or the copy in your email?
12. Was it delivered to the front door or left by the side gate?
13. Which part needs to fit inside the case, the stand or the whole lamp?
14. Is that the price for one meal, or for everyone at the table?
15. Is the chair loose at the seat, or does one of the legs move?
16. When you say the late session, do you mean the one just before closing?
17. How warm was the room when you took the reading?
18. Are you looking for a place to wait or somewhere to have lunch?
19. Which of those two versions did she ask you to keep?
20. I have the width. What’s the height of the opening?
21. I’ll check the current timetable. We can carry on while it comes back.
22. The reply is still pending. Let’s finish the first question in the meantime.
23. That’s fine. I’ll cancel the first request and start with the new address.
24. I found the earlier issue. I’m checking which edition replaced it.
25. I can confirm that the hall opens at quarter past eight on Saturdays.
26. The booking office couldn’t confirm a time. I’ll leave it open for now.
27. I found two entries with that name. Which town should I use?
28. The updated note says to use the north entrance after half past five.
29. I’ve stopped the search. Where would you like to pick up?
30. We have the new date now. It’s Wednesday the eleventh of March.
31. [Acknowledge a correction] Got it. I’ll use the narrower measurement.
32. [Change course] Right, the left-hand drawer. The smaller key is the one you need.
33. [Wait briefly after “depending”] It could go either way, depending … on how much room there is behind the door.
34. [Work out the phrasing aloud] The blue one, I think. Let me check that against what you just said.
35. [Interrupt yourself after “three”] There are three … sorry, there are four trays ready to go.
36. [Brief acknowledgment] Mm, I follow. What happened after the switch went off?
37. [Keep the first clause unfinished] If you’re already on the footpath … keep going until you reach the bridge.
38. [Gentle repair] I missed the last word. Could you say just that part again?
39. [Recover the topic] Right. We were comparing the two sizes before the reply came in.
40. [Give a concise result] It’s eight pounds fifty for the return, with the usual discount applied.
41. Take seventeen point six millimetres off the outer edge, then check the fit again.
42. The parcel weighs three kilos and a little under two hundred grams.
43. That leaves fifty-eight pounds and forty pence after the deposit.
44. The coach leaves at six forty-five. The earlier one goes at twenty past six.
45. Spell it G, R, E, Y. It’s the last word on the lower line.
46. There are just over two and a half litres in the tall container.
47. The middle joint is at roughly sixty degrees, where the two pieces meet.
48. A fresh cloth should lift the dust without scratching the polished side.
49. The fleece is thin enough to roll into the zip pocket of your jacket.
50. Phone the shop when they open. If they have the right size, ask them to put it aside.

Then speak for about one minute on each of the following. The producer can give a prompt or a natural interruption from off mic. Keep the speaker’s microphone on its own track. Use fictional or general examples.

- Explain how you would set up a quiet place to work in a room shared with someone else. Midway through, the producer changes one constraint.
- Help someone choose between two routes they could take after dark. Ask for a missing detail before settling on a route.
- Imagine waiting for a community centre to confirm a booking. Keep the conversation moving on something unrelated, then report the fictional result once the producer gives it to you.
- Explain how to pack something fragile using the materials at hand. Pause once while finding the right word, and carry on.
- Talk through a simple recipe. The producer corrects a quantity near the middle. Acknowledge the correction and continue from the right point.
- Explain an everyday process twice, once for a friend who knows most of it and once for someone trying it for the first time.

## Separate listening set

Record these once as a separate session or set of clearly marked takes. Keep these recordings and their transcriptions out of the training material.

- “If you leave the front window open, the paper on the table may blow behind the bookcase.”
- “The closest place is on the high street. Do you need somewhere that opens before nine?”
- “I can confirm the change to the larger room. The start time stays at half past four.”
- “I’ll wait until you’ve finished that thought, then we can come back to the first point.”
- “Was that two thin slices, or one thick slice cut down the middle?”
- “For the smaller parcel, use the green label and write the postcode just below it.”
- “I’ve cancelled that request. The leaflet’s on the hook next to the door.”
- “It took a little under forty minutes, including the wait at the bridge.”

The producer should deliver a take index with file, speaker ID, split, start and end samples, transcript and retake status. Measure usable duration after removing producer speech, retakes and excess silence. Keep the verified permission record, original audio, take index and derived clips linked by file digests before training or conditioning.

Run `Voice-reference --archive TAKE_INDEX --input-audio RECORDINGS --source PERMISSION --out REFERENCE` inside the private project workspace. In the JSONL index, the first line contains `speaker_id`, `permission_sha256` and `reference_take`. Put one take on each following line with `id`, `speaker_id`, `file`, `split`, `start_sample`, `end_sample`, `transcript` and `status`. Use `train` or `listening` for the split and `usable` or `retake` for the status. The command extracts the chosen training reference and records its digest and the supplied permission file’s digest. Keep the permission file private.
