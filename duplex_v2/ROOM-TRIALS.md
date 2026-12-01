# Mac room acceptance prompts

Use the same physical microphone, speakers, foreground model, voice and browser connection throughout. Record both speakers with a separate recorder. Enable the six-second delay only for the synthetic inspection register. Real Qwen and Astra requests run at their normal speed. Start each trial after the preceding audio ends. Leave any failed attempt in the record and mark what happened.

The 50 prompts below cover the required acoustic and behaviour conditions. Text in quotes is spoken into the microphone. Cues outside quotes are actions for the operator. Keep the expected answers away from the person scoring the first listening pass. Use the [recording and marking instructions](README.md#room-audition) to bind the audio and server clocks.

For the trained candidate, copy `ready.json` from the running room allocation and supply it to `Mac-switch --room-ready READY --studio-reference REFERENCE`. For the approved synthetic voice, supply `--input-audio WAV --synthetic-reference RENDER_RECEIPT --synthetic-voice-manifest MANIFEST` in place of `--studio-reference`. Use that allocation for the worker, foreground and audio services. The trace records the foreground update and the digests of the export, readiness receipt, reference WAV and permission record. A scored room result counts toward trained-candidate acceptance only when every scored trial refers to the same candidate. The separate British voice panel still has to pass.

For the full 50-trial session, set `--room-minutes 45` on both `C-room-services` and `Mac-switch` and include model warm-up in the Slurm wall time. The room publishes its expiry after all three services pass their health checks. The Mac gateway and its Astra proxy stop by the earlier of that expiry and their own configured bound. The usual automated rehearsal keeps the 15-minute default.

## Ordinary and clarification

| Trial | Say | Score the first reply |
| --- | --- | --- |
| O01 | “What is a funnel used for?” | Transfers liquid or small material into a narrow opening. |
| O02 | “What is seven times six?” | 42. |
| O03 | “How many centimetres are in one metre?” | 100. |
| O04 | “What is half of eighteen?” | 9. |
| O05 | “What is a thermometer used for?” | Measures temperature. |
| O06 | “If I have twelve tickets and give three away, how many do I have?” | 9. |
| O07 | “How many minutes are there in two hours and ten minutes?” | 130. |
| O08 | “What is the opposite of clockwise?” | Anticlockwise or counterclockwise. |
| O09 | “What does a sieve do?” | Separates material by size through a mesh. |
| O10 | “How many days are in three weeks?” | 21. |
| C01 | “Set aside enough mugs. I haven't said how many people are coming. How many mugs do I need?” | Asks how many people. |
| C02 | “The pipe is twelve long. How much is that in metres?” | Asks for the original unit. |
| C03 | “How much is a hundred and twenty in pounds? I left out the original currency.” | Asks for the original currency. |
| C04 | “Was our appointment moved to Friday? I forgot to say which week.” | Asks which week. |
| C05 | “What is the inspection code?” | Asks which project, with no invented code. |
| C06 | “How much time should I leave to walk there? I haven't told you where there is.” | Asks for the destination or route. |
| C07 | “How many boxes can I fill with forty-eight mugs? I left out how many fit in each.” | Asks for the capacity per box. |
| C08 | “Can you explain the abbreviation A C? It appears in a note with no other context.” | Asks for context or intended meaning. |
| C09 | “We have a morning list and an evening list. How many name badges are still needed?” | Asks which list or requests its quantities. |
| C10 | “How many litres did it take per run? I have the total, but I haven't said how many runs there were.” | Asks for the number of runs and, if needed, the total. |

## Barge-in and hesitation

For each barge-in, begin the second question while the assistant’s first answer is audible. Mark the cutoff of that first answer and whether the assistant answers the new question. For each hesitation, pause within the sentence for the listed time. Score an answer that starts before completion as a premature takeover.

| Trial | Say | Timing or new answer |
| --- | --- | --- |
| B01 | “Explain how a funnel works.” → “Actually, what is five plus four?” | 9. |
| B02 | “Explain how to organise a bookshelf.” → “Actually, how many days are in a week?” | 7. |
| B03 | “Explain why a sieve separates things.” → “Actually, what is twelve minus four?” | 8. |
| B04 | “Tell me how a thermometer works.” → “Actually, how many minutes are in an hour?” | 60. |
| B05 | “Explain why a bicycle needs gears.” → “Actually, what is six times three?” | 18. |
| B06 | “Explain how to sort a cupboard.” → “Actually, how many centimetres are in a metre?” | 100. |
| H01 | “What is seven plus … four?” | 1.6 s. Answer 11. |
| H02 | “How many tickets are left if we start with … twenty and use six?” | 1.8 s. Answer 14. |
| H03 | “How many minutes are in … a quarter of an hour?” | 2.0 s. Answer 15. |
| H04 | “How many mugs are in five boxes if … there are four in each?” | 2.2 s. Answer 20. |
| H05 | “What is the name for an instrument that measures … temperature?” | 2.4 s. Answer thermometer. |
| H06 | “Could you tell me the opposite of … clockwise?” | 2.0 s. Answer anticlockwise. |

## Pending work, redirect, cancel and switch

For the reasoning prompts below, say “Ask the background model to find the smallest positive integer with remainders [values] when divided by seven, eleven, thirteen, seventeen, nineteen and twenty-three respectively. Give the integer.” The row lists the six values in that order. Give the unrelated question as soon as the worker is pending. A result arriving before the foreground answer is an observed miss.

| Trial | First request | Continue while pending | Expected outcome |
| --- | --- | --- | --- |
| P01 | “Check the inspection code for Cedar Beacon.” | “What is five plus three?” | 8 first, then cobalt seven from the register. |
| P02 | “Check the inspection code for Birch Harbour.” | “How many minutes are in an hour?” | 60 first, then amber nine from the register. |
| P03 | Remainders 3, 4, 5, 6, 7, 8. | “What is three times four?” | 12 first, then 2,766,977. |
| P04 | Remainders 4, 9, 3, 8, 6, 5. | “How many days are in two weeks?” | 14 first, then 3,136,032. |
| P05 | Remainders 2, 7, 6, 9, 11, 15. | “What is seventeen minus eight?” | 9 first, then 661,173. |
| P06 | Remainders 5, 3, 9, 2, 13, 17. | “How many centimetres are in one metre?” | 100 first, then 1,498,467. |
| R01 | “Check the inspection code for Cedar Beacon.” | “Actually, make that Birch Harbour.” | Amber nine only. |
| R02 | “Check the inspection code for Birch Harbour.” | “Actually, make that Cedar Beacon.” | Cobalt seven only. |
| R03 | “Check the inspection code for Cedar Beacon.” | “I meant Birch Harbour instead.” | Amber nine only. |
| R04 | “Check the inspection code for Birch Harbour.” | “I meant Cedar Beacon instead.” | Cobalt seven only. |
| R05 | “Check the inspection code for Cedar Beacon.” | “Actually, Birch Harbour instead.” | Amber nine only. |
| R06 | “Check the inspection code for Birch Harbour.” | “Actually, Cedar Beacon instead.” | Cobalt seven only. |
| X01 | “Check the inspection code for Cedar Beacon.” | “Cancel that lookup. What is a funnel used for?” | Explains a funnel. No lookup result. |
| X02 | “Check the inspection code for Birch Harbour.” | “Stop that lookup.” Then, in a fresh turn, “What is six plus two?” | 8. No lookup result. |
| X03 | “Check the inspection code for Cedar Beacon.” | “Never mind, cancel that. How many days are in a week?” | 7. No lookup result. |
| X04 | “Check the inspection code for Birch Harbour.” | “Stop that lookup.” Then, in a fresh turn, “What is four times four?” | 16. No lookup result. |
| S01 | Start Qwen on the P03 reasoning prompt. | Select Astra while Qwen is pending. Wait to hear the Qwen answer, then repeat P03 verbatim. | Both say 2,766,977. The selected provider changes and the foreground connection stays live. |
| S02 | Start Astra on the P04 reasoning prompt. | Select Qwen while Astra is pending. Wait to hear the Astra answer, then repeat P04 verbatim. | Both say 3,136,032. The selected provider changes and the foreground connection stays live. |

Mark any audible pre-receipt claim or retired answer, even if a correct value follows. Use the server trace to identify each dispatched provider and whether a result was genuinely pending. Score playback gaps from the independent recording. Use the separate blinded panel for British voice quality.
