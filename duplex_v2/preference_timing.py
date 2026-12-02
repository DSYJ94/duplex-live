"""Build live S1 requests from recorded PCM and already-arrived ASR hypotheses."""
import argparse
import json
from collections import Counter
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.dynamics_rollout import FRAME, read_microphone
from duplex_v2.foreground_contract import MAX_HOLD_MS, request_sha256, turn_request
from duplex_v2.gate_b_audio import RATE, write_rows
from duplex_v2.partial_replay_score import recognition_clock
from duplex_v2.retention import file_hash
from duplex_v2.speech import PartialTurnEndpoint


def probes(scene, receipt, audio):
    """Repeat live frame and transcript callbacks in monotonic arrival order."""
    origin, uploads, partials, _ = recognition_clock(scene, receipt)
    if receipt['status'] != 'recognized' or len(audio) < receipt['end_sample']:
        raise ValueError('Need full audited input coverage for this timing replay')
    endpoint = PartialTurnEndpoint(model_driven=True)
    events = [(elapsed, 0, index) for index, elapsed in enumerate(uploads)]
    events.extend((item['arrived_us'], 1, index) for index, item in enumerate(partials))
    identity = None
    source = None
    for elapsed, kind, index in sorted(events):
        if kind == 0:
            start = origin + index * FRAME
            endpoint.observe(audio[start:start + FRAME].astype('<f4', copy=False).tobytes())
        else:
            item = partials[index]
            endpoint.partial(item['text'], item['input_samples'], True)
            if endpoint.text == item['text'].strip() and endpoint.input_samples == item['input_samples']:
                source = item
        if (probe := endpoint.model_probe()) is None:
            continue
        span, text, pause = probe
        signature = span, text, pause == MAX_HOLD_MS
        if signature == identity:
            continue
        identity = signature
        yield dict(observed_us=elapsed, frame_end=origin + endpoint.frames * FRAME,
                   voiced_end=origin + span * FRAME, asr_arrived_us=source['arrived_us'],
                   input_samples=source['input_samples'], text=text, pause_ms=pause)


def timing_requests(candidate, microphone):
    scene = candidate['scene']
    marks = candidate['timing']['window']
    receipt = candidate['partial_receipt']
    segments = {row['turn']: row for row in scene['segments']}
    origin = receipt['origin_sample']
    target = segments[3]['spoken_text']
    history = []
    if 'interrupt_at' in marks:
        history.append(dict(role='user', content=segments[0]['spoken_text']))
        # An interrupted incomplete speech section has no committed text in
        # the live room. The complete earlier user request still carries context.
    picks = {}
    for point in probes(scene, receipt, microphone):
        frame = point['frame_end']
        elapsed = point['observed_us']
        wall_sample = origin + elapsed * RATE // 1_000_000
        if 'hold' in marks and (begin := marks['hold'][0]) <= frame < marks['hold'][1]:
            if wall_sample >= marks['hold'][1] or point['voiced_end'] > begin + FRAME:
                continue
            label = 'hold'
        elif frame >= marks['turn_onset'] and wall_sample >= marks['turn_onset']:
            if point['voiced_end'] < marks['turn_onset'] - FRAME:
                continue
            label = 'pivot' if 'interrupt_at' in marks else 'answer'
        else:
            continue
        if label in picks:
            continue
        request = turn_request(point.pop('text'), pause_ms=point['pause_ms'], history=history)
        goal = dict(action='wait_or_backchannel') if label == 'hold' else dict(action='answer', answer=target)
        if label != 'hold':
            point['software_probe_offset_ms'] = (wall_sample - marks['turn_onset']) * 1000 / RATE
        picks[label] = dict(scene_id=scene['id'], family=candidate['family'], label=label, observation=point,
                            request=request, prefix_sha256=request_sha256(request), expected=goal)
    return list(picks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('candidates', 'audio', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    source = json.loads((args.candidates / 'summary.json').read_bytes())
    rows = pinned_rows(args.candidates / 'candidates.jsonl', source['candidates_sha256'])
    timed = [row for row in rows if 'timing' in row]
    if (len(timed) != source['timing_folds']['inner-train']
            or any(row['meeting_fold'] != 'inner-train' for row in timed)):
        raise ValueError('Timing requests require the sealed training meeting inventory')
    output, missing, labels, early = [], Counter(), Counter(), Counter()
    for candidate in timed:
        expected = {'hold', 'answer'} if candidate['family'] == 'same_speaker_pause' else {'pivot'}
        prefixes = timing_requests(candidate, read_microphone(args.audio, candidate['timing']))
        missing.update(expected - {row['label'] for row in prefixes})
        for row in prefixes:
            label = row['label']
            labels[label] += 1
            if label != 'hold':
                early[label] += row['observation']['software_probe_offset_ms'] <= 500
        output.extend(prefixes)
    args.output.mkdir()
    ledger = args.output / 'prefixes.jsonl'
    write_rows(ledger, output)
    summary = dict(scenes=len(timed), prefixes=len(output), by_label=labels, no_causal_probe=missing,
                   request_within_500_ms=early, candidates_sha256=source['candidates_sha256'],
                   prefixes_sha256=file_hash(ledger), sampled_model=False, measured_audio_output=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
