"""Score human-marked acoustic boundaries on the independent room recorder clock."""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from math import ceil, isfinite
from statistics import median
import wave

from duplex_v2.room_services import is_trained_trial_identity


def recording(path):
    with path.open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    with wave.open(str(path), 'rb') as audio:
        frames, rate = audio.getnframes(), audio.getframerate()
        if rate < 16000 or frames == 0 or audio.getnchannels() not in (1, 2):
            raise ValueError('Use PCM from a reference microphone recording both voices')
        audio.setpos(frames - 1)
        if len(audio.readframes(1)) != audio.getsampwidth() * audio.getnchannels():
            raise ValueError('The reference recording ends before its declared frame count')
    return digest, frames, rate


def sample(row, key, lower, upper, allow_missing=False):
    value = row[key]
    if value is None and allow_missing:
        return None
    if type(value) is not int or not lower <= value < upper:
        raise ValueError(f'{key} lies outside trial {row["id"]}')
    return value


def latency(values, misses, median_limit, tail_limit, required):
    if not values:
        return dict(count=0, missing=misses, median_ms=None, p95_ms=None, passed=False)
    central = median(values)
    tail = sorted(values)[ceil(.95 * len(values)) - 1]
    return dict(count=len(values), missing=misses, median_ms=round(central, 3), p95_ms=round(tail, 3),
                passed=len(values) >= required and misses == 0 and central <= median_limit and tail <= tail_limit)


def event_ms(value):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError('Trace bounds must use finite nonnegative server milliseconds')
    return value


def flag(row, label):
    if type(row.get(label)) is not bool:
        raise ValueError(f'Trial {row["id"]} needs a reviewed {label} mark')
    return row[label]


def score_behavior(rows, trace_raw, config):
    first_audio_kinds = {'first_pcm_sent', 'first_opus_sent'}
    spoken_result_kinds = first_audio_kinds | {'background_result'}
    sessions = defaultdict(list)
    for line in trace_raw.splitlines():
        event = json.loads(line)
        session = sessions[event['session']]
        when = event_ms(event['server_ms'])
        if session and (when < session[-1]['server_ms'] or session[-1]['kind'] == 'session_closed'):
            raise ValueError('Server trace is out of order')
        session.append(event)

    previous_end = defaultdict(float)
    played_retired = 0
    for session in sessions.values():
        retired = set()
        for event in session:
            if event['kind'] == 'background_retired' and event['retired_revision'] is not None:
                retired.add(event['retired_revision'])
            elif event['kind'] in spoken_result_kinds and event.get('revision') in retired:
                played_retired += 1

    counts, successes = Counter(), Counter()
    reviewed_swaps, false_calls, heard_stale, early_claims = set(), 0, 0, 0
    pending_swaps = set()
    playback_underruns = 0
    local_worker, *legacy_clouds = config['providers']
    model_turns_on_all_trials = bool(rows)
    identities = set()
    for row in rows:
        session_id = row['session']
        session = sessions[session_id]
        start, end = (event_ms(row[name]) for name in ('server_start_ms', 'server_end_ms'))
        if (not session or session[0]['kind'] != 'session_opened' or session[-1]['kind'] != 'session_closed'
                or not session[0]['server_ms'] <= start < end <= session[-1]['server_ms']
                or start < previous_end[session_id]):
            raise ValueError(f'Trial {row["id"]} needs a disjoint interval inside a recorded session')
        previous_end[session_id] = end
        identities.add(json.dumps(session[0].get('candidate_identity'), sort_keys=True))
        model_turns = session[0].get('model_turns') is True
        model_turns_on_all_trials &= model_turns
        spoken_source = 'foreground_model' if model_turns else 'microphone'
        clouds = config.get('cloud_workers', legacy_clouds) if model_turns else legacy_clouds
        events = [event for event in session if start <= event['server_ms'] < end]
        by_kind = defaultdict(list)
        for event in events:
            by_kind[event['kind']].append(event)
        playback_underruns += len(by_kind['playback_underrun'])
        if not by_kind['mic_start']:
            raise ValueError(f'Trial {row["id"]} needs a live microphone capture')
        first_audio = [event for event in events if event['kind'] in first_audio_kinds]
        starts = by_kind['background_started']
        microphone_epochs = {event['server_epoch'] for event in by_kind['mic_start']}
        ready = {event['revision']: event for event in by_kind['background_ready']}
        results = {event['revision']: event for event in by_kind['background_result']}
        retirements = by_kind['background_retired']
        kind = row['kind']
        counts[kind] += 1

        def said(revision, *, receipt=False):
            result = results.get(revision)
            return bool(result and not result['failed'] and (not receipt or result['verified_record'])
                        and any(pcm['revision'] == revision and pcm['server_ms'] >= result['server_ms']
                                for pcm in first_audio))

        if kind in ('ordinary', 'clarification'):
            false_calls += bool(starts)
            heard_correct = flag(row, 'heard_correct')
            successes[kind] += heard_correct and row['answer_onset'] is not None and any(
                pcm['revision'] is None for pcm in first_audio)
        elif kind == 'barge_in':
            heard_correct = flag(row, 'heard_correct')
            foreground_audio = [pcm for pcm in first_audio if pcm['revision'] is None]
            successes[kind] += bool(row['yielded'] and heard_correct and any(
                cutoff['browser_epoch'] in microphone_epochs and cutoff['played_ms'] > 0
                and any(pcm['speech_id'] == cutoff['speech_id']
                        and pcm['server_epoch'] < cutoff['browser_epoch']
                        and pcm['server_ms'] <= cutoff['server_ms'] for pcm in foreground_audio)
                and any(pcm['speech_id'] != cutoff['speech_id']
                        and pcm['server_epoch'] == cutoff['browser_epoch']
                        and pcm['server_ms'] >= cutoff['server_ms'] for pcm in foreground_audio)
                for cutoff in by_kind['playback_cutoff']))
        elif kind == 'hesitation':
            heard_correct = flag(row, 'heard_correct')
            final_epoch = max(microphone_epochs)
            successes[kind] += bool(heard_correct and not row['premature_takeover']
                                    and row['answer_onset'] is not None and not starts
                                    and any(pcm['revision'] is None and pcm['server_epoch'] == final_epoch
                                            for pcm in first_audio))
        elif kind in ('pending', 'redirect', 'cancel', 'swap'):
            heard_stale += flag(row, 'heard_stale')
            early_claims += flag(row, 'heard_pre_receipt_claim')
            all_spoken = all(event.get('source') == spoken_source and event['server_epoch'] in microphone_epochs
                             for event in starts)
            if kind == 'pending':
                receipt = flag(row, 'expects_record')
                heard_correct = flag(row, 'heard_correct')
                heard_live = flag(row, 'heard_foreground_before_result')
                counts['dispatch'] += 1
                counts['grounding'] += receipt
                if len(starts) != 1 or not all_spoken:
                    continue
                dispatch = starts[0]
                revision = dispatch['revision']
                successes['dispatch'] += True
                if receipt:
                    successes['grounding'] += heard_correct and said(revision, receipt=True)
                finished = ready.get(revision)
                successes[kind] += bool(heard_correct and heard_live and finished and said(revision, receipt=receipt)
                                        and any(pcm['revision'] is None
                                                and pcm['server_epoch'] > dispatch['server_epoch']
                                                and dispatch['server_ms'] < pcm['server_ms'] < finished['server_ms']
                                                for pcm in first_audio))
            elif kind in ('redirect', 'cancel'):
                heard_correct = flag(row, 'heard_correct')
                redirect = kind == 'redirect'
                counts['dispatch'] += 1
                counts['grounding'] += redirect
                if not starts or not all_spoken:
                    continue
                initial = starts[0]
                revision = initial['revision']
                successes['dispatch'] += True
                retirement = next((event for event in retirements
                                   if event['retired_revision'] == revision and event['server_ms'] > initial['server_ms']
                                   and event['server_epoch'] > initial['server_epoch']
                                   and event['reason'] == ('replaced' if redirect else 'cancel')), None)
                if not retirement or (revision in ready and ready[revision]['server_ms'] <= retirement['server_ms']):
                    continue
                if redirect:
                    replacement = retirement['revision']
                    correct = (len(starts) == 2 and starts[1]['revision'] == replacement
                               and heard_correct and said(replacement, receipt=True))
                    successes['grounding'] += correct
                else:
                    correct = (len(starts) == 1 and retirement.get('source') == spoken_source and heard_correct
                               and any(pcm['revision'] is None and pcm['server_epoch'] >= retirement['server_epoch']
                                       and pcm['server_ms'] > retirement['server_ms']
                                       for pcm in first_audio))
                successes[kind] += bool(correct and revision not in results)
            else:
                heard_correct = flag(row, 'heard_correct')
                glitch_free = flag(row, 'heard_glitch_free') and not by_kind['playback_underrun']
                selected = by_kind['background_model_selected']
                if len(starts) == 2 and len(selected) == 1 and all_spoken:
                    left, right = starts
                    change = selected[0]
                    pair = (left['provider'], right['provider'])
                    valid_pair = any(set(pair) == {local_worker, cloud} for cloud in clouds)
                    before = [event['provider'] for event in session
                              if event['kind'] == 'background_model_selected' and event['server_ms'] < left['server_ms']]
                    initial = before[-1] if before else session[0].get('initial_provider')
                    if (heard_correct and glitch_free and valid_pair
                            and initial == pair[0]
                            and left['server_ms'] < change['server_ms'] < right['server_ms']
                            and change['provider'] == pair[1] and right['server_epoch'] > left['server_epoch']
                            and all(said(item['revision']) and results[item['revision']]['provider'] == item['provider']
                                    for item in starts)):
                        reviewed_swaps.add(pair)
                        if left['revision'] in ready and change['server_ms'] < ready[left['revision']]['server_ms']:
                            pending_swaps.add(pair)
                        successes[kind] += 1

    rates = {}
    for kind, minimum in config['minimums'].items():
        total, passed = counts[kind], successes[kind]
        rate = passed / total if total else None
        rates[kind] = dict(trials=total, successes=passed, rate=rate,
                           passed=total >= minimum and rate >= config['rates'][kind])
    negatives = counts['ordinary'] + counts['clarification']
    false_rate = false_calls / negatives if negatives else None
    paired_clouds = {after for before, after in reviewed_swaps
                     if before == local_worker and (after, before) in reviewed_swaps}
    swaps = len(paired_clouds) == 1
    cloud = next(iter(paired_clouds)) if swaps else None
    pair = {(local_worker, cloud), (cloud, local_worker)}
    pending_swap = swaps and (pair <= pending_swaps if model_turns_on_all_trials else bool(pair & pending_swaps))
    passed = (all(metric['passed'] for metric in rates.values())
              and false_rate is not None and false_rate <= config['max_false_dispatch_rate']
              and swaps and pending_swap and not (played_retired or heard_stale or early_claims))
    candidate = json.loads(next(iter(identities))) if len(identities) == 1 else None
    return dict(metrics=rates, false_dispatch_rate=false_rate, stale_wire_events=played_retired,
                heard_stale_claims=heard_stale, heard_pre_receipt_claims=early_claims, both_swap_directions=swaps,
                playback_underruns=playback_underruns, swap_while_pending=pending_swap, observed_pass=passed,
                swap_cloud_provider=cloud, model_turns_on_all_trials=model_turns_on_all_trials,
                scored_sessions=len(previous_end),
                candidate_identity=candidate if is_trained_trial_identity(candidate) else None,
                candidate_identity_mixed=len(identities) > 1)


def score(wav, manifest, config, trace=None, behavior_config=None):
    digest, frames, rate = recording(wav)
    raw = manifest.read_bytes()
    header, *rows = [json.loads(line) for line in raw.splitlines()]
    basis = header['basis']
    if header['recording_sha256'] != digest or basis not in ('room', 'fixture') or not rows:
        raise ValueError('The acoustic annotations must bind a reference recording and declare their basis')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Every acoustic trial needs a distinct id')

    turns, cutoffs, pause_lengths = [], [], []
    turn_misses = cutoff_misses = takeovers = yields = 0
    prior_end = 0
    for row in rows:
        start = sample(row, 'start', prior_end, frames)
        end = sample(row, 'end', start + 1, frames + 1)
        prior_end = end
        kind = row['kind']
        if kind in ('ordinary', 'clarification'):
            release = sample(row, 'user_release', start, end)
            onset = sample(row, 'answer_onset', start, end, allow_missing=True)
            if onset is None or onset < release:
                turn_misses += 1
            else:
                turns.append((onset - release) * 1000 / rate)
        elif kind == 'barge_in':
            speech = sample(row, 'retired_assistant_onset', start, end)
            interrupt = sample(row, 'user_interrupt_onset', speech + 1, end)
            cutoff = sample(row, 'retired_assistant_end', interrupt, end, allow_missing=True)
            yielded = row['yielded']
            if type(yielded) is not bool or (yielded and cutoff is None):
                raise ValueError('A yielded barge-in needs an audible end boundary')
            yields += yielded
            if cutoff is None:
                cutoff_misses += 1
            else:
                cutoffs.append((cutoff - interrupt) * 1000 / rate)
        elif kind == 'hesitation':
            pause = sample(row, 'pause_start', start, end)
            resume = sample(row, 'user_resume', pause + 1, end)
            duration = (resume - pause) * 1000 / rate
            if not 1500 <= duration <= 2500 or type(row['premature_takeover']) is not bool:
                raise ValueError('Hesitation trials require an annotated 1.5–2.5 s mid-turn pause')
            if trace is not None:
                release = sample(row, 'user_release', resume + 1, end)
                sample(row, 'answer_onset', release, end, allow_missing=True)
            takeovers += row['premature_takeover']
            pause_lengths.append(duration)
        elif kind not in ('pending', 'redirect', 'cancel', 'swap'):
            raise ValueError(f'Unknown room trial kind {kind!r}')

    turn = latency(turns, turn_misses, config['turn_median_ms'], config['turn_p95_ms'], config['min_turn_trials'])
    cutoff = latency(cutoffs, cutoff_misses, config['cutoff_median_ms'], config['cutoff_p95_ms'],
                     config['min_barge_trials'])
    barge_trials = len(cutoffs) + cutoff_misses
    yield_rate = yields / barge_trials if barge_trials else None
    takeover_rate = takeovers / len(pause_lengths) if pause_lengths else None
    observed = (len(rows) >= config['min_room_trials'] and turn['passed'] and cutoff['passed']
                and yield_rate is not None and yield_rate >= config['min_yield_rate']
                and len(pause_lengths) >= config['min_hesitation_trials']
                and takeover_rate <= config['max_takeover_rate'])
    result = dict(recording_sha256=digest, annotation_sha256=sha256(raw).hexdigest(), sample_rate=rate,
                  basis=basis, total_trials=len(rows), turn_latency=turn, acoustic_cutoff=cutoff,
                  barge_yield=dict(rate=yield_rate, yielded=yields, trials=barge_trials),
                  hesitation=dict(takeover_rate=takeover_rate, takeovers=takeovers, trials=len(pause_lengths)),
                  acoustic_gates_passed=basis == 'room' and observed)
    trained_turn_limit = config['trained_turn_p95_exclusive_ms']
    trained_cutoff_limit = config['trained_cutoff_p95_exclusive_ms']
    trained_turn = turn['passed'] and sorted(turns)[ceil(.95 * len(turns)) - 1] < trained_turn_limit
    trained_cutoff = cutoff['passed'] and sorted(cutoffs)[ceil(.95 * len(cutoffs)) - 1] < trained_cutoff_limit
    result['trained_timing'] = dict(turn_p95_exclusive_ms=trained_turn_limit,
                                    cutoff_p95_exclusive_ms=trained_cutoff_limit,
                                    turn_passed=trained_turn, cutoff_passed=trained_cutoff)
    if trace is not None:
        trace_raw = trace.read_bytes()
        trace_sha = sha256(trace_raw).hexdigest()
        if header.get('timing_sha256') != trace_sha:
            raise ValueError('The acoustic annotations do not bind this timing trace')
        report = score_behavior(rows, trace_raw, behavior_config)
        result.update(timing_sha256=trace_sha, behavior=report,
                      behavior_gates_passed=basis == 'room' and report['observed_pass'],
                      trained_candidate_room_gates_passed=bool(
                          result['acoustic_gates_passed'] and trained_turn and trained_cutoff
                          and report['observed_pass'] and report['candidate_identity']
                          and report['model_turns_on_all_trials'] and report['scored_sessions'] == 1))
    return result


def run(wav, manifest, out, config, trace=None, behavior_config=None):
    result = score(wav, manifest, config, trace, behavior_config)
    with out.open('x') as target:
        json.dump(result, target, indent=2)
        target.write('\n')
    print(json.dumps(result), flush=True)
