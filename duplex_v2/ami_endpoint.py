"""Fit acoustic and preceding-word endpoint baselines on the participant-disjoint AMI index."""
from bisect import bisect_right
from collections import defaultdict, deque
from hashlib import blake2s, sha256 as digest
import json
from math import floor
import os
import re
import wave
from zipfile import ZipFile

if __package__:
    from .ami_audio import RATE, pinned_rows, sha256, track_path
    from .ami_timing import timed_words
else:
    from ami_audio import RATE, pinned_rows, sha256, track_path
    from ami_timing import timed_words


# The segment is from one headset. The other speaker and future audio only supply labels.
HISTORY = 16_000
HOP = 320
WINDOW = 640
LIVE_FRAME = 1920
LIVE_MIC_LEVEL = .018
LEXICAL_LOOKBACK_MS = 2400
LEXICAL_BUCKETS = 64
TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+")
OPEN_ENDINGS = frozenset("a an the of for to and or but with from in by because if than when which that".split())


def prosody(pcm):
    import numpy as np

    frames = np.lib.stride_tricks.sliding_window_view(pcm, WINDOW)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    speech_frames = (HISTORY - WINDOW) // HOP + 1
    speech_rms = rms[:speech_frames]
    reference = np.quantile(speech_rms, .75)
    if reference < .001:
        return None  # This headset does not contain audible speech at the annotated transition.
    energy = np.clip(20 * np.log10((rms + .00001) / reference), -60, 12)
    # FFT autodorrelation on recent speech, then divide by local energy at lag zero.
    voiced = frames[speech_frames - 24:speech_frames]
    voiced = (voiced - voiced.mean(axis=1, keepdims=True)) * np.hanning(WINDOW)
    spectrum = np.fft.rfft(voiced, n=2048, axis=1)
    correlation = np.fft.irfft(abs(spectrum)**2, n=2048, axis=1)[:, :321]
    correlation = correlation / np.maximum(correlation[:, :1], 1e-10)
    peaks = correlation[:, 40:320]
    local_max = (peaks > correlation[:, 39:319]) & (peaks >= correlation[:, 41:321])
    voiced_peaks = np.where(local_max, peaks, 0.)
    strength = voiced_peaks.max(axis=1)
    first_peak = (voiced_peaks >= .90 * strength[:, None]).argmax(axis=1) + 40
    pitch = np.log(RATE / first_peak)
    active = (strength >= .55) & (energy[speech_frames - 24:speech_frames] > -24)
    earlier, last = pitch[:16][active[:16]], pitch[16:][active[16:]]
    change = float(np.median(last) - np.median(earlier)) if len(earlier) and len(last) else 0.
    spread = float(np.std(last)) if len(last) >= 2 else 0.
    tail = energy[speech_frames:]
    return [float(np.median(energy[speech_frames - 24:speech_frames - 8])),
            float(np.median(energy[speech_frames - 8:speech_frames - 3])),
            float(np.median(energy[speech_frames - 3:speech_frames])),
            float(np.median(tail)), float(np.max(tail)), float(np.mean(tail < -24)),
            float(active[:16].mean()), float(active[16:].mean()), change, spread]


def examples(archive, identity, decision_ms, max_handoff_ms, *, context=False):
    import numpy as np

    index = json.loads((archive / 'audio-index.json').read_text())
    if (index['roster_sha256'] != identity['roster_sha256']
            or index['source_events_sha256'] != identity['events_sha256'] or index['tracks'] != 682):
        raise ValueError('Expected the complete verified AMI headset index')
    tracks = pinned_rows(archive / 'tracks.jsonl', index['tracks_sha256'])
    windows = pinned_rows(archive / 'windows.jsonl', index['windows_sha256'])
    if len(tracks) != index['tracks']:
        raise ValueError('AMI track count differs from the verified index')
    by_file, participants = {}, {}
    for row in tracks:
        path = str(track_path(row))
        if path in by_file or row['file'] != path:
            raise ValueError('AMI track identity changed')
        if participants.setdefault(row['participant'], row['fold']) != row['fold']:
            raise ValueError('AMI participant appears in more than one fold')
        by_file[path] = row

    grouped = defaultdict(list)
    decision_samples = decision_ms * RATE // 1000
    for row in windows:
        pause = row['kind'] == 'same_speaker_pause' and 1500 <= row['gap_ms'] <= 2500
        handoff = row['kind'] == 'handoff' and decision_ms < row['gap_ms'] <= max_handoff_ms
        if not (pause or handoff):
            continue
        source = row['headset'][row['previous']]
        track = by_file[source['file']]
        end = row['previous_end_sample']
        stop = end + decision_samples
        if (source['sha256'] != track['sha256'] or row['fold'] != track['fold']
                or row['sample_rate'] != RATE or row['meeting'] != track['meeting']
                or not stop < row['onset_sample'] <= track['frames']):
            raise ValueError('AMI acoustic features would conflict with the published sample clock')
        if end >= HISTORY:
            grouped[track['file']].append((end - HISTORY, stop, handoff, row['previous']))

    for name, rows in sorted(grouped.items()):
        track = by_file[name]
        path = archive / name
        if sha256(path) != track['sha256']:
            raise ValueError(f'AMI headset bytes changed: {name}')
        channels = track.get('channels', 1)
        if channels not in (1, 2) or (channels == 2 and track.get('channel_layout') != 'identical-dual-mono'):
            raise ValueError('AMI stereo input needs verified identical lanes')
        with wave.open(str(path), 'rb') as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) != (
                    channels, 2, RATE, track['frames']):
                raise ValueError('AMI headset sample geometry changed')
            for start, stop, handoff, speaker in sorted(rows):
                audio.setpos(start)
                pcm = np.frombuffer(audio.readframes(stop - start), dtype='<i2')[::channels]
                pcm = pcm.astype(np.float32) / 32768
                row = prosody(pcm)
                result = track['fold'], row, handoff
                yield (*result, track['meeting'], speaker, (start + HISTORY) * 1000 // RATE) if context else result


def lexical_features(text):
    """Use bounded positions in the arrived transcript without storing corpus words."""
    words = TOKEN.findall(text.lower())[-8:]
    features = [len(words), int(bool(words) and words[-1] in OPEN_ENDINGS)]
    features.append(sum(word in ('um', 'uh', 'erm', 'er') for word in words[-3:]))
    suffix = [0] * (3 * LEXICAL_BUCKETS)
    for size in range(1, min(3, len(words)) + 1):
        value = ' '.join(words[-size:]).encode()
        code = blake2s(value, digest_size=2).digest()
        bucket = int.from_bytes(code, 'little') % LEXICAL_BUCKETS
        suffix[(size - 1) * LEXICAL_BUCKETS + bucket] = 1
    return features + suffix


def lexical_context(track, ends, release_ms):
    start = bisect_right(ends, release_ms - LEXICAL_LOOKBACK_MS)
    stop = bisect_right(ends, release_ms)
    words = sorted(track[start:stop], key=lambda word: word[0])
    return ' '.join(word[2] for word in words)


def run_lexical(timing, annotations, out, identity, config, manual):
    from collections import Counter

    if sha256(annotations) != manual['sha256']:
        raise ValueError('AMI annotation archive changed')
    events = pinned_rows(timing / 'events.jsonl', identity['events_sha256'])
    groups = defaultdict(list)
    for row in events:
        gap = row['gap_ms']
        handoff = row['kind'] == 'handoff' and config['decision_ms'] < gap <= config['max_handoff_ms']
        pause = row['kind'] == 'same_speaker_pause' and 1500 <= gap <= 2500
        if handoff or pause:
            groups[row['meeting'], row['previous']].append((row['fold'], row['prev_end_ms'], handoff))

    cohorts, empty = defaultdict(list), Counter()
    with ZipFile(annotations) as archive:
        for (meeting, speaker), rows in sorted(groups.items()):
            track = sorted(timed_words(archive.read(f'words/{meeting}.{speaker}.words.xml')), key=lambda word: word[1])
            ends = [end for _, end, _ in track]
            for fold, release, handoff in rows:
                text = lexical_context(track, ends, release)
                if TOKEN.search(text):
                    cohorts[fold].append((lexical_features(text), handoff))
                else:
                    empty[fold] += 1
    model, scores = fit(cohorts['train'], cohorts['dev'], cohorts['heldout'], config['penalty'], config['max_takeover'])
    out.mkdir(exist_ok=False)
    (out / 'lexical.json').write_text(json.dumps(dict(config=config, **model), indent=2) + '\n')
    report = dict(config=config, scores=scores, missing_preceding_words=dict(empty), token_history_ms=LEXICAL_LOOKBACK_MS,
                  annotations_sha256=manual['sha256'], timing_sha256=identity['events_sha256'],
                  transcript_source='preceding AMI manual words with end times at or before annotated release',
                  encoder='suffix lexical features', live_endpoint_qualified=False,
                  license='CC BY 4.0', attribution='AMI Consortium')
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def matched_endpoint_cohorts(indexed_examples, annotations):
    """Keep all three fits on the same causally observable windows."""
    from collections import Counter

    cohorts, dropped = defaultdict(list), Counter()
    speaker_tracks = {}
    with ZipFile(annotations) as archive:
        for fold, acoustic, handoff, meeting, speaker, release in indexed_examples:
            if acoustic is None:
                dropped[fold, 'quiet'] += 1
                continue
            if (meeting, speaker) not in speaker_tracks:
                track = sorted(timed_words(archive.read(f'words/{meeting}.{speaker}.words.xml')),
                               key=lambda word: word[1])
                speaker_tracks[meeting, speaker] = track, [word[1] for word in track]
            track, ends = speaker_tracks[meeting, speaker]
            text = lexical_context(track, ends, release)
            if not TOKEN.search(text):
                dropped[fold, 'no_arrived_words'] += 1
                continue
            cohorts[fold].append((acoustic, lexical_features(text), handoff))
    return cohorts, {f'{fold}/{reason}': count for (fold, reason), count in dropped.items()}


def run_matched_endpoints(archive, annotations, out, identity, config, manual):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Run the full AMI audio fit on authenticated Isambard CPU resources')
    if sha256(annotations) != manual['sha256']:
        raise ValueError('AMI annotation archive changed')
    indexed = examples(archive, identity, config['decision_ms'], config['max_handoff_ms'], context=True)
    cohorts, dropped = matched_endpoint_cohorts(indexed, annotations)
    comparisons = {}
    for name, projection in (
            ('acoustic', lambda acoustic, lexical: acoustic),
            ('lexical', lambda acoustic, lexical: lexical),
            ('fused', lambda acoustic, lexical: acoustic + lexical)):
        train, development, heldout = [
            [(projection(acoustic, lexical), handoff) for acoustic, lexical, handoff in cohorts[split]]
            for split in ('train', 'dev', 'heldout')
        ]
        _, scores = fit(train, development, heldout, config['penalty'], config['max_takeover'])
        comparisons[name] = scores
    report = dict(config=config, cohorts={fold: len(rows) for fold, rows in cohorts.items()},
                  scores=comparisons, dropped=dropped, audio_index_sha256=sha256(archive / 'audio-index.json'),
                  annotations_sha256=manual['sha256'], timing_sha256=identity['events_sha256'],
                  transcript_source='manual preceding words ending by annotated release',
                  live_endpoint_qualified=False, license='CC BY 4.0', attribution='AMI Consortium')
    out.mkdir(exist_ok=False)
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def logistic_coefficients(x, positive, penalty):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    def loss(parameters):
        weight, bias = parameters[:-1], parameters[-1]
        logit = x @ weight + bias
        loss_value = (np.logaddexp(0., logit) - logit * positive).mean() + .5 * penalty * (weight @ weight)
        derivative = expit(logit) - positive
        gradient = np.append((x.T @ derivative) / len(positive) + penalty * weight, derivative.mean())
        return loss_value, gradient

    optimization = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method='L-BFGS-B')
    if not optimization.success or not np.isfinite(optimization.x).all():
        raise ValueError('Logistic readout failed to fit')
    return optimization.x[:-1], float(optimization.x[-1])


def fit(train, dev, heldout, penalty, max_takeover):
    import numpy as np

    if not 0 <= max_takeover < 1 or not penalty > 0:
        raise ValueError('Invalid endpoint training objective or takeover limit')

    def arrays(rows):
        x = np.asarray([r[0] for r in rows], dtype='float64')
        y = np.asarray([r[1] for r in rows], dtype=bool)
        if not y.any() or y.all() or x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError('Every fold needs finite examples and both endpoint classes')
        return x, y

    train_x, train_y = arrays(train)
    dev_x, dev_y = arrays(dev)
    held_x, held_y = arrays(heldout)
    location, scale = train_x.mean(axis=0), train_x.std(axis=0)
    scale[scale < 1e-8] = 1.
    x = (train_x - location) / scale

    weight, bias = logistic_coefficients(x, train_y, penalty)

    def logits(x):
        return ((x - location) / scale) @ weight + bias

    dev_scores = logits(dev_x)
    pause_scores = np.sort(dev_scores[~dev_y])
    allowed = floor(max_takeover * len(pause_scores))
    threshold = float(np.nextafter(pause_scores[-1 - allowed], np.inf))

    def metrics(score, handoff):
        release = score >= threshold
        handoffs, pauses = int(handoff.sum()), int((~handoff).sum())
        at_handoff, at_pause = int((release & handoff).sum()), int((release & ~handoff).sum())
        return dict(handoffs=handoffs, pauses=pauses, handoffs_released=at_handoff, pauses_released=at_pause,
                    handoff_recall=at_handoff / handoffs, premature_takeover=at_pause / pauses)

    coefficients = dict(location=location.tolist(), scale=scale.tolist(), weight=weight.tolist(),
                        bias=float(bias), threshold_logit=threshold)
    return coefficients, dict(train=metrics(logits(train_x), train_y), dev=metrics(dev_scores, dev_y),
                              heldout=metrics(logits(held_x), held_y))


class LiveEndpoint:
    """Apply the frozen endpoint at one causal pause decision per speech burst."""

    def __init__(self, model, identity):
        import numpy as np

        config = model['config']
        if config['decision_ms'] != 240:
            raise ValueError('The live endpoint requires the 240 ms AMI fit')
        self.location, self.scale, self.weight = (
            np.asarray(model[name], dtype='float64') for name in ('location', 'scale', 'weight'))
        self.bias, self.threshold = model['bias'], model['threshold_logit']
        if (any(value.shape != (10,) or not np.isfinite(value).all()
                for value in (self.location, self.scale, self.weight))
                or not (self.scale > 0).all() or not np.isfinite([self.bias, self.threshold]).all()):
            raise ValueError('Invalid AMI endpoint coefficients')
        self.identity = identity

    @classmethod
    def load(cls, archive, expected):
        model = (archive / 'endpoint.json').read_bytes()
        report = (archive / 'result.json').read_bytes()
        identity = digest(digest(model).digest() + digest(report).digest()).hexdigest()
        if identity != expected:
            raise ValueError('The AMI endpoint digest differs from the selected fit')
        model = json.loads(model)
        report = json.loads(report)
        scores = report['scores']['heldout']
        if (model['config'] != report['config'] or report['causal_audio_features'] is not True
                or report['measured_after_user_release_ms'] != model['config']['decision_ms']
                or not 0 <= scores['premature_takeover'] <= model['config']['max_takeover'] <= .15
                or not 0 < scores['handoff_recall'] <= 1 or min(scores['pauses'], scores['handoffs']) < 1):
            raise ValueError('The selected AMI fit did not qualify for a live trial')
        return cls(model, identity)

    def capture(self):
        import numpy as np
        from scipy.signal import resample_poly

        samples = HISTORY + RATE * 240 // 1000
        live_samples = samples * 3 // 2
        history = deque(maxlen=(live_samples + LIVE_FRAME - 1) // LIVE_FRAME)
        quiet = 0
        heard_speech = False

        def observe(raw):
            nonlocal quiet, heard_speech
            frame = np.frombuffer(raw, dtype='<f4')
            if len(frame) != LIVE_FRAME or not np.isfinite(frame).all() or np.abs(frame).max() > 1:
                raise ValueError('Invalid microphone frame for AMI endpoint')
            history.append(frame)
            if np.mean(frame**2) >= LIVE_MIC_LEVEL**2:
                heard_speech, quiet = True, 0
                return None
            quiet += 1
            if not heard_speech or quiet != 3 or len(history) != history.maxlen:
                return None
            audio = np.concatenate(history)[-live_samples:]
            features = prosody(resample_poly(audio, 2, 3))
            if features is None:
                return None
            logit = float(((features - self.location) / self.scale) @ self.weight + self.bias)
            return {'endpoint_logit': round(logit, 6), 'release': logit >= self.threshold}

        return observe


def run(archive, out, identity, config):
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Run the full AMI audio fit on authenticated Isambard CPU resources')
    rows, rejected = defaultdict(list), defaultdict(int)
    for fold, row, handoff in examples(archive, identity, config['decision_ms'], config['max_handoff_ms']):
        if row is None:
            rejected[fold] += 1
        else:
            rows[fold].append((row, handoff))
    model, scores = fit(rows['train'], rows['dev'], rows['heldout'], config['penalty'], config['max_takeover'])
    report = dict(config=config, scores=scores, quiet_or_empty_preceding_speech=dict(rejected),
                  audio_index_sha256=sha256(archive / 'audio-index.json'),
                  label_clock='AMI aligned candidate word release', measured_after_user_release_ms=config['decision_ms'],
                  causal_audio_features=True, live_endpoint_qualified=False,
                  license='CC BY 4.0', attribution='AMI Consortium')
    out.mkdir(exist_ok=False)
    (out / 'endpoint.json').write_text(json.dumps(dict(config=config, **model), indent=2) + '\n')
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
