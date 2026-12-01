"""Replay observed AMI acknowledgements and their matched quiet controls."""

import json
from math import gcd

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.ami_backchannels import RATE as AMI_RATE, track_samples
from duplex_v2.gate_b_audio import RATE
from duplex_v2.retention import file_hash


def backchannel_pairs(roster, headsets, settings, *, partition=None):
    index = headsets / 'audio-index.json'
    if file_hash(index) != settings['ami_curriculum']['audio_index_sha256']:
        raise ValueError('Backchannel replay requires the existing AMI headset index')
    inventory = json.loads(index.read_bytes())
    tracks = {row['file']: row for row in pinned_rows(headsets / 'tracks.jsonl', inventory['tracks_sha256'])}
    if partition is not None:
        participants = {}
        if set(partition) != {track['meeting'] for track in tracks.values()}:
            raise ValueError('The joint partition must cover the pinned meetings')
        for track in tracks.values():
            fold = partition[track['meeting']]
            source = track['fold']
            allowed = ('inner-train', 'inner-dev', 'inner-heldout') if source == 'train' else (f'external-{source}',)
            if fold not in allowed or participants.setdefault(track['participant'], fold) != fold:
                raise ValueError('A participant crosses joint folds or the source AMI split changed')
    seen = set()
    meetings = {}
    for line in roster.read_bytes().splitlines():
        pair = json.loads(line)
        uid, meeting, fold = (pair[key] for key in ('id', 'meeting', 'fold'))
        user, listener = (tracks[pair[f'{role}_track']] for role in ('user', 'listener'))
        if (uid in seen or pair['sample_rate'] != AMI_RATE or fold not in {'train', 'dev', 'heldout'}
                or meetings.setdefault(meeting, fold) != fold or user['file'] == listener['file']
                or any(track['meeting'] != meeting or track['fold'] != fold
                       or track['sha256'] != pair[f'{role}_track_sha256']
                       for role, track in zip(('user', 'listener'), (user, listener), strict=True))):
            raise ValueError('Backchannel identity or AMI fold differs from the pinned tracks')
        if not 0 < pair['backchannel'][0] < pair['backchannel'][1] < pair['samples']:
            raise ValueError('Expected the acknowledgement inside the recorded user window')
        seen.add(uid)
        yield pair, user


def pair_windows(pair, user, headsets):
    """Use the same clock and observation rules for both floor-holder recordings."""
    import numpy as np
    from scipy.signal import firwin, upfirdn

    common_rate = gcd(RATE, AMI_RATE)
    up, down = RATE // common_rate, AMI_RATE // common_rate
    kernel = (up * firwin(31, 1 / max(up, down))).astype(np.float32)

    def clock(samples):
        return samples * up // down

    limit = clock(pair['samples'])
    anchor, end = map(clock, pair['backchannel'])
    # Both arms get the same fixed warm-up. Keep the gold band off the observation path.
    prefix = RATE * 320 // 1000
    if not prefix < anchor < end < limit:
        raise ValueError('Backchannel clip lacks enough audio before and after its annotation')
    base = dict(sample_rate=RATE, samples=limit, hold=(prefix, limit))
    for kind, origin, label in (
            ('backchannel', pair['first_sample'], dict(backchannel=(anchor, end))),
            ('quiet-control', pair['control_first_sample'], dict(quiet_ack=True))):
        user_pcm = track_samples(headsets, user, origin, origin + pair['samples'])
        # Keep the FIR delay rather than shifting the signal and exposing future samples.
        audio = upfirdn(kernel, user_pcm.astype(np.float32) / 32768, up, down)[:limit]
        if len(audio) != limit:
            raise ValueError('Resampled AMI clock does not match the rollout window')
        row = dict(id=f"{pair['id']}:{kind}", meeting=pair['meeting'], fold=pair['fold'], kind=kind,
                   prefix_end=prefix, window=dict(base, **label))
        yield row, audio
