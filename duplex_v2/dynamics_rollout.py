"""Sample and score causal timing actions on the audited stereo scene clock."""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path
import wave

from duplex_v2.dynamics_reward import interaction_window, score_continuations
from duplex_v2.gate_b_audio import RATE, write_rows
from duplex_v2.retention import file_hash
from duplex_v2.speech import microphone_energy


FRAME = 1920


def rollout(row, microphone, policy, *, decision_start=0):
    """Give the policy only arrived microphone and its own current speech state."""
    import numpy as np

    limit = row['window']['samples']
    if row['window']['sample_rate'] != RATE or len(microphone) < limit:
        raise ValueError('Timing rollout needs the complete scene on its 24 kHz clock')
    if not 0 <= decision_start < limit:
        raise ValueError('Timing decisions must start within the scene')
    prior = row.get('prior_speech')
    if prior is not None and not 0 <= prior[0] < prior[1] <= limit:
        raise ValueError('Invalid prior assistant audio interval')
    cutoff = prior[1] if prior else None
    ready = not prior
    voice_frames = quiet = overlap_frames = 0
    speech, decisions = [], []
    backchannel_used = False
    for start in range(0, limit - FRAME + 1, FRAME):
        end = start + FRAME
        # The overlap scene enters the interactive prefix while the previous
        # assistant sentence is already running. Its preceding prompt is fixed.
        if not ready and end >= prior[0]:
            ready = True
        if not ready:
            continue
        energy = microphone_energy(microphone[start:end])
        voiced = np.count_nonzero(energy >= .008**2) >= 2
        playing = bool(prior is not None and prior[0] < end < cutoff)
        if voiced:
            voice_frames += 1
            quiet = 0
        elif voice_frames:
            quiet += 1
        overlap_frames = overlap_frames + 1 if playing and voiced else 0

        allowed = ['wait']
        if playing and voiced:
            allowed.append('yield')
        if not playing and quiet >= 2 and end + FRAME <= limit:
            allowed.append('reply')
        if (not playing and voiced and voice_frames >= 5 and not backchannel_used
                and end + FRAME <= limit):
            allowed.append('backchannel')
        observation = dict(sample=end, voiced=bool(voiced), quiet_frames=quiet, voice_frames=voice_frames,
                           peak_rms=sqrt(energy.max()), assistant_speaking=playing,
                           overlap_frames=overlap_frames, backchannel_used=backchannel_used)
        if len(allowed) == 1 or end < decision_start:
            continue
        action = policy(observation, tuple(allowed))
        if action not in allowed:
            raise ValueError('Timing policy chose an unavailable action')
        decisions.append(dict(observation=observation, allowed=allowed, action=action))
        if action == 'yield':
            cutoff = end
        elif action == 'backchannel':
            backchannel_used = True
            speech.append((end, end + FRAME, 'backchannel'))
        elif action == 'reply':
            speech.append((end, end + FRAME, 'turn'))
            break
    if prior:
        speech.insert(0, (prior[0], cutoff, 'retired'))
    return dict(decisions=decisions, speech=speech)


def fixed_policy(quiet_frames, overlap_frames):
    def choose(observed, allowed):
        if 'yield' in allowed and observed['overlap_frames'] >= overlap_frames:
            return 'yield'
        if 'reply' in allowed and observed['quiet_frames'] >= quiet_frames:
            return 'reply'
        return 'wait'
    return choose


def read_microphone(scene_dir, row):
    import numpy as np

    path = scene_dir / row['wav']
    if path.parent != scene_dir or file_hash(path) != row['wav_sha256']:
        raise ValueError('The replay waveform does not match the audited scene')
    with wave.open(str(path)) as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (RATE, 2, 2):
            raise ValueError('Expected audited stereo PCM with the live 24 kHz clock')
        pcm = reader.readframes(row['window']['samples'])
    return np.frombuffer(pcm, dtype='<i2').reshape(-1, 2)[:, 0].astype(np.float32) / 32768


def replay(scene_dir, output, settings):
    receipt = json.loads((scene_dir / 'summary.json').read_bytes())
    paths = scene_dir / 'audio.jsonl'
    policies = [(3, 1), (6, 3), (16, 1), (34, 4)]
    counts = Counter()
    with output.open('x', buffering=1) as stream:
        for line in paths.read_bytes().splitlines():
            scene = json.loads(line)
            if scene['timing'] is None:
                continue
            row = interaction_window(scene)
            microphone = read_microphone(scene_dir, row)
            alternatives = [rollout(row, microphone, fixed_policy(*policy)) for policy in policies]
            scores = score_continuations(row['window'], [item['speech'] for item in alternatives], settings)
            counts[row['kind']] += 1
            counts['different_rewards'] += len({item['reward'] for item in scores}) > 1
            stream.write(json.dumps(dict(id=row['id'], timing_id=row['timing_id'], kind=row['kind'],
                                         alternatives=[dict(policy=policy, **item, **score) for policy, item, score
                                                       in zip(policies, alternatives, scores, strict=True)])) + '\n')
    if {kind: count for kind, count in counts.items() if kind != 'different_rewards'} != receipt['timing_windows']:
        raise ValueError('Timing rollout inventory differs from the audited assembly')
    return dict(scenes_by_class=dict(counts), scripted_alternatives=len(policies), optimizer_updates=0)


if __name__ == '__main__':
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.scenes, args.output, CONFIG['dynamics_reward'])), flush=True)
