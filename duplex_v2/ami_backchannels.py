"""Find observed backchannels on the pinned AMI headset clock."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

from duplex_v2.ami_audio import RATE, pinned_rows, sha256
from duplex_v2.ami_timing import WORDS, speech_spans

NITE = '{http://nite.sourceforge.net/}'
CONTEXT_MS = 640
CONTINUATION_MS = 320


def annotation_intervals(word_xml, acts_xml, word_name, category):
    """Resolve annotated word ranges in file order, preserving only their clock."""
    words = list(ElementTree.fromstring(word_xml))
    positions = {word.get(NITE + 'id'): index for index, word in enumerate(words)}
    for act in ElementTree.fromstring(acts_xml).iter('dact'):
        if not any(node.get('role') == 'da-aspect' and node.get('href') == f'da-types.xml#id({category})'
                   for node in act):
            continue
        intervals = []
        for node in act.findall(NITE + 'child'):
            name, _, ref = node.get('href', '').partition('#')
            match = re.fullmatch(r'id\(([^()]+)\)(?:\.\.id\(([^()]+)\))?', ref)
            if name != word_name or match is None:
                raise ValueError('A backchannel refers outside its annotated headset words')
            first, last = match.groups()
            interval = words[positions[first]:positions[last or first] + 1]
            for word in interval:
                if word.tag != 'w':
                    continue
                try:
                    start = round(1000 * float(word.get('starttime', 'nan')))
                    stop = round(1000 * float(word.get('endtime', 'nan')))
                except (ValueError, OverflowError):
                    continue
                if 0 <= start < stop:
                    intervals.append((start, stop))
        if intervals:
            yield act.attrib[NITE + 'id'], min(first for first, _ in intervals), max(last for _, last in intervals)


def find_primary(spans, listener, onset, offset):
    """Keep only a single speaker whose floor spans the whole acknowledgement."""
    context = onset - CONTEXT_MS
    through = offset + CONTINUATION_MS
    if not 80 <= offset - onset <= 700 or context < 0:
        return None
    active = {speaker for speaker, intervals in spans.items() if speaker != listener
              and any(start < through and end > context for start, end in intervals)}
    if len(active) != 1:
        return None
    primary, = active
    if any(start <= context and end >= through for start, end in spans[primary]):
        return primary
    return None


def track_samples(folder, track, first, end):
    import numpy as np

    path = folder / track['file']
    with wave.open(str(path), 'rb') as reader:
        if (reader.getframerate() != RATE or reader.getsampwidth() != 2
                or reader.getnchannels() != track['channels'] or reader.getnframes() != track['frames']
                or end > track['frames']):
            raise ValueError('AMI audio differs from the pinned headset inventory')
        reader.setpos(first)
        pcm = np.frombuffer(reader.readframes(end - first), dtype='<i2').reshape(-1, track['channels'])[:, 0]
    if len(pcm) != end - first:
        raise ValueError('AMI headset window is truncated')
    return pcm


def collect(annotations, headsets, output, pins):
    import numpy as np

    source_index = headsets / 'audio-index.json'
    if sha256(annotations) != pins['ami_manual']['sha256'] or sha256(source_index) != pins['ami_curriculum']['audio_index_sha256']:
        raise ValueError('Expected the existing pinned AMI annotations and headset index')
    index = json.loads(source_index.read_bytes())
    grouped = defaultdict(dict)
    for track in pinned_rows(headsets / 'tracks.jsonl', index['tracks_sha256']):
        grouped[track['meeting']][track['speaker']] = track
    counts = Counter()
    meetings = defaultdict(set)
    with ZipFile(annotations) as source, output.open('x', buffering=1) as stream:
        ontology = ElementTree.fromstring(source.read('ontologies/da-types.xml'))
        category, = [row.attrib[NITE + 'id'] for row in ontology.iter('da-type') if row.get('name') == 'bck']
        names = set(source.namelist())
        by_meeting = defaultdict(dict)
        for name in sorted(names):
            if match := WORDS.fullmatch(name):
                by_meeting[match[1]][match[2]] = name
        for meeting, indexed_tracks in sorted(grouped.items()):
            word_files = by_meeting[meeting]
            words = {speaker: source.read(name) for speaker, name in word_files.items()}
            spans = {speaker: speech_spans(contents) for speaker, contents in words.items()}
            for listener, track in indexed_tracks.items():
                acts = f'dialogueActs/{meeting}.{listener}.dialog-act.xml'
                if acts not in names:
                    continue
                for identity, onset, offset in annotation_intervals(
                    words[listener], source.read(acts), Path(word_files[listener]).name, category
                ):
                    counts['annotated'] += 1
                    primary = find_primary(spans, listener, onset, offset)
                    if primary not in indexed_tracks:
                        continue
                    host = indexed_tracks[primary]
                    if host['fold'] != track['fold']:
                        raise ValueError('One meeting cannot straddle AMI folds')
                    first, start, stop, end = ((onset - CONTEXT_MS) * 16, onset * 16,
                                               offset * 16, (offset + CONTINUATION_MS) * 16)
                    user = track_samples(headsets, host, first, end)
                    ack = track_samples(headsets, track, start, stop)
                    parts = (ack, user[:start - first], user[stop - first:])
                    if any(np.mean((pcm.astype(np.float32) / 32768) ** 2) < .008**2 for pcm in parts):
                        continue
                    row = dict(id=identity, fold=track['fold'], meeting=meeting, sample_rate=RATE,
                               user_track=host['file'], user_track_sha256=host['sha256'],
                               listener_track=track['file'], listener_track_sha256=track['sha256'],
                               first_sample=first, backchannel=(start - first, stop - first), samples=end - first)
                    stream.write(json.dumps(row) + '\n')
                    counts[f"{track['fold']}_windows"] += 1
                    meetings[track['fold']].add(meeting)
    return dict(counts=counts, meetings={fold: len(value) for fold, value in meetings.items()},
                sample_rate=RATE, training_admitted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('annotations', 'headsets', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name('sprint.yaml').read_bytes())
    print(json.dumps(collect(args.annotations, args.headsets, args.output, pins)), flush=True)
