"""Extract transcript-free timing candidates from AMI's shared meeting clock."""
from collections import defaultdict, Counter
import hashlib
import json
import re
from xml.etree import ElementTree
from zipfile import ZipFile


MAX_GAP_MS = 2500
MERGE_WORD_GAP_MS = 160
WORDS = re.compile(r'words/([A-Za-z0-9]+)\.([A-Za-z]+)\.words\.xml')
PARTITION = 'duplex-v2-ami-fold-v1'
HEADSET_ROOT = 'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus'


def timing_events(spans):
    """Mark candidate changes of speaker and quiet same-speaker continuations."""
    last_end = {}
    for start, end, speaker in sorted(spans):
        prior = last_end.get(speaker)
        others = [(finish, agent) for agent, finish in last_end.items() if agent != speaker]
        near = [(finish, agent) for finish, agent in others if abs(start - finish) <= MAX_GAP_MS]
        if (prior is not None and 1500 <= start - prior <= MAX_GAP_MS
                and all(finish <= prior for finish, _ in others)):
            yield dict(kind='same_speaker_pause', previous=speaker, next=speaker,
                       start_ms=start, prev_end_ms=prior, gap_ms=start - prior)
        elif len(near) == 1:
            finish, agent = near[0]
            if (prior is None or finish > prior) and all(other_end <= start for other_end, other in others if other != agent):
                yield dict(kind='overlap' if finish > start else 'handoff', previous=agent, next=speaker,
                           start_ms=start, prev_end_ms=finish, gap_ms=start - finish)
        last_end[speaker] = max(end, prior or 0)


def timed_words(xml):
    for node in ElementTree.fromstring(xml).iter('w'):
        try:
            start = round(float(node.attrib['starttime']) * 1000)
            end = round(float(node.attrib['endtime']) * 1000)
        except (KeyError, ValueError, OverflowError):
            continue  # Some tokens lack a usable forced-alignment interval.
        if 0 <= start < end:
            yield start, end, node.text or ''


def speech_spans(xml):
    intervals = [(start, end) for start, end, _ in timed_words(xml)]
    merged = []
    for start, end in sorted(intervals):
        if merged and start - merged[-1][1] <= MERGE_WORD_GAP_MS:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def split_by_participants(meetings):
    """Keep connected meetings together, including indirectly repeated participants."""
    by_participant = defaultdict(set)
    for meeting, speakers in meetings.items():
        if not speakers:
            raise ValueError('Every admitted meeting needs participant identities')
        for speaker in speakers:
            by_participant[speaker].add(meeting)
    remaining = set(meetings)
    groups = []
    while remaining:
        root = remaining.pop()
        group = {root}
        pending = [root]
        while pending:
            current = pending.pop()
            for speaker in meetings[current]:
                additions = by_participant[speaker] & remaining
                group.update(additions)
                pending.extend(additions)
                remaining.difference_update(additions)
        groups.append(sorted(group))

    def order(group):
        return hashlib.sha256((PARTITION + '/' + '/'.join(group)).encode()).digest()

    target = max(1, round(len(meetings) * .10))
    folds = {}
    counts = Counter()
    for group in sorted(groups, key=order):
        fold = 'train'
        if len(group) <= target:
            fold = next((name for name in ('heldout', 'dev') if counts[name] < target), 'train')
        folds.update((meeting, fold) for meeting in group)
        counts[fold] += len(group)
    return folds, len(groups)


def extract(archive, output, identity):
    with archive.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    if digest != identity['sha256']:
        raise ValueError('AMI annotation archive changed')
    with ZipFile(archive) as corpus:
        observations = ElementTree.fromstring(corpus.read('corpusResources/meetings.xml'))
        channels = {meeting.attrib['observation']: {
            el.attrib['nxt_agent']: dict(channel=int(el.attrib['channel']), participant=el.attrib['global_name'])
            for el in meeting.findall('speaker') if all(el.get(key) for key in ('nxt_agent', 'channel', 'global_name'))
        } for meeting in observations.iter('meeting') if meeting.get('observation')}
        grouped = defaultdict(list)
        streams = set()
        for path in corpus.namelist():
            match = WORDS.fullmatch(path)
            if match is None:
                continue
            meeting, speaker = match.groups()
            spans = speech_spans(corpus.read(path))
            if spans:
                grouped[meeting].extend((start, end, speaker) for start, end in spans)
                streams.add((meeting, speaker))

    counts = Counter()
    meetings_written = set()
    missing_channels = sorted((meeting, agent) for meeting, agent in streams if agent not in channels.get(meeting, {}))
    if missing_channels:
        raise ValueError('All annotation speakers must have an official headset and participant ID')
    participants = {meeting: {speaker['participant'] for speaker in channels[meeting].values()} for meeting in grouped}
    folds, group_count = split_by_participants(participants)
    fold_counts = Counter(folds.values())
    if any(not fold_counts[name] for name in ('train', 'dev', 'heldout')):
        raise ValueError('Expected all participant-disjoint folds')
    output.mkdir(exist_ok=False)
    with (output / 'headsets.jsonl').open('x') as file:
        for meeting, speaker in sorted(streams):
            channel = channels[meeting][speaker]['channel']
            track = f'{meeting}.Headset-{channel}.wav'
            row = dict(meeting=meeting, fold=folds[meeting], speaker=speaker,
                       participant=channels[meeting][speaker]['participant'], channel=channel,
                       url=f'{HEADSET_ROOT}/{meeting}/audio/{track}')
            file.write(json.dumps(row, sort_keys=True) + '\n')
    with (output / 'events.jsonl').open('x') as file:
        for meeting, spans in sorted(grouped.items()):
            local = channels.get(meeting, {})
            for event in timing_events(spans):
                pair = {event['previous'], event['next']}
                if not pair <= local.keys():
                    continue
                event.update(meeting=meeting, fold=folds[meeting],
                             headset={agent: local[agent] for agent in sorted(pair)})
                file.write(json.dumps(event, sort_keys=True) + '\n')
                meetings_written.add(meeting)
                counts[event['kind']] += 1
    if not all(counts[kind] for kind in ('overlap', 'handoff', 'same_speaker_pause')):
        raise ValueError('AMI metadata is missing a required timing class')
    report = dict(source=identity, license='CC BY 4.0', credit='AMI Consortium',
                  timing_unit='ms on original shared meeting clock', counts=counts,
                  meetings=len(meetings_written), annotated_streams=len(streams),
                  headset_download_roster='headsets.jsonl',
                  unmatched_speaker_channels=missing_channels, merge_word_gap_ms=MERGE_WORD_GAP_MS,
                  fold_partition=PARTITION, meetings_by_fold=fold_counts, connected_participant_groups=group_count,
                  max_transition_gap_ms=MAX_GAP_MS, audio_aligned=False, training_admitted=False)
    (output / 'summary.json').write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')
