"""Prepare a private studio reference and its voice-provenance receipt."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import wave

from duplex_v2.milestone import relative_file
from duplex_v2.retention import file_hash


RATE = 48_000


def prepare_reference(index, recordings, permission, output, *, duration_seconds=(600, 1800)):
    """Verify an operator's take index and extract only the selected TRAIN reference."""
    source = index.read_bytes()
    header, *takes = [json.loads(line) for line in source.splitlines()]
    permission_sha = file_hash(permission)
    if permission.stat().st_size == 0 or header['permission_sha256'] != permission_sha:
        raise ValueError('Take index does not match the supplied permission record')
    if not header['speaker_id'] or not takes or len({take['id'] for take in takes}) != len(takes):
        raise ValueError('Expected a unique take index for one studio speaker')
    root = recordings.resolve()
    file_ids, sections, digests = {}, defaultdict(list), set()
    totals = Counter()
    chosen = None
    for take in takes:
        if take['speaker_id'] != header['speaker_id'] or take['status'] not in {'usable', 'retake'}:
            raise ValueError('Unexpected speaker or take status')
        if take['status'] == 'retake':
            continue
        split = take['split']
        if split not in {'train', 'listening'} or not take['transcript'].strip():
            raise ValueError('A usable take needs a split and transcript')
        wav = (root / relative_file(take['file'])).resolve()
        if not wav.is_relative_to(root):
            raise ValueError('A voice take points outside the recording directory')
        if wav not in file_ids:
            file_ids[wav] = file_hash(wav)
        start, end = take['start_sample'], take['end_sample']
        with wave.open(str(wav), 'rb') as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 3, RATE):
                raise ValueError('Studio audio must be 48 kHz, 24-bit mono PCM')
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= reader.getnframes():
                raise ValueError('Voice take has an invalid sample interval')
            reader.setpos(start)
            pcm = reader.readframes(end - start)
        if len(pcm) != (end - start) * 3:
            raise ValueError('Voice take PCM is truncated')
        payload_sha = sha256(pcm).hexdigest()
        if payload_sha in digests:
            raise ValueError('Voice take PCM occurs more than once in the index')
        digests.add(payload_sha)
        sections[file_ids[wav]].append((start, end))
        totals[split] += end - start
        if take['id'] == header['reference_take']:
            if split != 'train':
                raise ValueError('Voice reference must come from the TRAIN recording')
            chosen = (pcm, take['transcript'])
    for intervals in sections.values():
        ordered = sorted(intervals)
        if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
            raise ValueError('Voice takes overlap in the original recording')
    if not duration_seconds[0] * RATE <= totals['train'] <= duration_seconds[1] * RATE:
        raise ValueError('Usable TRAIN speech duration is outside the requested range')
    if chosen is None or not totals['listening']:
        raise ValueError('Expected a TRAIN reference and a separate listening set')

    output.mkdir(exist_ok=False, mode=0o700)
    reference = output / 'reference.wav'
    pcm, transcript = chosen
    with wave.open(str(reference), 'wb') as writer:
        writer.setparams((1, 3, RATE, 0, 'NONE', 'not compressed'))
        writer.writeframes(pcm)
    receipt = dict(schema='duplex-v2-studio-reference-v1', speaker_id=header['speaker_id'],
                   take_index_sha256=sha256(source).hexdigest(), assistant_voice_reference_sha256=file_hash(reference),
                   assistant_voice_permission_sha256=permission_sha, usable_samples=dict(totals), sample_rate=RATE,
                   reference_transcript=transcript)
    (output / 'summary.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'reference_transcript'}), flush=True)
