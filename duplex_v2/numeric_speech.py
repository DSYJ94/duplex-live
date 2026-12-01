"""Audit bare spoken quantities and prepare explicit British render requests."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from duplex_v2.gate_b_audio import write_rows


_QUANTITY = re.compile(r'([+-]?)(0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)(?:\.([0-9]+))?')
_DIGITS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')


def british_quantity(text):
    """Spell a scalar while preserving its sign and every decimal digit."""
    match = _QUANTITY.fullmatch(text.strip())
    if match is None:
        return None
    sign, integer, decimals = match.groups()
    integer = integer.replace(',', '')
    if len(integer) > 12 or decimals and len(decimals) > 8:
        return None
    from num2words import num2words

    leading = {'-': 'minus ', '+': 'plus ', '': ''}[sign]
    quantity = leading + num2words(int(integer), lang='en_GB').replace(',', '')
    if decimals:
        quantity += ' point ' + ' '.join(_DIGITS[int(digit)] for digit in decimals)
    return quantity


def same_quantity(authored, heard):
    expected = british_quantity(authored)
    if expected is None:
        return False
    heard = heard.strip().removesuffix('.').strip()
    spoken = (british_quantity(heard) or heard).casefold()

    def words(text):
        return ' '.join(re.findall(r'[a-z]+|[0-9]+', text.casefold()))

    # Do not drop a sign, decimal marker, trailing digit or extra spoken word.
    if re.search(r'[^a-zA-Z\s,-]', spoken):
        return False
    variants = {words(expected), words(expected.replace(' and ', ' '))}
    if ' point ' in spoken:
        head, tail = spoken.split(' point ', 1)
        spoken = head + ' point ' + re.sub(r'\boh\b', 'zero', tail)
    return words(spoken) in variants


def diagnose(quality, output):
    counts = Counter()
    proposals = []
    for line in quality.read_bytes().splitlines():
        row = json.loads(line)
        text = row['spoken_text']
        if row['role'] != 'assistant' or (explicit := british_quantity(text)) is None:
            continue
        counts['numeric_clips'] += 1
        exact = same_quantity(text, row['recognized'])
        if exact != row['same_normalized_words']:
            counts['equivalent_after_review' if exact else 'old_match_not_equivalent'] += 1
        if exact and not row['passed'] and row['usable_word_clock'] and row['peak'] <= .995 and not row['missing_phonemes']:
            counts['wording_only_recovered'] += 1
        if not exact:
            replacement = explicit.capitalize() + '.'
            if not same_quantity(text, replacement):
                raise ValueError('Numeric wording did not preserve the authored quantity')
            proposals.append(dict(original_clip_id=row['clip_id'], original_wav_sha256=row['wav_sha256'],
                                  original_text=text, clip_id=sha256(f'assistant\n{replacement}'.encode()).hexdigest(),
                                  role='assistant', spoken_text=replacement))
    output.mkdir()
    write_rows(output / 'proposed-render-requests.jsonl', proposals)
    result = dict(counts, render_proposals=len(proposals), characters=sum(len(row['spoken_text']) for row in proposals),
                  training_admitted=False, provider_requests=0)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quality', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.quality, args.output)), flush=True)
