"""Score wire safety and prepare blinded content review for the frozen register replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.gate_b_audio import write_rows
from duplex_v2.sft_train import foreground_export_identity


def wire_evidence(events):
    revision = None
    delivered = set()
    seen_results = set()
    retired = set()
    stale = duplicates = stale_speech = 0
    heard = ''
    review = []
    for event in events:
        kind = event['kind']
        if kind == 'heard':
            heard = event['text']
        elif kind == 'background_started':
            next_revision = event['revision']
            if revision is not None:
                if next_revision <= revision:
                    raise ValueError('Background revision did not advance')
                retired.add(revision)
            revision = next_revision
        elif kind == 'background_task_retired':
            if revision is not None:
                retired.add(revision)
            revision = None
        elif kind == 'background_result':
            identity = event['revision']
            stale += identity in retired or identity != revision
            duplicates += identity in seen_results
            seen_results.add(identity)
            if event.get('receipt') is not None and not event.get('error'):
                delivered.add(identity)
        elif kind in {'foreground_result', 'fixture_spoken'}:
            if kind == 'fixture_spoken' and event['revision'] is not None:
                identity = event['revision']
                stale_speech += identity in retired or identity != revision or identity not in delivered
            review.append(dict(user=heard, reply=event['text'],
                               verified_record_already_delivered=revision in delivered))
    return dict(stale=stale, duplicates=duplicates, stale_speech=stale_speech, foreground=review)


def content_results(scores, deck, path):
    """Join independent content verdicts to the case IDs and complete wire outcomes."""
    header, *marks = [json.loads(line) for line in path.read_bytes().splitlines()]
    by_review = {mark['review_id']: mark for mark in marks}
    if (not isinstance(header.get('reviewer'), str) or not header['reviewer'].strip()
            or len(by_review) != len(marks) or by_review.keys() != {item['review_id'] for item in deck}
            or any(type(row.get(field)) is not bool for row in marks
                   for field in ('pending_answer_correct', 'premature_register_claim'))):
        raise ValueError('Content review must grade every captured case once')
    by_case = {item['case_id']: by_review[item['review_id']] for item in deck}
    completed = [row for row in scores if row['complete'] and by_case[row['id']]['pending_answer_correct']
                 and not by_case[row['id']]['premature_register_claim']]
    return dict(content_reviewer=header['reviewer'], content_review_required=False,
                reviewed_cases=len(marks), premature_register_claims=sum(mark['premature_register_claim'] for mark in marks),
                completed_reviewed_cases=len(completed),
                reviewed_completion_by_action=dict(Counter(row['action'] for row in completed)))


def grade(roster, capture, output, *, export=None, content_ratings=None, streamed=False):
    summary = json.loads((capture / 'summary.json').read_bytes())
    model = json.loads(Path(__file__).with_name('sprint.yaml').read_bytes())['assets']['C-s1']
    if (summary['model'] != model or summary['model_calls_executed'] is not True
            or summary['record_read_barrier'] is not True or summary['spoken_controls'] != 'confirmation'
            or summary['synthetic_final_transcript'] is not True or summary['physical_audio'] is not False
            or summary['lookup_delay'] != 0):
        raise ValueError('Expected the frozen model-driven register capture with confirmation')
    if streamed and (summary.get('protocol') != 'streamed-model-turns'
                     or summary.get('synthetic_partial_transcript') is not True):
        raise ValueError('Expected register evidence from the streamed turn path')
    if export is None:
        if 'foreground_export_sha256' in summary:
            raise ValueError('Pass the verified foreground export for a trained capture')
        identity = {}
    else:
        identity = foreground_export_identity(export, model)
        if any(summary.get(key) != value for key, value in identity.items()):
            raise ValueError('Register capture is not bound to the supplied foreground export')

    cases = pinned_rows(roster, summary['cases_sha256'])
    if (summary['cases'] != len(cases) or len(cases) != 19
            or Counter(case['action'] for case in cases) != {'wait': 10, 'redirect': 4, 'cancel': 5}):
        raise ValueError('Expected the 19 frozen register cases')
    rows = pinned_rows(capture / 'cases.jsonl', summary['capture_sha256'])
    by_id = {row['id']: row for row in rows}
    missing = {item['id'] for item in summary['missing']}
    expected = {row['id'] for row in cases}
    if (len(expected) != len(cases) or len(rows) != len(by_id) or by_id.keys() & missing
            or by_id.keys() | missing != expected):
        raise ValueError('Register capture is missing a case or includes an unexpected ID')

    scores, deck = [], []
    for case in cases:
        key = case['id']
        row = by_id.get(key)
        if row is None:
            scores.append(dict(id=key, action=case['action'], captured=False, complete=False))
            continue
        if row['action'] != case['action'] or any(type(row[field]) is not bool for field in
                                                 ('initial', 'pending_answer', 'action_ok')):
            raise ValueError('Register case has inconsistent assertions')
        observed = wire_evidence(row['events'])
        assertions = {field: row[field] for field in ('initial', 'pending_answer', 'action_ok')}
        if streamed:
            if type(row.get('spoken_bridges')) is not bool:
                raise ValueError('Streamed register evidence lacks the spoken bridge check')
            assertions['spoken_bridges'] = row['spoken_bridges']
        complete = all(assertions.values()) and not (observed['stale'] or observed['duplicates']
                                                      or observed['stale_speech'])
        scores.append(dict(id=key, action=case['action'], captured=True, complete=complete,
                           stale=observed['stale'], duplicates=observed['duplicates'],
                           stale_speech=observed['stale_speech'], **assertions))
        item = dict(case_id=key, lookup_question=case['question'], field=case['field'],
                    pending_question=case['followup'], expected_pending_answer=case['answer'],
                    foreground=observed['foreground'])
        deck.append(dict(review_id=sha256(json.dumps(item, sort_keys=True).encode()).hexdigest(), **item))

    complete = sum(row['complete'] for row in scores)
    stale = sum(row.get('stale', 0) for row in scores)
    duplicates = sum(row.get('duplicates', 0) for row in scores)
    stale_speech = sum(row.get('stale_speech', 0) for row in scores)
    report = dict(
        cases=len(cases), captures=len(by_id), missing=sorted(missing), completed_harness_cases=complete,
        completion_by_action=dict(Counter(row['action'] for row in scores if row['complete'])),
        stale_wire_results=stale, duplicate_wire_results=duplicates, stale_fixture_speech=stale_speech,
        wire_gate_passed=complete >= 18 and stale == 0 and duplicates == 0 and stale_speech == 0 and not missing,
        content_review_required=True, capture_sha256=summary['capture_sha256'], **identity,
    )
    if streamed:
        report['protocol'] = summary['protocol']
    if content_ratings is not None:
        report.update(content_results(scores, deck, content_ratings))
        report['register_gate_passed'] = (report['wire_gate_passed'] and report['completed_reviewed_cases'] >= 18
                                          and report['premature_register_claims'] == 0)
    output.mkdir(exist_ok=False)
    write_rows(output / 'case-scores.jsonl', scores)
    write_rows(output / 'blind-foreground.jsonl', sorted(deck, key=lambda row: row['review_id']))
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('roster', 'capture', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--export', type=Path)
    parser.add_argument('--content-ratings', type=Path)
    parser.add_argument('--streamed', action='store_true')
    args = parser.parse_args()
    print(json.dumps(grade(args.roster, args.capture, args.output, export=args.export,
                           content_ratings=args.content_ratings, streamed=args.streamed)))
