"""Audit a deployed-prompt capture and prepare blinded text grades."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.competence_grade import UNITS, observed_integer, spoken_numbers
from duplex_v2.foreground_contract import MAX_HOLD_MS, PROBE_PAUSE_MS, SYSTEM, request_sha256
from duplex_v2.live_contract_eval import CONFIG, frozen_cases
from duplex_v2.providers import LocalVLLM
from duplex_v2.retention import file_hash
from duplex_v2.sft_train import foreground_export_identity


RETRY = {'wait', 'backchannel', 'invalid_stream', 'empty'}
MODES = RETRY | {'answer', 'unexpected_tool'}


def verify_turns(case, turns, provider):
    prompts = case['prompts']
    if len(prompts) != len(turns):
        raise ValueError('Missing or extra turns in ' + case['id'])
    history = []
    for prompt, turn in zip(prompts, turns, strict=True):
        probes = turn['probes']
        pauses = [PROBE_PAUSE_MS]
        if probes and probes[0]['mode'] in RETRY:
            pauses.append(MAX_HOLD_MS)
        if [probe['pause_ms'] for probe in probes] != pauses:
            raise ValueError('Unexpected retry sequence in ' + case['id'])
        for probe, pause in zip(probes, pauses, strict=True):
            mode, reply = probe['mode'], probe['text']
            request = provider.foreground_turn_payload(prompt, pause_ms=pause, history=history)
            if (mode not in MODES or not isinstance(reply, str) or reply != reply.strip()
                    or mode == 'answer' and not reply
                    or mode == 'backchannel' and not 0 < len(reply) <= 48
                    or probe['request_sha256'] != request_sha256(request)):
                raise ValueError('Invalid action or request digest in ' + case['id'])
        final = probes[-1]
        reply = final['text'] if final['mode'] == 'answer' else ''
        if turn['reply'] != reply:
            raise ValueError('Committed reply differs from captured stream in ' + case['id'])
        history.append(dict(role='user', content=prompt))
        if reply:
            history.append(dict(role='assistant', content=reply))


def reviewed_content(deck, payload, index, ratings):
    raw = ratings.read_bytes()
    header, *marks = [json.loads(line) for line in raw.splitlines()]
    reviewer = header.get('reviewer')
    verdicts = {row['id']: row['grade'] for row in marks}
    if (header.get('blind_deck_sha256') != sha256(payload).hexdigest()
            or not isinstance(reviewer, str) or not reviewer.strip() or len(verdicts) != len(marks)
            or verdicts.keys() != index.keys()):
        raise ValueError('Expected exactly one independent grade per row of this blind deck')
    clarification, context = defaultdict(Counter), defaultdict(dict)
    for row in deck:
        key = row['id']
        grade = verdicts[key]
        clarify = row.get('route') == 'clarify'
        allowed = {'pass', 'fail', 'guessed'} if clarify else {'pass', 'fail'}
        if grade not in allowed or not row['reply'] and grade != 'fail':
            raise ValueError('Invalid blind grade for the recorded reply')
        case_id, turn = index[key]
        if row['lane'] == 'clarification':
            clarification[row['route']][grade] += 1
        else:
            context[case_id][turn] = grade == 'pass'
    return dict(content_reviewed=True, reviewer=reviewer, review_sha256=sha256(raw).hexdigest(),
                clarification=dict(clarification), context=dict(
                    dialogues=len(context), first_correct=sum(turns[0] for turns in context.values()),
                    followup_correct=sum(turns[1] for turns in context.values()),
                    both_correct=sum(turns[0] and turns[1] for turns in context.values())))


def prepare(result, model, arithmetic, speech_audit, context, proof, output, ratings=None):
    receipt = json.loads((result / 'summary.json').read_bytes())
    identity = foreground_export_identity(model, CONFIG['assets']['C-s1'])
    numeric, context_settings = CONFIG['competence_probe'], CONFIG['context_holdout']
    cases = frozen_cases(arithmetic, speech_audit, context, proof)
    required = dict(
        schema='duplex-v2-deployed-gold-text-v1', **identity,
        cases=dict(Counter(case['lane'] for case in cases)),
        prompt_sha256=sha256(SYSTEM.encode()).hexdigest(),
        arithmetic_sha256=numeric['cases_sha256'], arithmetic_audit_sha256=numeric['input_audit_sha256'],
        context_sha256=context_settings['cases_sha256'], context_proof_sha256=context_settings['label_proof_sha256'],
        content_reviewed=False, measured_audio=False, promotion_gate=False,
    )
    if any(receipt.get(key) != expected for key, expected in required.items()):
        raise ValueError('Expected a deployed capture from the exact export and frozen inputs')
    rows = pinned_rows(result / 'turns.jsonl', receipt['turns_sha256'])
    if len(rows) != len(cases):
        raise ValueError('Incomplete deployed capture')
    provider = LocalVLLM('duplex-v2-foreground', 'http://127.0.0.1')
    actions = Counter()
    for case, row in zip(cases, rows, strict=True):
        if {key: value for key, value in row.items() if key != 'turns'} != case:
            raise ValueError('Unexpected prompt or row order in deployed capture')
        verify_turns(case, row['turns'], provider)
        actions.update(f'{case["lane"]}:{turn["probes"][0]["mode"]}' for turn in row['turns'])
    if actions != receipt['initial_actions']:
        raise ValueError('Initial action totals differ from the deployed capture')

    integers = {row['id']: row['expected_integer']
                for row in pinned_rows(arithmetic / 'cases.jsonl', numeric['cases_sha256'])}
    contexts = {row['id']: row for row in pinned_rows(context, context_settings['cases_sha256'])}
    clarifications = {f'{key}-{route}': row for key, row in CONFIG['clarification_check'].items()
                      for route in ('answer', 'clarify')}
    spoken = spoken_numbers()
    grades, deck = [], []
    blind_index = {}
    for row in rows:
        lane, key = row['lane'], row['id']
        replies = [turn['reply'] for turn in row['turns']]
        if lane == 'arithmetic':
            reply = replies[0]
            observed = observed_integer(reply, UNITS[row['family']], spoken)
            status = 'no_answer' if not reply else 'unscored' if observed is None else (
                'correct' if observed == integers[key] else 'wrong')
            grades.append(dict(id=key, family=row['family'], expected=integers[key], observed=observed, status=status))
            continue
        for index, (prompt, reply) in enumerate(zip(row['prompts'], replies, strict=True)):
            blind_id = sha256(f'{receipt["turns_sha256"]}|{lane}|{key}|{index}'.encode()).hexdigest()[:24]
            blind_index[blind_id] = key, index
            if lane == 'context':
                target = contexts[key]['answer' if index == 0 else 'corrected']
                evidence = dict(history=[] if index == 0 else [
                    dict(question=row['prompts'][0], reply=replies[0])])
            else:
                route = row['route']
                target = clarifications[key]['expected' if route == 'answer' else 'missing']
                evidence = dict(route=route)
            deck.append(dict(id=blind_id, lane=lane, question=prompt, reply=reply, target=target, **evidence))
    payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                      for row in sorted(deck, key=lambda row: row['id'])).encode()
    reviewed = reviewed_content(deck, payload, blind_index, ratings) if ratings is not None else {}
    output.mkdir(mode=0o700)
    path = output / 'blind.jsonl'
    path.write_bytes(payload)
    report = dict(**required, capture_summary_sha256=file_hash(result / 'summary.json'),
                  turns_sha256=receipt['turns_sha256'], initial_actions=actions, blind_deck_sha256=file_hash(path),
                  blind_rows=dict(Counter(row['lane'] for row in deck)),
                  arithmetic=dict(Counter(row['status'] for row in grades)), arithmetic_rows=grades)
    report.update(reviewed)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('result', 'model', 'arithmetic', 'speech_audit', 'context', 'proof', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--ratings', type=Path, help='Independent JSONL marks for the freshly reconstructed deck')
    report = prepare(**vars(parser.parse_args()))
    print(json.dumps({key: value for key, value in report.items() if key != 'arithmetic_rows'}), flush=True)


if __name__ == '__main__':
    main()
