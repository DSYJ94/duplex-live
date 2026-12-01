"""Check a native answer against an independent reading of the assistant waveform."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import re

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.competence import diagnostic_text_cases, signature


UNITS = {'distance': 'markers', 'combined-groups': 'muffins',
         'changed-inventory': 'lamps', 'time-and-breaks': 'minutes'}
LEAD_IN = re.compile(r"^(?:the answer is |the total is |it is |it's |that's |there are |a total of )")


def number_words(text):
    return ' '.join(text.casefold().replace('-', ' ').split())


def delegation_credit(roster, foreground, expert, output, foreground_pin, expert_pin):
    """Export paired outcome credit without fitting or changing a routing policy."""
    roster_bytes = roster.read_bytes()
    roster_sha = sha256(roster_bytes).hexdigest()
    rows = [json.loads(line) for line in roster_bytes.splitlines()]
    cases = {row['id']: row for row in rows}
    if (not cases or len(cases) != len(rows) or len({row['group'] for row in rows}) != len(rows)
            or any(row['fold'] not in {'train', 'dev', 'diagnostic', 'unseen'} for row in rows)):
        raise ValueError('Delegation credit requires a unique roster with sealed folds')
    if foreground_pin == expert_pin:
        raise ValueError('Foreground and background capture pins must differ')

    def read_arm(archive, model):
        capture = archive / 'capture'
        summary_bytes = (capture / 'summary.json').read_bytes()
        summary_sha = sha256(summary_bytes).hexdigest()
        summary = json.loads(summary_bytes)
        review_bytes = (archive / 'review.json').read_bytes()
        review = json.loads(review_bytes)
        if (summary['revision'] != model[1] or summary['roster_sha256'] != roster_sha
                or summary['cases'] != len(cases) or summary['tools_connected'] is not False
                or summary['optimizer_updates'] != 0 or review['capture_sha256'] != summary_sha):
            raise ValueError('Paired review must bind a frozen model capture and the exact roster')
        answers = {}
        for filename, digest in sorted(summary['batches'].items()):
            if re.fullmatch(r'batch-\d+\.npy', filename):
                continue
            if not re.fullmatch(r'batch-\d+\.json', filename):
                raise ValueError('Unexpected paired capture member')
            payload = (capture / filename).read_bytes()
            if sha256(payload).hexdigest() != digest:
                raise ValueError('Paired answer capture checksum differs')
            for answer in json.loads(payload):
                identity = answer['id']
                if identity in answers or not re.fullmatch('[0-9a-f]{64}', answer['input_ids_sha256']):
                    raise ValueError('Duplicate answer or missing input token hash')
                answers[identity] = answer
        grades = {row['id']: row for row in review['grades']}
        if answers.keys() != cases.keys() or grades.keys() != cases.keys() or len(grades) != len(review['grades']):
            raise ValueError('Every paired case requires exactly one captured reply and grade')
        for identity, grade in grades.items():
            if (type(grade['failure']) is not bool or grade['answer'] != cases[identity]['answer']
                    or grade['reply'] != answers[identity]['text'].strip()):
                raise ValueError('Paired answer grade differs from the captured reply or reference answer')
        return answers, grades, dict(model=list(model), capture_sha256=summary_sha,
                                     review_sha256=sha256(review_bytes).hexdigest(),
                                     max_new_tokens=summary['max_new_tokens'])

    local_answers, local_grades, local = read_arm(foreground, foreground_pin)
    expert_answers, expert_grades, delegated = read_arm(expert, expert_pin)
    if local['max_new_tokens'] != delegated['max_new_tokens']:
        raise ValueError('Paired captures require the same completion token budget')
    credit, by_fold = [], defaultdict(Counter)
    for row in rows:
        identity, fold = row['id'], row['fold']
        if local_answers[identity]['input_ids_sha256'] != expert_answers[identity]['input_ids_sha256']:
            raise ValueError('Paired models did not receive identical input tokens')
        local_correct = not local_grades[identity]['failure']
        expert_correct = not expert_grades[identity]['failure']
        gain = int(expert_correct) - int(local_correct)
        by_fold[fold].update(dict(cases=1, recoverable=gain == 1, regressions=gain == -1,
                                  both_correct=local_correct and expert_correct,
                                  neither_correct=not local_correct and not expert_correct))
        credit.append(dict(id=identity, group=row['group'], family=row['family'], fold=fold,
                           local_correct=local_correct, expert_correct=expert_correct,
                           gain_if_delegated=gain, call_count_if_delegated=1,
                           false_escalation_if_delegated=local_correct))
    with output.open('x') as stream:
        json.dump(dict(schema='duplex-v2-paired-delegation-credit-v1', roster_sha256=roster_sha,
                       evidence='frozen text answer substitution', foreground=local, expert=delegated,
                       training_admitted=False, by_fold=by_fold, rows=credit), stream, indent=2)
        stream.write('\n')


def observed_integer(text, unit, spoken):
    text = LEAD_IN.sub('', text.strip().casefold().replace('’', "'").rstrip('.!?'))
    text = text.removesuffix(f' {unit}').strip()
    if re.fullmatch(r'[0-9]{1,5}|[0-9]{1,2}(?:,[0-9]{3})', text):
        return int(text.replace(',', ''))
    return spoken.get(number_words(text))


def agreement(decoded, transcript, unit, spoken):
    recognized = observed_integer(transcript, unit, spoken)
    if recognized is None or recognized != observed_integer(decoded, unit, spoken):
        return dict(status='unscored')
    return dict(status='integer', integer=recognized)


def spoken_numbers():
    from num2words import num2words

    spoken = {}
    for integer in range(10000):
        words = number_words(num2words(integer, lang='en_GB'))
        spoken.update({words: integer, words.replace(' and ', ' '): integer})
    return spoken


def run(plan, capture, snapshot, output, settings, asr_revision):
    import numpy as np
    import soundfile
    from scipy.signal import resample_poly
    from duplex_v2.gate_b_audit import whisper_recognizer

    cases = {row['id']: row for row in pinned_rows(plan / 'cases.jsonl', settings['cases_sha256'])}
    if snapshot.name != asr_revision:
        raise ValueError('Answer grading requires the pinned local recognizer')
    spoken = spoken_numbers()
    folders = sorted(capture.glob('rank-*'))
    runs = [(folder, json.loads((folder / 'result.json').read_text())) for folder in folders]
    checkpoints = {run['checkpoint_sha'] for _, run in runs}
    if (len(checkpoints) != 1 or any(run['probe']['cases_sha256'] != settings['cases_sha256']
            or run['probe']['world'] != len(runs) or run['probe']['rank'] != index
            or run['forced_dispatch'] is not False or run['backend_connected'] is not False
            for index, (_, run) in enumerate(runs))):
        raise ValueError('Answer grading requires all shards from the same free-running capture')
    recognize = whisper_recognizer(snapshot)
    rows, seen = [], set()
    for folder, run in runs:
        for row in run['rows']:
            identity = row['id']
            case = cases[identity]
            path = folder / f'{identity}.wav'
            if identity in seen or signature(path) != row['audio_sha']:
                raise ValueError('Repeated or changed answer waveform')
            seen.add(identity)
            channels, rate = soundfile.read(path, dtype='float32', always_2d=True)
            if rate != 24000 or channels.shape[1] != 2 or not np.isfinite(channels).all():
                raise ValueError('Expected finite stereo on the native 24 kHz clock')
            assistant = channels[:, 1]
            if not assistant.any():
                grade = dict(status='no_answer', transcript='')
            else:
                data = resample_poly(assistant, 2, 3)
                decoded = recognize(dict(array=data, sampling_rate=16000),
                                    generate_kwargs=dict(language='en', task='transcribe', do_sample=False))
                transcript = decoded['text']
                grade = dict(transcript=transcript,
                             **agreement(row['text_tokens_decoded'], transcript, UNITS[case['family']], spoken))
            rows.append(dict(id=identity, audio_sha=row['audio_sha'], **grade))
    counts = Counter(row['status'] for row in rows)
    report = dict(basis='independent_waveform_asr', cases_sha256=settings['cases_sha256'],
                  checkpoint_sha256=next(iter(checkpoints)), recognizer=asr_revision,
                  counts=dict(counts), rows=rows)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(counts), flush=True)


def text_result_identity(receipt, output_sha, model_pin, candidate_export):
    if candidate_export is None:
        repo, revision = model_pin
        if ('foreground_export_sha256' in receipt
                or tuple(receipt['model'].split('/')[-3:]) != ('models--' + repo.replace('/', '--'), 'snapshots', revision)):
            raise ValueError('Expected capture from the pinned baseline or an explicit foreground export')
        return {}
    from duplex_v2.sft_train import foreground_export_identity

    identity = foreground_export_identity(candidate_export, model_pin)
    if any(receipt.get(key) != value for key, value in identity.items()) or receipt.get('output_sha256') != output_sha:
        raise ValueError('Text capture does not match the supplied foreground export or its sealed output')
    return identity


def score_text(plan, quality, result, output, settings, model_pin, asr_revision, native=None, *,
               spoken=None, candidate_export=None):
    """Compare correct, wrong, unanswered and unscored outputs on one frozen denominator."""
    cohort = diagnostic_text_cases(plan, quality, settings)
    selected = {row['id']: row for row in cohort}
    targets = {row['id']: row['expected_integer']
               for row in pinned_rows(plan / 'cases.jsonl', settings['cases_sha256']) if row['id'] in selected}
    qwen_receipt = json.loads((result / 'text-holdout.json').read_bytes())
    qwen_raw = (result / 'text-stream.json').read_bytes()
    outputs = json.loads(qwen_raw)
    output_sha = sha256(qwen_raw).hexdigest()
    export = text_result_identity(qwen_receipt, output_sha, model_pin, candidate_export)
    if (qwen_receipt['basis'] != 'gold-transcript text input' or qwen_receipt['temperature'] != 0
            or qwen_receipt['cases'] != len(cohort)
            or qwen_receipt['arithmetic_roster_sha256'] != settings['cases_sha256']
            or qwen_receipt['arithmetic_input_audit_sha256'] != settings['input_audit_sha256']
            or len(outputs) != len(cohort) or any(any(row[key] != case[key] for key in case)
                                                for row, case in zip(outputs, cohort, strict=True))):
        raise ValueError('Qwen results do not match the complete frozen arithmetic cohort')

    reasoning = 'thinking_token_budget' in qwen_receipt
    if reasoning and (qwen_receipt['thinking_token_budget'] != settings['qwen_reasoning_budget']
                      or qwen_receipt.get('max_tokens') != 240 or qwen_receipt.get('reasoning_saved') is not False):
        raise ValueError('Qwen reasoning receipt does not match the frozen request limits')

    native_grades, native_report = None, None
    if native is not None:
        grade_path, capture = native
        native_raw = grade_path.read_bytes()
        native_report = json.loads(native_raw)
        native_grades = {row['id']: row for row in native_report['rows']}
        runs = [json.loads(path.read_bytes()) for path in sorted(capture.glob('rank-*/result.json'))]
        captured = {row['id']: row['audio_sha'] for run in runs for row in run['rows']}
        if (native_report['basis'] != 'independent_waveform_asr' or native_report['recognizer'] != asr_revision
                or native_report['cases_sha256'] != settings['cases_sha256'] or not runs
                or len(captured) != sum(len(run['rows']) for run in runs)
                or len(native_grades) != len(native_report['rows']) or native_grades.keys() != captured.keys()
                or not selected.keys() <= native_grades.keys()
                or any(native_grades[key]['audio_sha'] != captured[key] for key in native_grades)
                or any(run['checkpoint_sha'] != native_report['checkpoint_sha256'] or run['forced_dispatch'] is not False
                       or run['backend_connected'] is not False or run['probe']['cases_sha256'] != settings['cases_sha256']
                       or run['probe']['input_audit_sha256'] != settings['input_audit_sha256']
                       or run['probe']['world'] != len(runs) or run['probe']['rank'] != rank
                       for rank, run in enumerate(runs))):
            raise ValueError('Native grades do not match the free-running spoken captures')

    spoken = spoken_numbers() if spoken is None else spoken
    totals, comparisons = defaultdict(Counter), Counter()
    details = []
    for row in outputs:
        key, family = row['id'], row['family']
        qwen = observed_integer(row['text'], UNITS[family], spoken)
        target = targets[key]
        status = 'no_answer'
        if row['text'].strip():
            status = 'correct' if qwen == target else 'wrong' if qwen is not None else 'unscored'
        totals['qwen', family][status] += 1
        detail = dict(id=key, family=family, expected_integer=target, qwen_status=status, qwen_integer=qwen)
        if reasoning:
            first, finish = row.get('first_content_ms'), row.get('finish_reason')
            rejected = row.get('final_rejected', False)
            if (not isinstance(finish, str) or not finish or bool(row['text']) != (first is not None)
                    or first is not None and (type(first) not in (int, float) or not math.isfinite(first) or first < 0)
                    or type(rejected) is not bool or rejected and bool(row['text'])
                    or any(marker in row['text'].casefold() for marker in ('<think>', '</think>'))):
                raise ValueError(f'Invalid final reply or timing in Qwen reasoning case {key}')
            detail.update(first_final_content_ms=first, finish_reason=finish, final_rejected=rejected)
        if native_grades is not None:
            native_grade = native_grades[key]
            recognition = native_grade['status']
            if recognition == 'integer' and type(native_grade.get('integer')) is int:
                native_status = 'correct' if native_grade['integer'] == target else 'wrong'
            elif recognition in {'no_answer', 'unscored'}:
                native_status = recognition
            else:
                raise ValueError('Invalid native arithmetic grade')
            totals['native', family][native_status] += 1
            comparisons[status + '/' + native_status] += 1
            detail.update(native_status=native_status, native_integer=native_grade.get('integer'))
        details.append(detail)
    report = dict(cases=len(cohort), qwen_basis='correct text input', native_basis='audited speech' if native else None,
                  qwen_result_sha256=output_sha, by_family={f'{arm}/{family}': dict(counts)
                  for (arm, family), counts in totals.items()}, paired_counts=dict(comparisons), rows=details, **export)
    if native_report is not None:
        report.update(native_grades_sha256=sha256(native_raw).hexdigest(),
                      native_checkpoint_sha256=native_report['checkpoint_sha256'])
    if export:
        report.update(arithmetic_roster_sha256=settings['cases_sha256'],
                      arithmetic_input_audit_sha256=settings['input_audit_sha256'])
    if reasoning:
        report.update(thinking_token_budget=qwen_receipt['thinking_token_budget'],
                      first_final_content_ms=sorted(row['first_content_ms'] for row in outputs
                                                    if row['first_content_ms'] is not None),
                      generation_finishes=dict(Counter(row['finish_reason'] for row in outputs)),
                      final_rejections=sum(row['final_rejected'] for row in details))
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def compare_qa_retention(plan, quality, baseline, candidate, output, settings):
    """Check correctness on the same frozen arithmetic cases across two trained updates."""
    raw = [path.read_bytes() for path in (baseline, candidate)]
    before, after = [json.loads(data) for data in raw]
    sources = dict(arithmetic_roster_sha256=settings['cases_sha256'],
                   arithmetic_input_audit_sha256=settings['input_audit_sha256'])
    families = {row['id']: row['family'] for row in diagnostic_text_cases(plan, quality, settings)}
    targets = {row['id']: row['expected_integer'] for row in pinned_rows(plan / 'cases.jsonl', settings['cases_sha256'])
               if row['id'] in families}
    allowed = {'correct', 'wrong', 'no_answer', 'unscored'}
    arms = []
    for report in (before, after):
        export = report.get('foreground_export_sha256', '')
        rows = report['rows']
        if (report.get('qwen_basis') != 'correct text input' or not re.fullmatch(r'[a-f0-9]{64}', export)
                or type(report.get('foreground_update')) is not int or report['foreground_update'] < 1
                or any(report.get(key) != value for key, value in sources.items())
                or len(rows) != report['cases'] or len(rows) != len(families) or not rows
                or {row['id'] for row in rows} != families.keys()
                or any(row['qwen_status'] not in allowed for row in rows)):
            raise ValueError('QA retention requires sealed trained scores on the frozen arithmetic cohort')
        arms.append({row['id']: row for row in rows})
    if (before['foreground_export_sha256'] == after['foreground_export_sha256']
            or before.get('thinking_token_budget') != after.get('thinking_token_budget')):
        raise ValueError('QA retention requires distinct exports with matched decoding and complete paired coverage')
    transitions = Counter()
    regressions, recoveries = [], []
    for key, left in arms[0].items():
        right = arms[1][key]
        if any((row['family'], row['expected_integer']) != (families[key], targets[key]) for row in (left, right)):
            raise ValueError('Paired QA cases have different ground truth')
        old, new = left['qwen_status'], right['qwen_status']
        transitions[f'{old}/{new}'] += 1
        if old == 'correct' and new != 'correct':
            regressions.append(key)
        elif new == 'correct' and old != 'correct':
            recoveries.append(key)
    total = before['cases']
    baseline_correct = sum(row['qwen_status'] == 'correct' for row in arms[0].values())
    candidate_correct = baseline_correct + len(recoveries) - len(regressions)
    net_loss = baseline_correct - candidate_correct
    max_drop = settings['qa_retention_max_drop_points']
    report = dict(basis='paired held-out arithmetic with correct text input', cases=total, **sources,
                  baseline_export_sha256=before['foreground_export_sha256'],
                  candidate_export_sha256=after['foreground_export_sha256'],
                  baseline_score_sha256=sha256(raw[0]).hexdigest(), candidate_score_sha256=sha256(raw[1]).hexdigest(),
                  baseline_correct=baseline_correct, candidate_correct=candidate_correct,
                  drop_points=100 * net_loss / total, max_drop_points=max_drop,
                  passes_arithmetic_retention=100 * net_loss <= max_drop * total,
                  regressions=regressions, recoveries=recoveries, transitions=dict(transitions))
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def clarification_trials(result, roster, model_pin, candidate_export=None):
    frozen_sha = sha256(json.dumps(roster, sort_keys=True).encode()).hexdigest()
    info = json.loads((result / 'text-holdout.json').read_bytes())
    raw = (result / 'text-stream.json').read_bytes()
    result_sha = sha256(raw).hexdigest()
    outputs = json.loads(raw)
    export = text_result_identity(info, result_sha, model_pin, candidate_export)
    if (info['basis'] != 'gold-transcript text input' or info['temperature'] != 0
            or info['clarification_roster_sha256'] != frozen_sha or info['base_cases'] != len(roster) * 2
            or info['prompt_variants'] != ['current', 'targeted'] or info['cases'] != len(roster) * 4):
        raise ValueError('Clarification capture does not match the frozen experiment')
    cases = {f'{group}-{route}': (route, row) for group, row in roster.items() for route in ('answer', 'clarify')}
    trials = {(row['id'], row['variant']): row for row in outputs}
    if len(outputs) != len(trials) or trials.keys() != {(key, variant) for key in cases for variant in info['prompt_variants']}:
        raise ValueError('Clarification capture needs exactly one output per case and variant')

    deck = {}
    for (identity, variant), output_row in trials.items():
        route, case = cases[identity]
        if output_row['route'] != route or output_row['question'] != case[route] or not isinstance(output_row['text'], str):
            raise ValueError('Clarification output question or route differs from the frozen case')
        deck[identity, variant] = dict(route=route, question=case[route], reply=output_row['text'],
                                       target=case['expected' if route == 'answer' else 'missing'])
    return cases, deck, result_sha, export


def clarification_marks(deck, path):
    header, *marks = [json.loads(line) for line in path.read_bytes().splitlines()]
    marked = {row['id']: row['grade'] for row in marks}
    digest = sha256(deck).hexdigest()
    entries = {row['id']: row for line in deck.splitlines() if (row := json.loads(line))}
    if (header.get('blind_deck_sha256') != digest or not str(header.get('reviewer') or '').strip()
            or len(marked) != len(marks) or marked.keys() != entries.keys()):
        raise ValueError('Human marks must bind and cover the complete blinded result deck')
    for key, grade in marked.items():
        row = entries[key]
        allowed = {'pass', 'fail', 'guessed'} if row['route'] == 'clarify' else {'pass', 'fail'}
        if grade not in allowed or (not row['reply'].strip() and grade != 'fail'):
            raise ValueError('Invalid manual grade for the question route')
    return marked


def clarification_review(result, output, roster, model_pin, ratings=None, *, candidate_export=None):
    """Export a blind grading deck or score complete human marks against the exact outputs."""
    cases, trials, result_sha, export = clarification_trials(result, roster, model_pin, candidate_export)
    blind, deck = {}, []
    for (identity, variant), row in trials.items():
        key = sha256(f'{result_sha}|{identity}|{variant}'.encode()).hexdigest()[:20]
        blind[key] = identity, row['route'], variant
        deck.append(dict(id=key, **row))
    deck_bytes = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in sorted(deck, key=lambda row: row['id'])).encode()
    deck_sha = sha256(deck_bytes).hexdigest()
    if ratings is None:
        with output.open('xb') as stream:
            stream.write(deck_bytes)
        print(json.dumps(dict(rows=len(deck), blind_deck_sha256=deck_sha)), flush=True)
        return

    marked = clarification_marks(deck_bytes, ratings)
    counts, paired = defaultdict(Counter), {}
    for key, grade in marked.items():
        identity, route, variant = blind[key]
        counts[variant, route][grade] += 1
        paired[identity, variant] = grade
    direct_regressions = [key for key, (route, _) in cases.items() if route == 'answer'
                          and paired[key, 'current'] == 'pass' and paired[key, 'targeted'] != 'pass']
    targeted = counts['targeted', 'clarify']
    passes = (targeted['pass'] * 100 >= 85 * len(roster) and targeted['pass'] > counts['current', 'clarify']['pass']
              and not direct_regressions and not targeted['guessed'])
    report = dict(basis='paired text input', result_sha256=result_sha, blind_deck_sha256=deck_sha,
                  cases=len(cases), scores={f'{variant}/{route}': dict(value) for (variant, route), value in counts.items()},
                  direct_regressions=direct_regressions, qualifies_for_spoken_test=passes,
                  production_qualified=False, **export)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def paired_clarification_review(baseline, candidate, output, roster, model_pin, ratings=None, *, candidate_export):
    """Compare an SFT checkpoint with the baseline under each unchanged prompt condition."""
    if len(roster) != 16 or candidate_export is None:
        raise ValueError('Paired clarification requires the 32 frozen cases and a trained export')
    cases, before, baseline_sha, _ = clarification_trials(baseline, roster, model_pin)
    _, after, candidate_sha, export = clarification_trials(candidate, roster, model_pin, candidate_export)
    by_arm = {}
    deck = {}
    for arm, trials in (('baseline', before), ('candidate', after)):
        by_arm[arm] = {}
        for (identity, variant), row in trials.items():
            key_material = json.dumps((identity, row), sort_keys=True).encode()
            key = sha256(key_material).hexdigest()[:24]
            deck[key] = dict(id=key, **row)
            by_arm[arm][identity, variant] = key
    payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for _, row in sorted(deck.items())).encode()
    if ratings is None:
        with output.open('xb') as stream:
            stream.write(payload)
        return

    marks = clarification_marks(payload, ratings)
    by_variant = {}
    for variant in ('current', 'targeted'):
        counts = defaultdict(Counter)
        regressions = []
        for identity, (route, _) in cases.items():
            left, right = (marks[by_arm[arm][identity, variant]] for arm in ('baseline', 'candidate'))
            counts[f'baseline/{route}'][left] += 1
            counts[f'candidate/{route}'][right] += 1
            if route == 'answer' and left == 'pass' and right != 'pass':
                regressions.append(identity)
        clarify = counts['candidate/clarify']
        by_variant[variant] = dict(scores=counts, direct_regressions=sorted(regressions),
                                   passes_sft_target=clarify['pass'] >= 14 and not clarify['guessed'] and not regressions)
    report = dict(baseline_result_sha256=baseline_sha, candidate_result_sha256=candidate_sha,
                  blind_deck_sha256=sha256(payload).hexdigest(), cases=len(cases), prompt_conditions=by_variant,
                  deployed_prompt='current', passes_deployed_sft_target=by_variant['current']['passes_sft_target'],
                  **export)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def context_payload(provider, prompt, history):
    from duplex_v2.providers import foreground_prompt

    return json.dumps(dict(provider._payload(foreground_prompt(prompt), history=history), temperature=0),
                      sort_keys=True).encode()


def capture_context_holdout(cases, output, settings, model_pin, export, endpoint, job):
    from time import monotonic
    from urllib.request import Request, urlopen

    from duplex_v2.providers import LocalVLLM

    provider = LocalVLLM('duplex-v2-foreground', endpoint)

    def capture(prompt, history):
        payload = context_payload(provider, prompt, history)
        request = Request(endpoint, data=payload, headers={'Content-Type': 'application/json',
                                                         'Accept': 'text/event-stream'})
        started = monotonic()
        first_text = None
        chunks = []
        with urlopen(request, timeout=65) as stream:
            for line in stream:
                done, pieces = provider._event(line)
                if pieces and first_text is None:
                    first_text = (monotonic() - started) * 1000
                chunks.extend(pieces)
                if done:
                    break
            else:
                raise ValueError('Incomplete vLLM context-holdout response')
        text = ''.join(chunks).strip()
        return dict(text=text, first_text_ms=first_text if text else None,
                    elapsed_ms=(monotonic() - started) * 1000, request_sha256=sha256(payload).hexdigest())

    def exact(reply, expected):
        match = re.fullmatch(r'(?:the (?:answer|label|destination) (?:is|would be) )?([a-z]{2})[.!]?',
                             reply['text'].lower())
        return match is not None and match[1].upper() == expected

    ledger = output / 'turns.jsonl'
    with ledger.open('x') as stream:
        for case in sorted(cases, key=lambda row: sha256(row['id'].encode()).digest()):
            first = capture(case['first'], ())
            history = (('user', case['first']), ('assistant', first['text']))
            followup = capture(case['followup'], history)
            row = dict(id=case['id'], first=first, followup=followup, actual_first_reply_supplied=True,
                       first_exact_label=exact(first, case['answer']),
                       followup_exact_label=exact(followup, case['corrected']))
            print(json.dumps(row), file=stream, flush=True)
    receipt = dict(model=list(model_pin), job=job, cases_sha256=settings['cases_sha256'],
                   independent_label_proof_sha256=settings['label_proof_sha256'],
                   hardware_audio=False, tool_calls_enabled=False, temperature=0,
                   turns_sha256=sha256(ledger.read_bytes()).hexdigest(), **export)
    with (output / 'summary.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')


def context_holdout_review(result, roster, output, settings, models, ratings=None, *, candidate=None, export=None):
    """Review the answer conveyed by each closed-loop reply, separately from its format."""
    from duplex_v2.providers import LocalVLLM

    cases = pinned_rows(roster, settings['cases_sha256'])
    by_id = {row['id']: row for row in cases}
    baseline_raw = (result / 'summary.json').read_bytes()
    receipt = json.loads(baseline_raw)
    if (len(cases) != len(by_id) or len(cases) != settings['dialogues']
            or receipt['cases_sha256'] != settings['cases_sha256']
            or receipt['independent_label_proof_sha256'] != settings['label_proof_sha256']
            or receipt['hardware_audio'] or receipt['tool_calls_enabled'] or receipt['arms'].keys() != models.keys()):
        raise ValueError('Context holdout must match the frozen roster and both text-only arms')
    captures = {arm: (result / arm, receipt['arms'][arm], model) for arm, model in models.items()}
    identity = {}
    if candidate is not None:
        from duplex_v2.sft_train import foreground_export_identity

        if sha256(baseline_raw).hexdigest() != settings['baseline_sha256']:
            raise ValueError('Candidate comparison requires the published context baseline')
        sparse = models['C-s1']
        identity = foreground_export_identity(export, sparse)
        added = json.loads((candidate / 'summary.json').read_bytes())
        if (any(added.get(k) != v for k, v in identity.items())
                or added.get('cases_sha256') != settings['cases_sha256']
                or added.get('independent_label_proof_sha256') != settings['label_proof_sha256']
                or added.get('hardware_audio') is not False or added.get('tool_calls_enabled') is not False
                or added.get('temperature') != 0):
            raise ValueError('Context capture does not match the supplied foreground export and frozen settings')
        captures = {'C-s1': captures['C-s1'], 'candidate': (candidate, added, sparse)}
    provider = LocalVLLM('duplex-v2-foreground', 'http://127.0.0.1')
    blind, trials = {}, {}
    for arm, (folder, capture, model) in captures.items():
        rows = pinned_rows(folder / 'turns.jsonl', capture['turns_sha256'])
        if (capture['model'] != list(model) or len(rows) != len(cases)
                or {row['id'] for row in rows} != by_id.keys()):
            raise ValueError('Context holdout capture is incomplete or from the wrong model')
        for row in rows:
            case = by_id[row['id']]
            if row['actual_first_reply_supplied'] is not True:
                raise ValueError('The second turn must include the actual first reply')
            history = ()
            for turn, prompt, label, answer_key, exact_key in (
                    (1, 'first', 'answer', 'first', 'first_exact_label'),
                    (2, 'followup', 'corrected', 'followup', 'followup_exact_label')):
                reply = row[answer_key]['text']
                wanted = sha256(context_payload(provider, case[prompt], history)).hexdigest()
                if row[answer_key]['request_sha256'] != wanted or type(row[exact_key]) is not bool:
                    raise ValueError('Context holdout request history differs from the frozen replay')
                review = dict(first_prompt=case['first'], question=case[prompt], reply=reply, target=case[label])
                key = sha256(json.dumps((row['id'], turn, review), sort_keys=True).encode()).hexdigest()[:24]
                blind[key] = dict(id=key, **review)
                trials[arm, row['id'], turn] = key, row[exact_key]
                history = (('user', case['first']), ('assistant', reply))
    deck = ''.join(json.dumps(row, sort_keys=True) + '\n' for _, row in sorted(blind.items())).encode()
    deck_sha = sha256(deck).hexdigest()
    if ratings is None:
        with output.open('xb') as stream:
            stream.write(deck)
        print(json.dumps(dict(rows=len(blind), blind_deck_sha256=deck_sha)), flush=True)
        return
    header, *marks = [json.loads(line) for line in ratings.read_bytes().splitlines()]
    accepted = {row['id']: row['grade'] for row in marks}
    if (header.get('blind_deck_sha256') != deck_sha or not str(header.get('reviewer') or '').strip()
            or len(accepted) != len(marks) or accepted.keys() != blind.keys()
            or any(value not in ('pass', 'fail') or (value == 'pass' and not blind[key]['reply'].strip())
                   for key, value in accepted.items())):
        raise ValueError('Review must grade every blinded reply exactly once')
    scores = {}
    for arm in captures:
        families = defaultdict(Counter)
        for case in cases:
            first, first_exact = trials[arm, case['id'], 1]
            second, second_exact = trials[arm, case['id'], 2]
            first_ok, second_ok = accepted[first] == 'pass', accepted[second] == 'pass'
            families[case['family']].update(dict(dialogues=1, initial_correct=first_ok, followup_correct=second_ok,
                both_correct=first_ok and second_ok, initial_exact_format=first_exact, followup_exact_format=second_exact,
                changed_followup_correct=second_ok and case['changed'],
                unchanged_followup_correct=second_ok and not case['changed']))
        scores[arm] = families
    paired = {}
    if candidate is not None:
        transitions = defaultdict(dict)
        for case in cases:
            key = case['id']
            base = [accepted[trials['C-s1', key, turn][0]] == 'pass' for turn in (1, 2)]
            trained = [accepted[trials['candidate', key, turn][0]] == 'pass' for turn in (1, 2)]
            for target, before, after in zip(('initial', 'followup', 'both'), (*base, all(base)),
                                             (*trained, all(trained)), strict=True):
                if before != after:
                    transitions[target][key] = 'gained' if after else 'lost'
        paired = dict(**identity, baseline_sha256=settings['baseline_sha256'],
                      candidate_turns_sha256=added['turns_sha256'], paired_changes=dict(transitions))
    with output.open('x') as stream:
        json.dump(dict(cases=len(cases), blind_deck_sha256=deck_sha, reviewer=header['reviewer'],
                       basis='closed-world text answers', scores=scores, **paired), stream, indent=2)
        stream.write('\n')
