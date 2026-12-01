"""Fit and evaluate an arithmetic local-failure readout from reviewed native answers."""
from collections import Counter
import json
from math import floor

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.ami_endpoint import logistic_coefficients
from duplex_v2.competence import signature


def fit(rows, settings):
    import numpy as np
    from scipy.special import expit

    groups = [row['group'] for row in rows]
    if len(set(groups)) != len(groups) or any(row['fold'] not in settings['min_per_class'] for row in rows):
        raise ValueError('Probe examples must have unique groups in the sealed folds')
    false_limit, penalty = settings['max_false_escalation'], settings['penalty']
    if not 0 <= false_limit < 1 or penalty <= 0:
        raise ValueError('Invalid probe objective')

    datasets = {}
    for fold, minimum in settings['min_per_class'].items():
        chosen = [row for row in rows if row['fold'] == fold]
        features = np.asarray([row['feature'] for row in chosen], dtype='float64')
        failures = np.asarray([row['failure'] for row in chosen], dtype=bool)
        native = np.asarray([row['native_requested'] for row in chosen], dtype=bool)
        if (features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all()
                or min(failures.sum(), (~failures).sum()) < minimum):
            raise ValueError(f'Insufficient independently scored successes or failures in {fold}')
        datasets[fold] = (features, failures, native)

    train_x, train_y, _ = datasets['train']
    weight, bias = logistic_coefficients(train_x, train_y, penalty)
    dev_x, dev_y, _ = datasets['dev']
    dev_p = expit(dev_x @ weight + bias)
    successes = np.sort(dev_p[~dev_y])
    # Compare strictly greater than tau. Ties at the boundary keep the decision local.
    allowed = floor(len(successes) * false_limit)
    threshold = float(successes[-1 - allowed])

    def decisions(decision, failure):
        return dict(escalations=int(decision.sum()), local_failures_flagged=int((decision & failure).sum()),
                    false_escalations=int((decision & ~failure).sum()),
                    false_escalation_rate=float((decision & ~failure).sum() / (~failure).sum()))

    measurements = {}
    for fold, (features, failure, native) in datasets.items():
        probabilities = expit(features @ weight + bias)
        actions = probabilities > threshold
        positive = probabilities[failure, None]
        negative = probabilities[None, ~failure]
        measurements[fold] = dict(cases=len(failure), local_failures=int(failure.sum()),
            roc_auc=float((positive > negative).mean() + .5 * (positive == negative).mean()),
            brier=float(np.mean((probabilities - failure) ** 2)),
            operating_point=decisions(actions, failure), native_ret=decisions(native, failure),
            local_only=decisions(np.zeros(len(failure), dtype=bool), failure),
            matched_budget_random=dict(expected_failures_flagged=float(actions.sum() * failure.mean()),
                                       expected_false_escalations=float(actions.sum() * (~failure).mean())))
    return dict(weight=weight.tolist(), bias=bias, threshold_probability=threshold), measurements


def training_rows(plan, capture, reviewed_answers, settings, checkpoint_sha):
    import torch

    cases = pinned_rows(plan / 'cases.jsonl', settings['cases_sha256'])
    by_id = {row['id']: row for row in cases}
    review = json.loads(reviewed_answers.read_text())
    grades = {row['id']: row for row in review['rows']}
    if (review['cases_sha256'] != settings['cases_sha256'] or review['checkpoint_sha256'] != checkpoint_sha
            or review['basis'] not in ('independent_waveform_asr', 'audible_review')
            or (review['basis'] == 'independent_waveform_asr' and review.get('recognizer') != settings['asr_revision'])
            or len(grades) != len(review['rows']) or not grades.keys() <= by_id.keys()):
        raise ValueError('Answer reviews must identify an independent waveform check on the exact checkpoint and roster')

    observed, excluded, rows, identities, coverage = set(), set(), [], {}, Counter()
    for index, folder in enumerate(sorted(capture.glob('rank-*'))):
        path = folder / 'result.json'
        run = json.loads(path.read_text())
        proof = run['probe']
        if (run['checkpoint_sha'] != checkpoint_sha or run['forced_dispatch'] is not False
                or run['backend_connected'] is not False or run['optimizer_updates'] != 0
                or run['engine']['strict_load'] is not True or run['engine']['all_weights_frozen'] is not True
                or proof['cases_sha256'] != settings['cases_sha256'] or proof['rank'] != index
                or not 0 <= index < proof['world']
                or folder.name != f'rank-{index:02d}'):
            raise ValueError('Unexpected native source for readout fitting')
        identity = (proof['world'], run['voice_sha'], proof['input_audit_sha256'], proof['audio_render_sha256'])
        identities[folder.name] = (identity, signature(path))
        feature_path = folder / 'probe-features.pt'
        if signature(feature_path) != proof['sha256']:
            raise ValueError('Probe feature archive differs from the replay')
        bundle = torch.load(feature_path, map_location='cpu', weights_only=True)
        features = bundle['features']
        if (bundle['case_roster_sha'] != settings['cases_sha256'] or bundle['checkpoint_sha'] != checkpoint_sha
                or bundle['input_audit_sha'] != proof['input_audit_sha256']
                or len(features) != proof['captured']
                or set(features) != {row['id'] for row in run['rows'] if row['eligible_read_point']}):
            raise ValueError('Probe readout roster differs from the feature archive')
        case_rank = {row['id'] for row in cases[index::proof['world']]}
        excluded_rank = {row['id'] for row in proof['excluded']}
        observed_rank = {row['id'] for row in run['rows']}
        if (case_rank != excluded_rank | observed_rank or excluded_rank & observed_rank
                or not observed_rank <= grades.keys()
                or len(observed_rank) != len(run['rows']) or len(excluded_rank) != len(proof['excluded'])):
            raise ValueError('Probe shard case coverage differs from the roster')
        observed.update(observed_rank)
        excluded.update(excluded_rank)
        for row in run['rows']:
            case = by_id[row['id']]
            grade = grades[row['id']]
            if (row['fold'] != case['fold'] or row['group'] != case['group'] or row['audio_sha'] != grade['audio_sha']
                    or signature(folder / f'{row["id"]}.wav') != row['audio_sha']
                    or grade['status'] not in ('integer', 'no_answer', 'unscored')):
                raise ValueError('Probe grade does not bind to the captured answer')
            status = grade['status']
            if status == 'integer' and type(grade.get('integer')) is not int:
                raise ValueError('An integer grade requires the actually observed number')
            if status == 'unscored':
                coverage['answer_unscored'] += 1
                continue
            coverage['answer_scored'] += 1
            if row['id'] not in features:
                coverage['read_point_ineligible'] += 1
                continue
            failure = status == 'no_answer' or grade['integer'] != case['expected_integer']
            rows.append(dict(id=row['id'], fold=case['fold'], group=case['group'], failure=failure,
                             feature=features[row['id']].numpy(), native_requested=bool(row['native_ret_frames'])))

    common = {entry[0] for entry in identities.values()}
    if len(common) != 1 or next(iter(common))[0] != len(identities):
        raise ValueError('Incomplete or mixed-identity probe capture')
    if observed != grades.keys() or excluded & observed or observed | excluded != by_id.keys():
        raise ValueError('Independent reviews must cover every observed case exactly once')
    coverage['input_excluded'] = len(excluded)
    coverage['fit_or_eval_rows'] = len(rows)
    return rows, dict(coverage), {name: entry[1] for name, entry in identities.items()}


def run(plan, capture, reviews, output, settings, checkpoint_sha):
    rows, coverage, receipts = training_rows(plan, capture, reviews, settings, checkpoint_sha)
    coefficients, measurements = fit(rows, settings)
    report = dict(coefficients=coefficients, measurements=measurements, coverage=coverage,
                  cases_sha256=settings['cases_sha256'], checkpoint_sha256=checkpoint_sha,
                  review_sha256=signature(reviews), capture_receipts=receipts,
                  scope='arithmetic diagnostic on eligible local answer decisions', live_qualified=False)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(coverage=coverage, measurements=measurements)), flush=True)
