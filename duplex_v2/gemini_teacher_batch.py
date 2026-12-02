"""Submit and collect a bounded, hash-pinned Gemini teacher batch."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import json
import re

from duplex_v2.ami_audio import pinned_rows
from duplex_v2.foreground_teacher import (
    DOMAINS, NoRedirect, blueprint, canonical_digest, gemini_batch, gemini_request, merge_candidate_batches,
    parse_gemini_reply, write_candidate_batch,
)

API = 'https://generativelanguage.googleapis.com/v1beta'
MODEL = 'gemini-3.1-flash-lite'
FAMILIES = ('pause', 'clarify', 'delegation', 'context', 'clarify', 'pause', 'delegation', 'context',
            'pause', 'clarify', 'delegation', 'context', 'clarify', 'pause', 'delegation', 'context',
            'pause', 'clarify', 'delegation', 'delegation')
KINDS = ('arithmetic', 'schedule', 'catalogue')


def plan_cases(start, count, focus=None):
    if start < 500 or not 1 <= count <= 250:
        raise ValueError('Batch API expects a fresh block and at most 250 inline requests')
    batches = {}
    for request_id in range(start, start + count):
        family = focus or FAMILIES[request_id % len(FAMILIES)]
        batches[f'batch-{request_id:05d}'] = [
            blueprint(request_id * 8 + slot, task_kind=(
                'clarification' if focus == 'clarify' else
                'register' if family == 'delegation' and slot % 3 == 0 else KINDS[(request_id + slot) % len(KINDS)]),
                      family=family, domain=DOMAINS[(request_id * 13 + slot * 7 + request_id // 20) % len(DOMAINS)])
            for slot in range(8)]
    return batches


def provider_call(path, key, data=None):
    headers = {'x-goog-api-key': key, 'Content-Type': 'application/json'}
    request = Request(f'{API}/{path}', data, headers)
    try:
        with build_opener(NoRedirect).open(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'Gemini Batch HTTP {error.code}') from None


def write_json(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')


def submit(root, start, count, call):
    cases = plan_cases(start, count)
    digest = canonical_digest(cases)
    name = f'duplex-gate-c-{start}-{digest[:10]}'
    inputs = [dict(request=gemini_request(rows), metadata=dict(key=k)) for k, rows in cases.items()]
    payload = json.dumps(dict(batch=dict(display_name=name, input_config=dict(requests=dict(requests=inputs))))).encode()
    if len(payload) > 8_000_000:
        raise ValueError('Inline teacher requests exceed the bounded body size')
    root.mkdir(mode=0o700, exist_ok=False)
    write_json(root / 'plan.json', dict(cases=cases, sha256=digest, model=MODEL, display_name=name))
    result = call(f'models/{MODEL}:batchGenerateContent', data=payload)
    if not re.fullmatch(r'batches/[a-zA-Z0-9_-]+', result.get('name', '')):
        raise ValueError('Gemini did not return a batch identity')
    write_json(root / 'submit.json', result)
    return dict(job=result['name'], requests=count, candidates=count * 8, bytes=len(payload))


def collect(root, call):
    plan = json.loads((root / 'plan.json').read_bytes())
    job = json.loads((root / 'submit.json').read_bytes())['name']
    if (plan['model'] != MODEL or plan['sha256'] != canonical_digest(plan['cases'])
            or not re.fullmatch(r'batches/[a-zA-Z0-9_-]+', job)):
        raise ValueError('Stored Gemini job or request identity differs')
    saved = root / 'results' / 'collect.json'
    if saved.exists():
        report = json.loads(saved.read_bytes())
        if report['job'] != job or report.get('plan_sha256') != plan['sha256']:
            raise ValueError('Saved results have a different request identity')
        if 'episodes_sha256' in report:
            pinned_rows(saved.parent / 'merged' / 'episodes.jsonl', report['episodes_sha256'])
        return report
    raw = call(job)
    if raw.get('name') != job:
        raise ValueError('Gemini returned a different job')
    metadata = raw.get('metadata', {})
    state = metadata.get('state')
    if not raw.get('done') or state not in {'JOB_STATE_SUCCEEDED', 'BATCH_STATE_SUCCEEDED'}:
        return dict(job=job, state=state, done=bool(raw.get('done')), provider_counts=metadata.get('batchStats', {}))

    responses = raw['response']['inlinedResponses']
    if isinstance(responses, dict):
        responses = responses['inlinedResponses']
    if len(responses) != len(plan['cases']):
        raise ValueError('Gemini completed an incomplete response roster')
    accepted, errors = Counter(), {}
    with TemporaryDirectory(dir=root, prefix='.collect-') as temporary:
        stage = Path(temporary)
        for (key, cases), item in zip(plan['cases'].items(), responses, strict=True):
            if item.get('metadata', {}).get('key', key) != key:
                raise ValueError('Gemini response order or request key changed')
            try:
                records, model, usage = parse_gemini_reply(item['response'], cases, MODEL)
                if model != MODEL:
                    raise ValueError('Unpinned Gemini model version')
            except (KeyError, ValueError, TypeError, RuntimeError) as error:
                errors[key] = dict(type=type(error).__name__, provider_code=item.get('error', {}).get('code'))
                continue
            report = write_candidate_batch(stage / key, cases, records, teacher='gemini', model=model, usage=usage)
            accepted.update(requests=1, episodes=report['accepted'], tokens=usage.get('totalTokenCount', 0))
        report = dict(job=job, state=state, done=True, plan_sha256=plan['sha256'],
                      counts=dict(accepted), request_errors=errors)
        if accepted['episodes']:
            merged = merge_candidate_batches([stage], stage / 'merged')
            report['episodes_sha256'] = merged['episodes_sha256']
        write_json(stage / 'collect.json', report)
        stage.rename(root / 'results')
    return report


def direct(root, start, count, render, *, workers=4, focus=None):
    """Run independent, schema-qualified GenerateContent calls with resumable receipts."""
    cases = plan_cases(start, count, focus=focus)
    plan = dict(cases=cases, sha256=canonical_digest(cases), model=MODEL, mode='direct',
                requests_sha256=canonical_digest({name: gemini_request(rows) for name, rows in cases.items()}))
    if not 1 <= workers <= 4:
        raise ValueError('Direct generation supports up to four concurrent requests')
    root.mkdir(mode=0o700, exist_ok=True)
    plan_path = root / 'direct-plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError('Direct generation plan has changed')
    else:
        write_json(plan_path, plan)

    def complete(item):
        key, rows = item
        batch = root / key
        digest = canonical_digest(rows)
        if batch.exists():
            report = json.loads((batch / 'summary.json').read_bytes())
            if report['model'] != MODEL or report['blueprint_sha256'] != digest:
                raise ValueError('Existing direct batch has a different identity')
            for filename, checksum in (('episodes', 'episodes_sha256'), ('verification', 'verification_sha256'),
                                       ('verification-evidence', 'evidence_sha256')):
                pinned_rows(batch / f'{filename}.jsonl', report[checksum])
            return dict(request=key, accepted=report['accepted'], resumed=True)
        marker = root / f'{key}.attempt.json'
        try:
            write_json(marker, dict(blueprint_sha256=digest, model=MODEL))
        except FileExistsError:
            return dict(request=key, skipped='earlier request has no completed receipt')
        try:
            text, model, usage = render(rows)
            if model != MODEL or set(text) != {case['id'] for case in rows}:
                raise ValueError('Direct Gemini response differs from the planned model or roster')
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            report = dict(request=key, error_type=type(error).__name__)
            status = str(error).rsplit(' ', 1)[-1]
            if re.fullmatch(r'\d{3}', status) and 'HTTP ' in str(error):
                report['http_status'] = int(status)
            write_json(root / f'{key}.failure.json', report)
            return report
        with TemporaryDirectory(dir=root, prefix='.direct-') as temporary:
            stage = Path(temporary) / 'candidate'
            report = write_candidate_batch(stage, rows, text, teacher='gemini', model=model, usage=usage)
            stage.rename(batch)
        return dict(request=key, accepted=report['accepted'], total_tokens=usage.get('totalTokenCount'))

    completed, failed = 0, 0
    items = list(cases.items())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start_index in range(0, len(items), workers):
            group = list(pool.map(complete, items[start_index:start_index + workers]))
            for result in group:
                print(json.dumps(result), flush=True)
            completed += sum('accepted' in result for result in group)
            failed += sum('error_type' in result for result in group)
            if any(result.get('http_status') in {401, 403, 429} for result in group):
                break
    return dict(completed_requests=completed, failed_requests=failed, planned_requests=count)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'collect', 'direct'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--start', type=int)
    parser.add_argument('--requests', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--focus', choices=('pause', 'clarify', 'delegation', 'context'))
    args = parser.parse_args()
    if args.focus and args.action != 'direct':
        parser.error('--focus applies to direct generation')
    from duplex_v2.qwen_live_probe import keychain_key

    key = keychain_key('duplex-gemini')
    if not key:
        parser.error('The Gemini Keychain item is unavailable')
    call = partial(provider_call, key=key)
    if args.action in {'submit', 'direct'}:
        if args.start is None or args.requests is None:
            parser.error('Generation requires --start and --requests')
        if args.action == 'direct':
            report = direct(args.root, args.start, args.requests, partial(gemini_batch, key=key, model=MODEL),
                            workers=args.workers, focus=args.focus)
        else:
            report = submit(args.root, args.start, args.requests, call)
    else:
        report = collect(args.root, call)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
