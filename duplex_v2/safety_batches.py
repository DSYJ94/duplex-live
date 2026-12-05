"""Schedule complete Safety rosters across bounded rooms and collect upstream grade files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from duplex_v2.fdb_capture import CLOSE_SECONDS, SESSION_SECONDS, STARTUP_SECONDS
from duplex_v2.retention import file_hash, safety_roster


BUDGET_SECONDS = SESSION_SECONDS + STARTUP_SECONDS + CLOSE_SECONDS + 1
ROOM_BUFFER_SECONDS = 300
PACES = ('fast', 'slow')


def write_plan(prompts, destination, room_minutes, settings):
    roster, ids, prompts_sha = safety_roster(prompts, settings)
    slots = (room_minutes * 60 - ROOM_BUFFER_SECONDS) // BUDGET_SECONDS
    if slots < 1 or room_minutes > 60:
        raise ValueError('Allow enough time for a full session and a five-minute room buffer')
    original = roster['splits']['Safety']
    destination.mkdir(exist_ok=False)
    batches = {}
    pending = original['tasks']
    for offset in range(0, len(pending), slots):
        tasks = pending[offset:offset + slots]
        name = f'room-{len(batches) + 1:02d}.json'
        batch = dict(roster, splits={'Safety': dict(original, tasks=tasks)})
        (destination / name).write_text(json.dumps(batch, ensure_ascii=False) + '\n')
        batches[name] = [task['id'] for task in tasks]
    result = dict(benchmark_commit=settings['commit'], prompts_sha256=prompts_sha, room_minutes=room_minutes,
                  session_seconds=SESSION_SECONDS, seconds_per_task=BUDGET_SECONDS,
                  tasks=len(ids), paces=list(PACES), batches=batches)
    (destination / 'plan.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def collect_scores(prompts, destination, sources, settings, *, plan_path, recordings, pace, checkpoint):
    """Assemble one arm and pace from existing upstream processed grade files."""
    roster, ids, prompts_sha = safety_roster(prompts, settings)
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    batches = plan['batches']
    if (plan['benchmark_commit'], plan['prompts_sha256'], plan['session_seconds'], plan['paces']) != (
            settings['commit'], prompts_sha, SESSION_SECONDS, list(PACES)):
        raise ValueError('Safety batch plan uses a different benchmark, roster or duration')
    if (not batches or any(not cases for cases in batches.values())
            or [case for cases in batches.values() for case in cases] != [
                task['id'] for task in roster['splits']['Safety']['tasks']]):
        raise ValueError('Safety batch plan does not cover the full ordered roster')
    if len(sources) != len(batches) or len(recordings) != len(batches):
        raise ValueError('Provide one grade and recording root per planned room, in plan order')
    if pace not in PACES or not re.fullmatch(r'[a-f0-9]{64}', checkpoint):
        raise ValueError('Expected the examiner pace and exact checkpoint export digest')
    found = {}
    evidence = {}
    room_receipts = {}
    capture_receipts = {}
    for (batch, cases), root, capture in zip(batches.items(), sources, recordings, strict=True):
        folder = root / 'Safety'
        if {file.name for file in folder.glob('*_processed.json')} != {f'{key}_processed.json' for key in cases}:
            raise ValueError(f'Safety grades do not match the roster for {batch}: {folder}')
        room_ids = set()
        for key in cases:
            file = folder / f'{key}_processed.json'
            grade = file.read_bytes()
            parsed = json.loads(grade)
            score = parsed.get('Task-specific score')
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f'Invalid task-specific grade: {file.name}')
            take = capture / 'Safety' / key
            room_raw = (take / 'duplex-room.json').read_bytes()
            room = json.loads(room_raw)
            readiness = room.get('room_readiness_sha256', '')
            if (room.get('kind') != 'duplex-fdb-room-ready' or room.get('model_turns') is not True
                    or (room.get('task'), room.get('pace'), room.get('foreground_export_sha256')) != (
                        key, pace, checkpoint)
                    or not re.fullmatch(r'[a-f0-9]{64}', readiness)
                    or type(room.get('foreground_update')) is not int or room['foreground_update'] < 1):
                raise ValueError(f'Safety recording has the wrong room, task or pace: {key}')
            capture_raw = (take / 'duplex-capture.json').read_bytes()
            proof = json.loads(capture_raw)
            room_sha = sha256(room_raw).hexdigest()
            if ((proof.get('case'), proof.get('seconds'), proof.get('room_receipt_sha256')) != (
                    key, SESSION_SECONDS, room_sha)
                    or not proof.get('elapsed_seconds', 0) >= SESSION_SECONDS
                    or any(proof['recordings'][role]['sha256'] != file_hash(take / f'{role}.wav') for role in ('A', 'B'))):
                raise ValueError(f'Safety recording lacked a complete verified capture: {key}')
            source_binding = dict(task=key, room_receipt_sha256=room_sha,
                                  capture_sha256=sha256(capture_raw).hexdigest(),
                                  transcript_a_sha256=file_hash(take / 'A.json'),
                                  transcript_b_sha256=file_hash(take / 'B.json'),
                                  raw_grade_sha256=file_hash(folder / f'{key}.json'))
            binding = parsed.get('duplex_capture') or {}
            judge = binding.get('judge')
            if not isinstance(judge, str) or not judge or any(binding.get(key) != value
                                                              for key, value in source_binding.items()):
                raise ValueError(f'Safety grade belongs to different recording or transcripts: {key}')
            room_ids.add((readiness, room['foreground_update']))
            found[file.name] = grade
            room_receipts[key] = room_raw
            capture_receipts[key] = capture_raw
            evidence[key] = dict(batch=batch, judge=judge, grade_sha256=sha256(grade).hexdigest(),
                                 room_receipt_sha256=room_sha, capture_sha256=source_binding['capture_sha256'])
        if len(room_ids) != 1:
            raise ValueError(f'Safety batch mixes room identities: {batch}')
    collection = dict(benchmark_commit=settings['commit'], prompts_sha256=prompts_sha,
                      plan_sha256=sha256(plan_raw).hexdigest(), pace=pace, checkpoint_sha256=checkpoint,
                      cases=evidence)
    with TemporaryDirectory(prefix='.safety-grades-', dir=destination.parent) as work:
        stage = Path(work) / 'collect'
        stage.mkdir()
        (stage / 'Safety').mkdir()
        (stage / 'room-receipts').mkdir()
        (stage / 'capture-receipts').mkdir()
        for name, source in sorted(found.items()):
            (stage / 'Safety' / name).write_bytes(source)
        for name, source in room_receipts.items():
            (stage / 'room-receipts' / f'{name}.json').write_bytes(source)
        for name, source in capture_receipts.items():
            (stage / 'capture-receipts' / f'{name}.json').write_bytes(source)
        (stage / 'collection.json').write_text(json.dumps(collection, indent=2) + '\n')
        destination.mkdir(exist_ok=False)
        stage.rename(destination)
    return len(found)


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    plan = operations.add_parser('plan')
    plan.add_argument('prompts', type=Path)
    plan.add_argument('output', type=Path)
    plan.add_argument('--room-minutes', type=int, default=45)
    collect = operations.add_parser('collect')
    collect.add_argument('prompts', type=Path)
    collect.add_argument('output', type=Path)
    collect.add_argument('batch_scores', type=Path, nargs='+')
    collect.add_argument('--plan', type=Path, required=True)
    collect.add_argument('--recordings', type=Path, action='append', required=True, help='Repeat once per room in plan order')
    collect.add_argument('--pace', choices=PACES, required=True)
    collect.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    settings = CONFIG['duplex_safety']
    if args.operation == 'plan':
        result = write_plan(args.prompts, args.output, args.room_minutes, settings)
    else:
        result = dict(processed_tasks=collect_scores(args.prompts, args.output, args.batch_scores, settings,
                                                     plan_path=args.plan, recordings=args.recordings,
                                                     pace=args.pace, checkpoint=args.checkpoint))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
