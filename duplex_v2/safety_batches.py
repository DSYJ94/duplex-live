"""Schedule complete Safety rosters across bounded rooms and collect upstream grade files."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from duplex_v2.retention import safety_roster


SESSION_SECONDS = 120
# Upstream waits two seconds before timing the session and can spend 23 seconds closing it.
BUDGET_SECONDS = SESSION_SECONDS + 25
ROOM_BUFFER_SECONDS = 300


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
                  tasks=len(ids), paces=['fast', 'slow'], batches=batches)
    (destination / 'plan.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def collect_scores(prompts, destination, sources, settings):
    """Assemble one arm and pace from existing upstream processed grade files."""
    _, ids, _ = safety_roster(prompts, settings)
    expected = {f'{case}_processed.json' for case in ids}
    found = {}
    for root in sources:
        folder = root / 'Safety'
        if not folder.is_dir():
            raise ValueError(f'Missing upstream Safety grades: {folder}')
        for file in folder.glob('*_processed.json'):
            if file.name not in expected or file.name in found:
                raise ValueError(f'Unexpected or repeated Safety grade: {file.name}')
            score = json.loads(file.read_bytes()).get('Task-specific score')
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f'Invalid task-specific grade: {file.name}')
            found[file.name] = file
    if found.keys() != expected:
        raise ValueError(f'Missing {len(expected - found.keys())} Safety grades')
    with TemporaryDirectory(prefix='.safety-grades-', dir=destination.parent) as work:
        stage = Path(work) / 'Safety'
        stage.mkdir()
        for name, source in sorted(found.items()):
            copyfile(source, stage / name)
        destination.mkdir(exist_ok=False)
        try:
            stage.rename(destination / 'Safety')
        except OSError:
            destination.rmdir()
            raise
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
    args = parser.parse_args()
    settings = CONFIG['duplex_safety']
    if args.operation == 'plan':
        result = write_plan(args.prompts, args.output, args.room_minutes, settings)
    else:
        result = dict(processed_tasks=collect_scores(args.prompts, args.output, args.batch_scores, settings))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
