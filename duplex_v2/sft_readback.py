"""Audit a Gate C SFT attempt from sealed inputs, metrics and checkpoint metadata."""
import argparse
import json
import math
from pathlib import Path
import re

from duplex_v2.retention import file_hash
from duplex_v2.sft_train import epoch_inputs, update_token_counts, validate_training_admission


def read(path):
    return json.loads(path.read_bytes())


def checkpoint_boundary(path, identity, world):
    progress = read(path / 'progress.json')
    cursor = progress['completed_updates']
    rng = {path / f'rng-{rank:02d}.pt' for rank in range(world)}
    metadata = path / 'sharded/.metadata'
    shards = sorted(metadata.parent.glob('*.distcp'))
    rank_files = [re.fullmatch(r'__(\d+)_\d+\.distcp', shard.name) for shard in shards]
    if (type(cursor) is not int or cursor < 1 or path.name != f'update-{cursor:06d}'
            or progress['schema'] != 1 or progress['identity'] != identity or progress['world'] != world
            or progress['device_type'] != 'cuda' or rng != set(path.glob('rng-*.pt'))
            or not all(match is not None for match in rank_files)
            or {int(match[1]) for match in rank_files} != set(range(world))
            or any(not file.is_file() or file.stat().st_size <= 0 for file in [metadata, *rng, *shards])):
        raise ValueError('Incomplete or foreign checkpoint boundary: ' + path.name)
    return dict(update=cursor, path=str(path), progress_sha256=file_hash(path / 'progress.json'),
                dcp_metadata_sha256=file_hash(metadata), shard_count=len(shards))


def readback(run, archive, plan, admission, pin, *, rank):
    validate_training_admission(archive, admission, pin)
    world = read(plan / 'summary.json')['world_size']
    examples, updates, _ = epoch_inputs(archive, plan, world, pin)
    result = dict(planned_updates=len(updates), planned_first_update=update_token_counts(updates[0], examples),
                  attempt_published=False, final_checkpoint_published=False, optimizer_restore_verified=False)
    if not (run / 'run.json').is_file():
        return result
    attempt = read(run / 'run.json')
    identity = attempt['identity']
    expected = dict(model=list(pin), admission_sha256=file_hash(admission),
                    plan_sha256=file_hash(plan / 'summary.json'),
                    foreground_contract=read(admission)['foreground_contract'])
    start = attempt['start_update']
    if (any(identity.get(key) != value for key, value in expected.items())
            or identity.get('lora', {}).get('rank') != rank
            or type(start) is not int or not 0 <= start < len(updates)):
        raise ValueError('SFT attempt differs from the sealed LoRA plan')

    terminal = run / 'training-exit.json'
    exit_state = read(terminal) if terminal.is_file() else None
    metrics = run / 'metrics.jsonl'
    raw = metrics.read_bytes() if metrics.is_file() else b''
    # The last line may still be in flight when observing a running attempt.
    rows = [json.loads(line) for line in raw.split(b'\n')[:-1]]
    for index, row in enumerate(rows, start + 1):
        if (index > len(updates) or row['update'] != index
                or any(row.get(key) != value for key, value in update_token_counts(updates[index - 1], examples).items())
                or not all(math.isfinite(row[key]) for key in ('seconds', 'loss', 'gradient_norm'))
                or row['seconds'] <= 0 or row['gradient_norm'] < 0):
            raise ValueError('Invalid or unplanned optimizer telemetry')
    observed = start + len(rows)
    boundaries = []
    for path in sorted(run.glob('update-*')):
        match = re.fullmatch(r'update-(\d{6})', path.name)
        if match is not None and int(match[1]) <= observed:
            boundaries.append(checkpoint_boundary(path, identity, world))
    latest = boundaries[-1] if boundaries else None
    if exit_state is not None:
        status = 'complete' if observed == len(updates) else 'checkpointed_for_wall_time'
        if (latest is None or latest['update'] != observed or observed <= start
                or exit_state != dict(status=status, completed_updates=observed, planned_updates=len(updates),
                                     checkpoint=Path(latest['path']).name)):
            raise ValueError('SFT exit receipt does not match telemetry and the committed checkpoint')
        result['final_checkpoint_published'] = status == 'complete'
    result.update(attempt_published=True, gpu=attempt['gpu'], start_update=start,
                  observed_update=observed, first_metric=rows[0] if rows else None,
                  latest_checkpoint=latest, exit_state=exit_state)
    return result


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'archive', 'plan', 'admission'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--rank', type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(readback(args.run, args.archive, args.plan, args.admission, CONFIG['assets']['C-s1'],
                              rank=args.rank), indent=2), flush=True)


if __name__ == '__main__':
    main()
