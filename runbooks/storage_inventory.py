"""Measure local allocation and OneDrive placeholders without opening payloads."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import stat


def inventory(root):
    """Return regular files and unexpanded dataless directories from lstat."""
    stack = [root]
    rows, errors = [], []
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    relative = str(path.relative_to(root))
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except OSError as error:
                        errors.append({'path': relative, 'error': str(error)})
                        continue
                    dataless = bool(getattr(info, 'st_flags', 0) & 0x40000000)
                    directory = stat.S_ISDIR(info.st_mode)
                    if directory and not dataless:
                        stack.append(path)
                    elif directory or stat.S_ISREG(info.st_mode):
                        rows.append(dict(path=relative, logical_bytes=None if directory else info.st_size,
                                         allocated_bytes=info.st_blocks * 512, dataless=dataless,
                                         device=info.st_dev, inode=info.st_ino, hardlinks=info.st_nlink))
        except OSError as error:
            errors.append({'path': str(folder.relative_to(root)), 'error': str(error)})
    rows.sort(key=lambda row: row['path'])
    return rows, errors


def summarize(rows, depth):
    seen = set()
    folders = Counter()
    total = logical = dataless = 0
    for row in rows:
        logical += row['logical_bytes'] or 0
        if row['dataless']:
            dataless += row['logical_bytes'] or 0
        identity = (row['device'], row['inode'])
        if identity not in seen:
            total += row['allocated_bytes']
            key = '/'.join(row['path'].split('/')[:depth])
            folders[key] += row['allocated_bytes']
            seen.add(identity)
    return dict(allocated_bytes=total, logical_bytes=logical, dataless_logical_bytes=dataless,
                entries=len(rows), unexpanded_dataless_directories=sum(r['logical_bytes'] is None for r in rows),
                largest=folders.most_common(30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--inventory', type=Path, help='Write detailed metadata to a new file')
    args = parser.parse_args()
    if args.depth < 1:
        parser.error('Depth must be positive')
    rows, errors = inventory(args.root.resolve(strict=True))
    report = dict(summary=summarize(rows, args.depth), errors=errors)
    if args.inventory:
        with args.inventory.open('x') as stream:
            json.dump(dict(report, files=rows), stream)
    print(json.dumps(report, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
