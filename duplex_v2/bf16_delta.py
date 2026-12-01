"""Pack a standalone Gate C BF16 export as a lossless delta against its pinned base."""

import argparse
from contextlib import ExitStack, contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from duplex_v2.milestone import digest
from duplex_v2.sft_train import foreground_export_identity


BLOCK = 4 * 1024 * 1024
SHARD = re.compile(r'model-\d{5}-of-\d{5}\.safetensors')
METADATA = {'config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
            'generation_config.json', 'chat_template.jinja'}
RECEIPT = 'export-receipt.json'
DELTA = 'delta.json'


def read_exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise ValueError('Truncated BF16 shard stream')
    return data


def header(stream):
    size_bytes = read_exact(stream, 8)
    size = int.from_bytes(size_bytes, 'little')
    if not 2 <= size <= 100_000_000:
        raise ValueError('Invalid safetensors header size')
    payload = read_exact(stream, size)
    entries = json.loads(payload)
    entries.pop('__metadata__', None)
    ordered = sorted(entries.items(), key=lambda item: item[1]['data_offsets'])
    cursor = 0
    for _, row in ordered:
        start, end = row['data_offsets']
        if type(start) is not int or type(end) is not int or start != cursor or end < start:
            raise ValueError('Safetensors payload must be contiguous and ordered')
        cursor = end
    return size_bytes + payload, ordered


def base_index(base, model_pin):
    repo, revision = model_pin
    if base.resolve().parts[-3:] != ('models--' + repo.replace('/', '--'), 'snapshots', revision):
        raise ValueError('Use the exact pinned model-cache snapshot for the delta')
    index = json.loads((base / 'model.safetensors.index.json').read_bytes())['weight_map']
    paths = set(index.values())
    if not paths or any(not SHARD.fullmatch(name) for name in paths):
        raise ValueError('Invalid pinned base shard inventory')
    tensors = {}
    for name in sorted(paths):
        path = base / name
        with path.open('rb') as stream:
            raw, entries = header(stream)
        size = path.stat().st_size
        for key, row in entries:
            start, end = row['data_offsets']
            if key in tensors or index.get(key) != name or len(raw) + end > size:
                raise ValueError('Pinned base index disagrees with its shard headers')
            tensors[key] = (path, len(raw) + start, end - start, row['dtype'], row['shape'])
    if tensors.keys() != index.keys():
        raise ValueError('Pinned base index has missing tensors')
    return tensors


def transform(source, target, base, *, restoring):
    """XOR matching tensor layouts while preserving the exact candidate header."""
    raw, entries = header(source)
    check = hashlib.sha256(raw)
    target.write(raw)
    with ExitStack() as stack:
        streams = {}
        for name, row in entries:
            start, end = row['data_offsets']
            count = end - start
            name = name.replace('model.', 'model.language_model.', 1) if name.startswith('model.') else name
            pinned = base.get(name)
            parent = None
            if pinned and pinned[2:] == (count, row['dtype'], row['shape']):
                path, offset, *_ = pinned
                if path not in streams:
                    streams[path] = stack.enter_context(path.open('rb'))
                parent = streams[path]
                parent.seek(offset)
            while count:
                data = read_exact(source, min(BLOCK, count))
                result = data
                if parent is not None:
                    basis = read_exact(parent, len(data))
                    value = int.from_bytes(data, 'little') ^ int.from_bytes(basis, 'little')
                    result = value.to_bytes(len(data), 'little')
                check.update(result if restoring else data)
                target.write(result)
                count -= len(data)
    if source.read(1):
        raise ValueError('Unexpected bytes after the safetensors payload')
    return check.hexdigest()


@contextmanager
def staging(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'payload'
        stage.mkdir(mode=0o700)
        yield stage
        output.mkdir(mode=0o700)
        try:
            os.replace(stage, output)
        except OSError:
            output.rmdir()
            raise


def convert(operation, source, base, output, model_pin):
    restoring = operation == 'restore'
    identity = foreground_export_identity(source, model_pin)
    deltas = dict(schema='duplex-v2-bf16-delta-v1', base=list(model_pin), **identity)
    receipt = json.loads((source / RECEIPT).read_bytes())
    files = receipt['files']
    shards = set(files) - METADATA
    if (not METADATA <= files.keys() or not shards or any(not SHARD.fullmatch(name) for name in shards)
            or any(not re.fullmatch(r'[a-f0-9]{64}', value) for value in files.values())):
        raise ValueError('Unexpected Gate C export inventory')
    expected = (METADATA | {RECEIPT, DELTA} | {name + '.xor.gz' for name in shards}
                if restoring else set(files) | {RECEIPT})
    if set(path.name for path in source.iterdir()) != expected or any(
            not path.is_file() or path.is_symlink() for path in source.iterdir()):
        raise ValueError('Export or delta directory differs from its inventory')
    if restoring and json.loads((source / DELTA).read_bytes()) != deltas:
        raise ValueError('Delta metadata does not match the exact foreground export')
    tensors = base_index(base, model_pin)
    with staging(output) as stage:
        for name in sorted(METADATA | {RECEIPT}):
            copyfile(source / name, stage / name)
            wanted = files[name] if name != RECEIPT else identity['foreground_export_sha256']
            if digest(stage / name) != wanted:
                raise ValueError(f'Export metadata checksum changed: {name}')
        for name in sorted(shards):
            packed = name + '.xor.gz'
            if restoring:
                with gzip.open(source / packed, 'rb') as reader, (stage / name).open('xb') as writer:
                    actual = transform(reader, writer, tensors, restoring=True)
            else:
                with (source / name).open('rb') as reader, (stage / packed).open('xb') as stream:
                    with gzip.GzipFile(filename='', mode='wb', compresslevel=3, fileobj=stream, mtime=0) as writer:
                        actual = transform(reader, writer, tensors, restoring=False)
            if actual != files[name]:
                raise ValueError(f'Export shard checksum changed: {name}')
        if not restoring:
            (stage / DELTA).write_text(json.dumps(deltas, sort_keys=True) + '\n')
    return dict(**identity, shards=len(shards), bytes=sum(path.stat().st_size for path in output.iterdir()))


def main():
    from duplex_v2.launch import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('pack', 'restore'))
    for name in ('source', 'base', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.operation, args.source, args.base, args.output, CONFIG['assets']['C-s1'])),
          flush=True)


if __name__ == '__main__':
    main()
