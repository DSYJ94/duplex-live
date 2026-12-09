"""Stream approved Gate C milestone bundles between Isambard and private GCS."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from duplex_v2.milestone import (BLOCK, NAME, PREFIX, SHA, directory_manifest, manifest_files,
                                ssh_command, ssh_install_directory, ssh_inventory, ssh_open_file)


BUCKET = 'aurium-duplex-live-20261024-milestones'
SCHEMA = 'duplex-v2-gcs-relay-v1'


class GCloud:
    def stat(self, key):
        result = subprocess.run(['gcloud', 'storage', 'objects', 'describe', self.uri(key), '--quiet',
                                 '--raw', '--format=json'], capture_output=True, check=False, timeout=45)
        if result.returncode:
            error = result.stderr.decode(errors='replace')
            if re.search(r'(?:status=\[404\]|\b404\s+Not Found\b|\bnot found:\s*404\b|\bNo URLs matched\b)', error, re.I):
                return None
            raise RuntimeError(error.strip())
        return json.loads(result.stdout)

    def create(self, key, data, digest):
        command = ['gcloud', 'storage', 'cp', '-', self.uri(key), '--quiet', '--if-generation-match=0',
                   f'--custom-metadata=sha256={digest}']
        arguments = {'input': data} if isinstance(data, bytes) else {'stdin': data}
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, **arguments)

    @contextmanager
    def open(self, key, generation):
        if not re.fullmatch('[1-9][0-9]*', generation):
            raise ValueError('Expected the exact published object generation')
        command = ['gcloud', 'storage', 'cat', self.uri(key) + '#' + generation, '--quiet']
        with subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as process:
            try:
                yield process.stdout
                if process.wait() != 0:
                    raise RuntimeError('GCS generation read did not finish')
            finally:
                if process.poll() is None:
                    process.terminate()

    @staticmethod
    def uri(key):
        if not key.startswith(PREFIX) or not re.fullmatch('[A-Za-z0-9_./-]+', key):
            raise ValueError('Unexpected milestone object path')
        return f'gs://{BUCKET}/{key}'


def checked_generation(info, expected, key):
    if info is not None:
        generation = str(info.get('generation', ''))
        if (re.fullmatch('[1-9][0-9]*', generation)
                and str(info.get('size')) == str(expected['bytes'])
                and (info.get('metadata') or {}).get('sha256') == expected['sha256']):
            return generation
    raise ValueError(f'GCS object does not match the sealed inventory: {key}')


def read_object(store, key, generation, expected, writer=None):
    size = 0
    digest = hashlib.sha256()
    with store.open(key, generation) as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            size += len(block)
            if size > expected['bytes']:
                raise ValueError(f'GCS object exceeded the sealed size: {key}')
            digest.update(block)
            if writer is not None:
                writer.write(block)
    if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
        raise ValueError(f'GCS object checksum or size differs: {key}')


def backup(store, name, source, host, config=None):
    if not re.fullmatch(NAME, name):
        raise ValueError('Expected one milestone name')
    ssh = ssh_command(host, source, config)
    files = ssh_inventory(ssh, source)
    raw = directory_manifest(files)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) > BLOCK:
        raise ValueError('Directory manifest exceeds the supported inventory size')
    manifest_files(raw, digest)
    prefix = f'{PREFIX}{name}/{digest}'
    marker = f'{prefix}/manifest.json'
    paths = {row['path']: f'{prefix}/files/{row["path"]}' for row in files}
    for key in (*paths.values(), marker):
        GCloud.uri(key)
    records = {}
    for row in files:
        key = paths[row['path']]
        info = store.stat(key)
        if info is None:
            with ssh_open_file(ssh, source, row['path']) as data:
                store.create(key, data, row['sha256'])
            info = store.stat(key)
        generation = checked_generation(info, row, key)
        read_object(store, key, generation, row)
        records[row['path']] = generation
    expected = dict(bytes=len(raw), sha256=digest)
    info = store.stat(marker)
    if info is None:
        store.create(marker, raw, digest)
        info = store.stat(marker)
    generation = checked_generation(info, expected, marker)
    read_object(store, marker, generation, expected)
    return dict(schema=SCHEMA, bucket=BUCKET, key=marker, manifest_bytes=len(raw), manifest_sha256=digest,
                manifest_generation=generation, generations=records, bytes=sum(row['bytes'] for row in files))


def restore(store, receipt, destination, host, config=None):
    key, digest = receipt['key'], receipt['manifest_sha256']
    if (receipt['schema'] != SCHEMA or receipt['bucket'] != BUCKET or not re.fullmatch(SHA, digest)
            or not re.fullmatch(re.escape(PREFIX) + rf'{NAME}/{digest}/manifest\.json', key)
            or type(receipt['manifest_bytes']) is not int or not 0 < receipt['manifest_bytes'] <= BLOCK):
        raise ValueError('Invalid GCS milestone receipt')
    from io import BytesIO

    buffer = BytesIO()
    read_object(store, key, receipt['manifest_generation'], dict(bytes=receipt['manifest_bytes'], sha256=digest), buffer)
    raw = buffer.getvalue()
    files = manifest_files(raw, digest)
    generations = receipt['generations']
    if (generations.keys() != {row['path'] for row in files}
            or sum(row['bytes'] for row in files) != receipt['bytes']
            or any(not re.fullmatch('[1-9][0-9]*', str(value)) for value in generations.values())):
        raise ValueError('Published object generation inventory differs from the manifest')
    prefix = key.rpartition('/')[0]
    for row in files:
        GCloud.uri(f'{prefix}/files/{row["path"]}')

    def write(row, stream):
        path = row['path']
        read_object(store, f'{prefix}/files/{path}', str(generations[path]), row, stream)

    ssh_install_directory(ssh_command(host, destination, config), destination, raw, files, write)
    return dict(**receipt, restored_to=str(destination), remote_directory_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssh-host', required=True)
    parser.add_argument('--ssh-config', type=Path)
    commands = parser.add_subparsers(dest='operation', required=True)
    writer = commands.add_parser('backup')
    writer.add_argument('name')
    writer.add_argument('source', type=PurePosixPath)
    writer.add_argument('receipt', type=Path)
    reader = commands.add_parser('restore')
    reader.add_argument('receipt', type=Path)
    reader.add_argument('destination', type=PurePosixPath)
    args = parser.parse_args()
    store = GCloud()
    if args.operation == 'backup':
        if args.receipt.exists() or args.receipt.is_symlink():
            raise FileExistsError(args.receipt)
        result = backup(store, args.name, args.source, args.ssh_host, args.ssh_config)
        with args.receipt.open('x') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
    else:
        result = restore(store, json.loads(args.receipt.read_bytes()), args.destination, args.ssh_host, args.ssh_config)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
