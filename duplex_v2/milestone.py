"""Copy completed Lustre milestones in a separate process and verify the restore."""
import argparse
from contextlib import contextmanager
import hashlib
from inspect import getsource
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import tempfile


PREFIX = "duplex-v2/milestones/"
NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}"
SHA = r"[a-f0-9]{64}"
BLOCK = 8 * 1024 * 1024
RESTORE_ACK = b'duplex-v2-restore-complete\n'


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def transfer(client, bucket, name, source, destination):
    if not re.fullmatch(NAME, name):
        raise ValueError("Expected a single milestone name")
    if destination.exists():
        raise FileExistsError(destination)
    expected = digest(source)
    key = f"{PREFIX}{name}/{expected}/{source.name}"
    client.upload_file(str(source), bucket, key, ExtraArgs={"Metadata": {"sha256": expected}})
    head = client.head_object(Bucket=bucket, Key=key)
    if (head["ContentLength"] != source.stat().st_size
            or head.get("Metadata", {}).get("sha256", expected) != expected):
        raise ValueError("S3 size or digest metadata does not match")

    restore(client, bucket, key, destination)
    return {"bucket": bucket, "key": key, "sha256": expected,
            "bytes": head["ContentLength"], "version_id": head.get("VersionId")}


def restore(client, bucket, key, destination):
    prefix = re.escape(PREFIX)
    match = re.fullmatch(prefix + rf"{NAME}/({SHA})/[^/]+", key)
    if not match:
        raise ValueError("Expected a content-addressed Duplex v2 milestone key")
    expected = match[1]
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            response = client.get_object(Bucket=bucket, Key=key)
            with response["Body"] as body:
                for block in iter(lambda: body.read(BLOCK), b""):
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
            if digest(staging) != expected:
                raise ValueError("S3 readback checksum does not match")
            os.link(staging, destination)  # Fail if the restore path is already occupied.
        finally:
            staging.unlink(missing_ok=True)


def relative_file(value):
    path = PurePosixPath(value)
    if (not path.parts or str(path) != value or path.is_absolute() or '..' in path.parts
            or any('\\' in part or not part.isprintable() for part in path.parts)):
        raise ValueError('Invalid milestone inventory path')
    return path


def directory_inventory(source):
    if source.is_symlink() or not source.is_dir() or source.name.endswith('.incomplete'):
        raise ValueError('Use a sealed, immutable milestone directory')
    files = []
    for path in sorted(source.rglob('*')):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            if path.name.endswith('.incomplete'):
                raise ValueError('Milestone contains an unfinished directory')
            continue
        if not stat.S_ISREG(mode):
            raise ValueError('Milestone may contain only regular files and directories')
        relative = path.relative_to(source).as_posix()
        relative_file(relative)
        files.append(dict(path=relative, bytes=path.stat().st_size, sha256=digest(path)))
    if not files:
        raise ValueError('Milestone directory is empty')
    return files


def directory_manifest(files):
    return json.dumps(dict(schema='duplex-v2-milestone-directory-v1', files=files),
                      sort_keys=True, separators=(',', ':')).encode()


def read_manifest(client, bucket, key):
    match = re.fullmatch(re.escape(PREFIX) + rf"{NAME}/({SHA})/manifest\.json", key)
    if not match:
        raise ValueError('Expected a content-addressed Duplex v2 directory manifest key')
    payload = bytearray()
    with client.get_object(Bucket=bucket, Key=key)['Body'] as body:
        for block in iter(lambda: body.read(BLOCK), b''):
            payload.extend(block)
            if len(payload) > BLOCK:
                raise ValueError('Directory manifest exceeds the supported inventory size')
    raw = bytes(payload)
    return raw, manifest_files(raw, match[1])


def manifest_files(raw, expected):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('S3 directory manifest checksum does not match')
    document = json.loads(raw)
    files = document['files']
    if not isinstance(files, list) or not files or directory_manifest(files) != raw:
        raise ValueError('Invalid milestone directory manifest')
    paths = set()
    for row in files:
        if (set(row) != {'path', 'bytes', 'sha256'} or type(row['bytes']) is not int
                or row['bytes'] < 0 or not re.fullmatch(SHA, row['sha256'])):
            raise ValueError('Invalid milestone file identity')
        path = relative_file(row['path'])
        if path in paths:
            raise ValueError('A milestone path is listed twice')
        paths.add(path)
    if any(parent in paths for path in paths for parent in path.parents):
        raise ValueError('A milestone path is both a file and a directory')
    return files


def verify_object(client, bucket, key, expected, writer=None):
    result = client.get_object(Bucket=bucket, Key=key)
    checksum = hashlib.sha256()
    count = 0
    with result['Body'] as body:
        for block in iter(lambda: body.read(BLOCK), b''):
            count += len(block)
            if count > expected['bytes']:
                raise ValueError('S3 object is larger than its sealed inventory')
            checksum.update(block)
            if writer is not None:
                writer.write(block)
    if count != expected['bytes'] or checksum.hexdigest() != expected['sha256']:
        raise ValueError('S3 shard readback does not match the sealed inventory')


def backup_directory(client, bucket, name, source):
    if not re.fullmatch(NAME, name):
        raise ValueError('Expected a single milestone name')

    def upload(row, key):
        client.upload_file(str(source / row['path']), bucket, key, ExtraArgs={'Metadata': {'sha256': row['sha256']}})

    return publish_directory(client, bucket, name, directory_inventory(source), upload)


def publish_directory(client, bucket, name, files, upload):
    from botocore.exceptions import ClientError

    raw = directory_manifest(files)
    if len(raw) > BLOCK:
        raise ValueError('Directory manifest exceeds the supported inventory size')
    identity = hashlib.sha256(raw).hexdigest()
    prefix = f'{PREFIX}{name}/{identity}'
    for row in files:
        key = f'{prefix}/files/{row["path"]}'
        try:
            head = client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if str(error.response['Error']['Code']) not in {'404', 'NoSuchKey', 'NotFound'}:
                raise
            head = None
        if (head is None or head['ContentLength'] != row['bytes']
                or head.get('Metadata', {}).get('sha256') != row['sha256']):
            upload(row, key)
        verify_object(client, bucket, key, row)
    marker = f'{prefix}/manifest.json'
    client.put_object(Bucket=bucket, Key=marker, Body=raw, ContentType='application/json')
    read_manifest(client, bucket, marker)
    return dict(bucket=bucket, key=marker, sha256=identity, files=len(files), bytes=sum(row['bytes'] for row in files))


def ssh_command(host, path, config):
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host) or not path.is_absolute()
            or '..' in path.parts):
        raise ValueError('Expected a configured SSH host and an absolute remote checkpoint path')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
    if config is not None:
        ssh.extend(('-F', str(config)))
    ssh.append(host)
    return ssh


def ssh_inventory(ssh, source):
    source_code = ("import hashlib, json, stat, sys\nfrom pathlib import Path, PurePosixPath\n"
                   + '\n'.join(getsource(fn) for fn in (digest, relative_file, directory_inventory))
                   + "\nprint(json.dumps(directory_inventory(Path(sys.argv[1]))))\n")
    inventory = subprocess.run(ssh + [shlex.join(('python3.11', '-B', '-', str(source)))],
                               input=source_code, text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(inventory.stdout)


@contextmanager
def ssh_open_file(ssh, source, relative):
    path = str(source / relative_file(relative))
    command = ssh + [shlex.join(('cat', '--', path))]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL) as process:
        try:
            yield process.stdout
            if process.wait() != 0:
                raise ValueError(f'SSH stream failed for milestone shard {relative}')
        finally:
            if process.poll() is None:
                process.terminate()


def ssh_backup_directory(client, bucket, name, source, host, config=None):
    """Relay a sealed Lustre directory without staging it on the transfer host."""
    if not re.fullmatch(NAME, name):
        raise ValueError('Expected a single milestone name')
    ssh = ssh_command(host, source, config)
    files = ssh_inventory(ssh, source)

    def upload(row, key):
        with ssh_open_file(ssh, source, row['path']) as stream:
            client.upload_fileobj(stream, bucket, key, ExtraArgs={'Metadata': {'sha256': row['sha256']}})

    return publish_directory(client, bucket, name, files, upload)


def install_directory(destination, files, write_file, finalize=None):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as hidden:
        staged = Path(hidden) / 'payload'
        staged.mkdir(mode=0o700)
        for row in files:
            path = staged / row['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as writer:
                write_file(row, writer)
                writer.flush()
                os.fsync(writer.fileno())
        if finalize is not None:
            finalize()
        destination.mkdir(mode=0o700)
        try:
            os.replace(staged, destination)
        except OSError:
            destination.rmdir()
            raise


def restore_directory(client, bucket, key, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    raw, files = read_manifest(client, bucket, key)
    prefix = key.rpartition('/')[0]

    def write_file(row, writer):
        verify_object(client, bucket, f'{prefix}/files/{row["path"]}', row, writer)

    install_directory(destination, files, write_file)
    return dict(bucket=bucket, key=key, sha256=hashlib.sha256(raw).hexdigest(), files=len(files),
                bytes=sum(row['bytes'] for row in files))


def receive_directory(destination, expected, stream):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)
    print('ready', flush=True)
    header = stream.read(8)
    length = int.from_bytes(header, 'big')
    if len(header) != 8 or not 0 < length <= BLOCK:
        raise ValueError('Invalid milestone stream header')
    files = manifest_files(stream.read(length), expected)

    def write_file(row, writer):
        remaining = row['bytes']
        checksum = hashlib.sha256()
        while remaining:
            data = stream.read(min(remaining, BLOCK))
            if not data:
                raise ValueError('Incomplete remote restore stream')
            checksum.update(data)
            writer.write(data)
            remaining -= len(data)
        if checksum.hexdigest() != row['sha256']:
            raise ValueError('Remote restore shard digest differs from the manifest')

    def finalize():
        if stream.read(len(RESTORE_ACK)) != RESTORE_ACK or stream.read(1):
            raise ValueError('Remote restore did not receive a complete verified stream')

    install_directory(destination, files, write_file, finalize)


def ssh_install_directory(ssh, destination, raw, files, write_file):
    expected = hashlib.sha256(raw).hexdigest()
    code = ('import hashlib, json, os, re, sys, tempfile\nfrom pathlib import Path, PurePosixPath\n'
            f'BLOCK = {BLOCK}\nSHA = {SHA!r}\nRESTORE_ACK = {RESTORE_ACK!r}\n'
            + '\n'.join(getsource(fn) for fn in (relative_file, directory_manifest, manifest_files,
                                                   install_directory, receive_directory))
            + '\nreceive_directory(Path(sys.argv[1]), sys.argv[2], sys.stdin.buffer)\n')
    command = ssh + [shlex.join(('python3.11', '-B', '-c', code, str(destination), expected))]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        if process.stdout.readline() != b'ready\n':
            raise ValueError('Remote restore destination failed preflight')
        with process.stdin as stream:
            stream.write(len(raw).to_bytes(8, 'big'))
            stream.write(raw)
            for row in files:
                write_file(row, stream)
            stream.write(RESTORE_ACK)
        if process.wait() != 0:
            raise ValueError('Remote restore did not publish the verified checkpoint')


def ssh_restore_directory(client, bucket, key, destination, host, config=None):
    """Restore to remote storage with checksums verified on both ends of the relay."""
    ssh = ssh_command(host, destination, config)
    raw, files = read_manifest(client, bucket, key)
    expected = hashlib.sha256(raw).hexdigest()
    prefix = key.rpartition('/')[0]

    def write_file(row, stream):
        verify_object(client, bucket, f'{prefix}/files/{row["path"]}', row, stream)

    ssh_install_directory(ssh, destination, raw, files, write_file)
    return dict(bucket=bucket, key=key, sha256=expected, files=len(files), bytes=sum(row['bytes'] for row in files))


def main():
    import boto3
    from botocore.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials", required=True, type=Path)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    upload = commands.add_parser("backup")
    upload.add_argument("name")
    upload.add_argument("source", type=Path)
    upload.add_argument("destination", type=Path)
    readback = commands.add_parser("restore")
    readback.add_argument("key")
    readback.add_argument("destination", type=Path)
    upload_dir = commands.add_parser('backup-dir')
    upload_dir.add_argument('name')
    upload_dir.add_argument('source', type=Path)
    upload_ssh = commands.add_parser('backup-dir-ssh')
    upload_ssh.add_argument('name')
    upload_ssh.add_argument('source', type=PurePosixPath)
    upload_ssh.add_argument('--ssh-host', required=True)
    upload_ssh.add_argument('--ssh-config', type=Path)
    readback_dir = commands.add_parser('restore-dir')
    readback_dir.add_argument('key')
    readback_dir.add_argument('destination', type=Path)
    restore_ssh = commands.add_parser('restore-dir-ssh')
    restore_ssh.add_argument('key')
    restore_ssh.add_argument('destination', type=PurePosixPath)
    restore_ssh.add_argument('--ssh-host', required=True)
    restore_ssh.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    if args.credentials.stat().st_mode & 0o077:
        parser.error("S3 credentials must be private to the owner")
    credentials = json.loads(args.credentials.read_text())
    client = boto3.client("s3", endpoint_url=f"https://s3api-{args.region.lower()}.runpod.io",
                          region_name=args.region, aws_access_key_id=credentials["access_key"],
                          aws_secret_access_key=credentials["secret_key"],
                          config=Config(s3={"payload_signing_enabled": True},
                                        request_checksum_calculation="when_required",
                                        response_checksum_validation="when_required"))
    if args.operation == "restore":
        restore(client, args.bucket, args.key, args.destination)
        print(json.dumps({"bucket": args.bucket, "key": args.key, "sha256": digest(args.destination)}))
    elif args.operation == 'backup':
        print(json.dumps(transfer(client, args.bucket, args.name, args.source, args.destination)))
    elif args.operation == 'backup-dir':
        print(json.dumps(backup_directory(client, args.bucket, args.name, args.source)))
    elif args.operation == 'backup-dir-ssh':
        print(json.dumps(ssh_backup_directory(client, args.bucket, args.name, args.source,
                                              args.ssh_host, args.ssh_config)))
    elif args.operation == 'restore-dir':
        print(json.dumps(restore_directory(client, args.bucket, args.key, args.destination)))
    else:
        print(json.dumps(ssh_restore_directory(client, args.bucket, args.key, args.destination,
                                               args.ssh_host, args.ssh_config)))


if __name__ == "__main__":
    main()
