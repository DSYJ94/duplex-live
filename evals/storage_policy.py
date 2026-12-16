"""Resolve only the requested snapshots in the shared Hugging Face cache."""
import stat
from pathlib import Path


def snapshot(repo, *, allow_download=False, **kwargs):
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo, local_files_only=not allow_download, **kwargs))
    for file in path.rglob('*'):
        # Do not hash File Provider placeholders through cached symlinks.
        try:
            info = file.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) and getattr(info, 'st_flags', 0) & 0x40000000:
            raise RuntimeError('Model cache contains online-only data. Use the shared local cache or evaluate remotely.')
    return path
