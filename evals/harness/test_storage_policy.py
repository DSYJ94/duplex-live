import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evals.storage_policy import snapshot
from runbooks.storage_inventory import inventory, summarize


class StoragePolicyTests(unittest.TestCase):
    def test_model_download_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as cache:
            calls = []

            def cached(repo, **options):
                calls.append((repo, options))
                return cache

            with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(snapshot_download=cached)}):
                snapshot('fixture/model', revision='a'*40, allow_patterns=['model.safetensors'])
                snapshot('fixture/model', revision='a'*40, allow_patterns=['model.safetensors'],
                         allow_download=True)
            self.assertEqual([True, False], [options['local_files_only'] for _, options in calls])

    def test_direct_asset_reuses_exact_file_without_network(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'weights.pt'
            path.write_bytes(b'test')
            command = [sys.executable, '-B', '-m', 'portable.context.download_pinned_public_asset',
                       '--url', 'https://huggingface.co/fixture/model', '--out', str(path),
                       '--bytes', '4', '--sha256', hashlib.sha256(b'test').hexdigest()]
            ready = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertIn('"reused": true', ready.stdout)
            missing = subprocess.run(command + ['--out', str(path.with_suffix('.other'))],
                                     capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('--allow-download', missing.stderr)

    def test_audit_counts_links_once_and_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            content = root / '.resident'
            content.write_bytes(b'fixture')
            hardlink = root / 'another-name'
            hardlink.hardlink_to(content)
            (root / 'loop').symlink_to(root, target_is_directory=True)
            rows, errors = inventory(root)
            self.assertEqual([], errors)
            self.assertEqual({'.resident', 'another-name'}, {row['path'] for row in rows})
            self.assertEqual(content.stat().st_blocks * 512, summarize(rows, 2)['allocated_bytes'])

    def test_dataless_metadata_is_not_counted_as_local_payload(self):
        row = dict(path='cloud-only.pt', logical_bytes=10**9, allocated_bytes=0,
                   dataless=True, device=1, inode=1)
        summary = summarize([row], 1)
        self.assertEqual(0, summary['allocated_bytes'])
        self.assertEqual(10**9, summary['dataless_logical_bytes'])


if __name__ == '__main__':
    unittest.main()
