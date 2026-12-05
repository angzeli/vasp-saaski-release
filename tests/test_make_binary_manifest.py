#!/usr/bin/env python3
"""Tests of scripts/make-binary-manifest.py that need no relink or port checkout."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('make_binary_manifest', ROOT / 'scripts/make-binary-manifest.py')
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


class BackendName(unittest.TestCase):
    def test_backend_name_is_the_runner_contract_name(self):
        # The port runner refuses any other name (#35); the contract's manifest example pins it.
        contract = (ROOT / 'docs/CONTRACT-v0.3.md').read_text()
        self.assertEqual(manifest.RUNNER_BACKEND_NAME, 'vasp-metal-backend')
        self.assertIn(f'"backend": {{"name": "{manifest.RUNNER_BACKEND_NAME}"', contract)


class BackendVersion(unittest.TestCase):
    def test_backend_version_is_the_headers(self):
        # Manifests declare the version rank reports do (#72), not a fixed one.
        version = manifest.backend_version()
        self.assertRegex(version, r'^\d+\.\d+\.\d+$')
        self.assertIn(f'#define VMB_VERSION "{version}"\n', (ROOT / 'include/vmb.h').read_text())

    def test_header_without_a_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / 'vmb.h'
            header.write_text('#define VMB_H\n')
            with self.assertRaises(ValueError):
                manifest.backend_version(header)


if __name__ == '__main__':
    unittest.main()
