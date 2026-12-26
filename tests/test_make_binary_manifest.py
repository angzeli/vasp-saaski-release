#!/usr/bin/env python3
"""Tests of scripts/make-binary-manifest.py that need no relink or port checkout.

The end-to-end test builds a placeholder port and relink directory; its "executable"
is a copy of a system program, used only as an arm64 Mach-O file.
"""
import contextlib
import importlib.util
import io
import json
import platform
import shutil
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


TOOLCHAIN = {key: f'{i}.0' for i, key in enumerate(manifest.TOOLCHAIN_KEYS, 1)}


def write_relink(tmp, objects):
    """A placeholder port root and relink directory; returns main()'s common arguments."""
    port, relink = Path(tmp) / 'port', Path(tmp) / 'relink'
    (port / 'scripts').mkdir(parents=True)
    (port / 'private').mkdir()
    (port / 'scripts/toolchain.py').write_text(
        ''.join(f'print({key + "=" + value!r})\n' for key, value in TOOLCHAIN.items()))
    relink.mkdir()
    lines = [f'objects={objects}', 'object_count=3', 'library_sha256=' + 'a' * 64,
             'relink_script_sha256=' + 'b' * 64, 'built_utc=2026-01-01T00:00:00Z',
             'toolchain_source=placeholder']
    lines += [f'{key}={value}' for key, value in TOOLCHAIN.items() if key != 'PORT_PRRTE_VERSION']
    (relink / 'relink.txt').write_text('\n'.join(lines) + '\n')
    (relink / 'link.log').write_text('placeholder\n')
    shutil.copyfile('/usr/bin/true', relink / 'vasp_std_vmb')
    aggregator = Path(tmp) / 'aggregator.py'
    aggregator.write_text('# placeholder\n')
    return ['--port-root', str(port), '--relink-dir', str(relink), '--mode', 'off', '--check', '0',
            '--aggregator', str(aggregator), '--source-commit', 'c', '--source-digest', 'd',
            '--source-dirty', '0']


def refused(argv):
    """main()'s usage-error text, or None if it wrote a manifest."""
    with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
        try:
            manifest.main(argv)
        except SystemExit as stop:
            return f'{stop.code} {err.getvalue()}'
    return None


class Variant(unittest.TestCase):
    def test_variant_is_the_object_directory_name(self):
        self.assertTrue(manifest.variant_matches('/somewhere/build/ncl', 'ncl'))
        self.assertFalse(manifest.variant_matches('/somewhere/build/std', 'ncl'))
        self.assertFalse(manifest.variant_matches('/somewhere/build/ncl', 'std'))

    def test_ncl_and_std_are_not_interchangeable(self):
        # vasp_ncl and vasp_std import the same symbols (#45), so only the object
        # directory tells them apart.
        for objects, variant in (('/somewhere/build/std', 'ncl'), ('/somewhere/build/ncl', 'std'),
                                 ('/somewhere/build/ncl', 'gam')):
            with tempfile.TemporaryDirectory() as tmp:
                error = refused(write_relink(tmp, objects) + ['--name', 'x', '--variant', variant])
            self.assertIsNotNone(error)
            self.assertTrue(error.startswith('2 '), error)
            self.assertIn(f'--variant {variant} but the relink used objects', error)

    @unittest.skipUnless(platform.system() == 'Darwin' and platform.machine() == 'arm64',
                         'needs an arm64 Mach-O file and otool')
    def test_ncl_manifest_and_backend_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = write_relink(tmp, '/somewhere/build/ncl')
            header = Path(tmp) / 'vmb.h'
            header.write_text('#define VMB_VERSION "0.5.0"\n')
            self.assertIsNone(refused(argv + ['--name', 'n-other', '--variant', 'ncl',
                                              '--backend-header', str(header)]))
            self.assertIsNone(refused(argv + ['--name', 'n-here', '--variant', 'ncl']))
            written = Path(tmp) / 'port/private/binary-manifests'
            other = json.loads((written / 'n-other.json').read_text())
            here = json.loads((written / 'n-here.json').read_text())
        self.assertEqual(other['vasp'], {'version': '6.6.1', 'variant': 'ncl'})
        self.assertEqual(other['backend']['version'], '0.5.0')
        self.assertEqual(other['build']['objects'], '/somewhere/build/ncl')
        # Without --backend-header the version is this checkout's, as before.
        self.assertEqual(here['backend']['version'], manifest.backend_version())


if __name__ == '__main__':
    unittest.main()
