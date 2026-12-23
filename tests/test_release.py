# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the build, archive and application guards."""

import base64
import hashlib
import json
import runpy
import shutil
import stat
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import build
from src.reader import policy

ADAPTER = "c3257b36d20d564c661d04bee06f58d776f7d4e78139d9b7ce14c862ebc945a9"


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()


class ReleaseTests(TemporaryCase):
    def test_embedded_reader_is_the_reviewed_source(self):
        executable, _ = build.build(self.root)
        patcher = runpy.run_path(str(executable))
        raw = zlib.decompress(base64.b64decode(patcher["BLOB"]))
        self.assertEqual(patcher["VERSION"], "1.0.1")
        self.assertEqual(patcher["PACKAGE"], ADAPTER)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), ADAPTER)
        self.assertEqual(raw, build.payload(build.SRC))
        data = json.loads(raw)
        self.assertEqual(len(data["add"]), 20)
        self.assertEqual(set(data["edits"]), build.EDIT_TARGETS)
        self.assertEqual(sum(map(len, data["edits"].values())), 19)

    def test_release_contains_only_the_command_and_public_documents(self):
        command, archive = build.build(self.root)
        with zipfile.ZipFile(archive) as bundle:
            files = {
                build.COMMAND: command.read_bytes(),
                **{
                    name: (build.ROOT / name).read_bytes()
                    for name in ("README.md", "LICENSE", "NOTICE")
                },
            }
            folder = build.FOLDER + "/"
            expected = {folder + name for name in [*files, "SHA256SUMS"]}
            self.assertCountEqual(bundle.namelist(), expected)
            mode = bundle.getinfo(folder + build.COMMAND).external_attr >> 16
            self.assertTrue(stat.S_ISREG(mode))
            self.assertEqual(stat.S_IMODE(mode), 0o755)
            sums = bundle.read(folder + "SHA256SUMS").decode().splitlines()
            for name, body in files.items():
                self.assertEqual(bundle.read(folder + name), body)
                self.assertIn(f"{hashlib.sha256(body).hexdigest()}  {name}", sums)
        checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
        self.assertEqual(
            (self.root / "SHA256SUMS").read_text(), f"{checksum}  {archive.name}\n"
        )

    def test_repeat_build_and_no_overwrite(self):
        first = build.build(self.root / "first")
        second = build.build(self.root / "second")
        for left, right in zip(first, second):
            self.assertEqual(left.read_bytes(), right.read_bytes())
        first[0].write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            build.build(first[0].parent)
        self.assertEqual(first[0].read_bytes(), b"keep")

    def test_no_arbitrary_files_or_linked_reader_inputs(self):
        source = self.root / "src"
        shutil.copytree(build.SRC, source)
        (source / "reader" / "local.env").write_text("private")
        self.assertEqual(build.payload(source), build.payload(build.SRC))
        file = source / "reader" / "policy.py"
        file.unlink()
        file.symlink_to(build.SRC / "reader" / "policy.py")
        with self.assertRaisesRegex(ValueError, "regular file"):
            build.payload(source)

    def test_build_refuses_app_model_and_symlink_destinations(self):
        directory = self.root / "model"
        directory.mkdir()
        (directory / "model.safetensors.index.json").write_text("{}")
        link = self.root / "alias"
        link.symlink_to(self.root)
        for parent in (directory, link, self.root / "example.app", self.root / ".omlx"):
            with self.subTest(path=parent), self.assertRaises(ValueError):
                build.build(parent / "output")
            self.assertFalse((parent / "output").exists())


class GuardTests(TemporaryCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = SimpleNamespace(**runpy.run_path(str(build.SRC / "patcher.py.in")))

    def test_loader_edit_round_trip_on_an_unrelated_update(self):
        name = build.MISTRAL + "loading.py"
        data = json.loads(build.payload(build.SRC))
        edits = {"edits": {name: data["edits"][name]}}
        anchor = edits["edits"][name][0][0]
        sample = "def load():\n" + anchor + "    return raw_config\n"
        file = self.root / name
        file.parent.mkdir(parents=True)
        file.write_text(sample)
        patched = self.driver.plan(self.root, edits)[name]
        self.assertIn(b"return read_flash(", patched)
        file.write_bytes(patched)
        self.assertEqual(
            self.driver.plan(self.root, edits, reverse=True)[name], sample.encode()
        )
        for bad in (sample.replace(anchor, ""), sample + sample):
            file.write_text(bad)
            with self.assertRaisesRegex(self.driver.Stop, "no longer matches"):
                self.driver.plan(self.root, edits)
            self.assertEqual(file.read_text(), bad)

    def make_receipt(self):
        root = self.driver.resources(self.root)
        root.mkdir(parents=True)
        data = {
            "edits": {"loader.py": [["x = 0", "x = 1"]]},
            "add": {"reader.py": "y = 2"},
        }
        (root / "loader.py").write_text("x = 1")
        (root / "reader.py").write_text("y = 2")
        receipt = {
            "adapter": self.driver.PACKAGE,
            "version": self.driver.VERSION,
            "source": {"Info.plist": "original"},
            "source_version": "0.8.9",
            "source_build": "4515",
            "libraries": {"mlx": "0.32.5"},
            "files": {
                name: self.driver.sha((root / name).read_bytes())
                for name in ("loader.py", "reader.py")
            },
            "original_files": {"loader.py": self.driver.sha(b"x = 0")},
        }
        path = root / self.driver.RECEIPT
        path.write_text(json.dumps(receipt))
        return data, receipt, path

    def verify(self, data, source=None):
        return self.driver.verify_files(
            self.root, data, "0.8.9", "4515", {"mlx": "0.32.5"}, source
        )

    def test_reuse_previous_release_only_with_identical_reader(self):
        data, receipt, path = self.make_receipt()
        receipt["version"] = "1.0.0"
        path.write_text(json.dumps(receipt))
        before = path.read_bytes()
        self.assertEqual(self.verify(data), receipt)
        self.assertEqual(path.read_bytes(), before)
        for change in ({"version": "2.0.0"}, {"adapter": "different"}):
            with self.subTest(change=change):
                path.write_text(json.dumps({**receipt, **change}))
                with self.assertRaisesRegex(self.driver.Stop, "Different adapter"):
                    self.verify(data)

    def test_reject_mismatched_app_or_library_versions(self):
        data, receipt, path = self.make_receipt()
        for field, value in (
            ("source_version", "0.8.8"),
            ("source_build", "4426"),
            ("libraries", {"mlx": "0.32.4"}),
            ("libraries", None),
        ):
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps({**receipt, field: value}))
                with self.assertRaisesRegex(self.driver.Stop, "receipt"):
                    self.verify(data)

    def test_receipt_rejects_tampering_and_stale_bytecode(self):
        data, receipt, path = self.make_receipt()
        root = path.parent
        self.assertEqual(self.verify(data, receipt["source"]), receipt)
        with self.assertRaisesRegex(self.driver.Stop, "another app build"):
            self.verify(data, {"Info.plist": "other"})
        cache = root / "__pycache__"
        cache.mkdir()
        stale = cache / "loader.cpython-311.pyc"
        stale.write_bytes(b"stale")
        with self.assertRaisesRegex(self.driver.Stop, "Stale compiled code"):
            self.verify(data)
        stale.unlink()
        (root / "reader.py").write_text("y = 3")
        with self.assertRaisesRegex(self.driver.Stop, "Patched file changed"):
            self.verify(data)

    def test_dispatch_depends_on_format(self):
        entry = SimpleNamespace(
            model_path=self.root, config_model_type="mistral_large5"
        )
        config = self.root / "config.json"
        config.write_text("{}")
        self.assertFalse(policy.packed_entry(entry))
        config.write_text(json.dumps({"compact_format": "flash-mxfp4-p64-v3"}))
        self.assertTrue(policy.packed_entry(entry))
        config.write_text(json.dumps({"compact_format": "flash-mxfp4-p64-v4"}))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            policy.packed_entry(entry)

    def test_model_catalog_is_limited_to_the_three_restored_releases(self):
        catalog = json.loads((build.SRC / "reader" / "releases.json").read_bytes())
        counts = {r["label"]: len(r["files"]) for r in catalog.values()}
        self.assertEqual(counts, {"oQ4e": 53, "MXFP4-8bit": 88, "MXFP4-BF16": 88})
        for key, release in catalog.items():
            self.assertEqual(key, release["files"]["config.json"][1])
            for name, (size, checksum) in release["files"].items():
                self.assertEqual(Path(name).name, name)
                self.assertGreater(size, 0)
                self.assertRegex(checksum, r"^[a-f0-9]{64}$")


if __name__ == "__main__":
    unittest.main()
