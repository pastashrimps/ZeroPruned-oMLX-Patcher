#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the standalone macOS command and a distributable ZIP, entirely offline."""

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import stat
import textwrap
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
COMMAND = "ZeroPruned Patcher.command"
FOLDER = "ZeroPruned oMLX Patcher"
MISTRAL = "omlx/patches/mistral_large5/"
EDIT_TARGETS = {
    "omlx/admin/accuracy_benchmark.py",
    "omlx/admin/benchmark.py",
    "omlx/engine_pool.py",
    "omlx/memory_monitor.py",
    *(
        MISTRAL + name + ".py"
        for name in ("gdp", "language", "loading", "moe", "sparse_mqa")
    ),
}


def read_file(path):
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    return path.read_bytes().decode("utf-8")


def payload(source):
    edits = json.loads(read_file(source / "edits.json"))
    if set(edits) != EDIT_TARGETS:
        raise ValueError("Unexpected oMLX edit targets")
    for target, changes in edits.items():
        if not changes or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(text, str) and text for text in pair)
            and pair[0] != pair[1]
            for pair in changes
        ):
            raise ValueError(f"Invalid edit in {target}")

    names = json.loads(read_file(source / "reader-files.json"))
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise ValueError("Invalid reader file list")
    additions = {}
    for name in names:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.(py|json|txt)", name):
            raise ValueError(f"Invalid reader filename {name!r}")
        body = read_file(source / "reader" / name)
        # Reproduce the trailing bytes of the original 1.0.0 payload.
        if name in ("recurrence.py", "template.py"):
            body = body.rstrip("\n") + "\n\n\n"
        if name.endswith(".py"):
            ast.parse(body, filename=name)
        if name.endswith(".json"):
            json.loads(body)
        additions[MISTRAL + "p64/" + name] = body
    return json.dumps(
        {"add": additions, "edits": edits}, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def render(source=SRC):
    template = read_file(source / "patcher.py.in")
    version = re.search(r"^VERSION = '(\d+\.\d+\.\d+)'$", template, re.MULTILINE)
    if not version:
        raise ValueError("Missing patcher version")
    raw = payload(source)
    encoded = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    for marker, body in (
        ("PAYLOAD_SHA256", digest(raw)),
        ("PAYLOAD_BASE64", "\n".join(textwrap.wrap(encoded, 112))),
    ):
        if template.count(marker) != 1:
            raise ValueError(f"Expected one {marker} in the template")
        template = template.replace(marker, body)
    ast.parse(template, filename=COMMAND)
    return version.group(1), template.encode("utf-8")


def write_zip(path, files):
    with zipfile.ZipFile(path, "x") as archive:
        for name, body in files.items():
            item = zipfile.ZipInfo(f"{FOLDER}/{name}", (2026, 12, 22, 0, 0, 0))
            item.create_system = 3
            mode = 0o755 if name == COMMAND else 0o644
            item.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(item, body, zipfile.ZIP_DEFLATED, compresslevel=9)


def build(output):
    version, command = render()
    archive_name = f"ZeroPruned-oMLX-Patcher-v{version}.zip"
    files = {COMMAND: command}
    for name in ("README.md", "LICENSE", "NOTICE"):
        files[name] = read_file(ROOT / name).encode("utf-8")
    files["SHA256SUMS"] = "".join(
        f"{digest(body)}  {name}\n" for name, body in files.items()
    ).encode("utf-8")

    output = Path(os.path.abspath(output.expanduser()))
    if output.resolve() != output or any(
        folder.name.lower().endswith(".app")
        or folder.name.lower() == ".omlx"
        or (folder / "model.safetensors.index.json").exists()
        for folder in (output, *output.parents)
    ):
        raise ValueError("Choose a real build directory outside apps and model folders")
    output.mkdir(parents=True, exist_ok=True)
    if any(
        (output / name).exists() or (output / name).is_symlink()
        for name in (COMMAND, archive_name, "SHA256SUMS")
    ):
        raise FileExistsError("Choose a fresh output directory with --out")
    executable = output / COMMAND
    with executable.open("xb") as handle:
        handle.write(command)
    executable.chmod(0o755)
    archive = output / archive_name
    write_zip(archive, files)
    with (output / "SHA256SUMS").open("x", encoding="utf-8") as handle:
        handle.write(f"{digest(archive.read_bytes())}  {archive_name}\n")
    return executable, archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    for path in build(args.out):
        print(f"{digest(path.read_bytes())}  {path.name}")
