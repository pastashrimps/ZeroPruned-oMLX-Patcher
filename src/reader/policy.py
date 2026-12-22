# SPDX-License-Identifier: Apache-2.0
"""ZeroPruned P64 release checks and routing. Only locally installed code runs."""
import hashlib
import json
import os
from pathlib import Path

FORMAT = "flash-mxfp4-p64-v3"
PREFIX = "flash-mxfp4-p64-"


def packed_entry(entry):
    if entry is None or getattr(entry, "config_model_type", "") != "mistral_large5":
        return False
    f = Path(entry.model_path) / "config.json"
    if not f.is_file() or f.stat().st_size > 4 << 20:
        return False
    raw = json.loads(f.read_bytes())
    fmt = raw.get("compact_format")
    if isinstance(fmt, str) and fmt.startswith(PREFIX):
        if fmt != FORMAT:
            raise ValueError("Unsupported ZeroPruned compact format. Use a compatible reader.")
        return True
    return False


def local_run(pool, model_id):
    """Capture at the start of a run, before the engine or its record is unloaded."""
    if "zeropruned" in model_id.casefold():
        return True
    try:
        entry = pool.get_entry(model_id)
        return entry is None or packed_entry(entry)
    except (AttributeError, OSError, ValueError, TypeError):
        return True


def check_runtime(settings, deployment):
    if getattr(settings, "trust_remote_code", False):
        raise ValueError("Turn Trust Remote Code off for ZeroPruned models.")
    if deployment is not None or any(getattr(settings, name, None) for name in (
        "lora_adapter", "dflash_enabled", "specprefill_enabled", "vlm_mtp_enabled",
        "moe_expert_offload_enabled", "prefill_helper_node_id", "qwen35_ane_prefill_enabled",
    )):
        raise ValueError("ZeroPruned needs local MLX without offloading, adapter or sidecar engines. Native Lightning MTP is supported.")


def stamp(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)


def metadata(path, raw):
    from .format import listing, regular
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("Use the local ZeroPruned directory directly, without symbolic links.")
    files = listing(path)
    manifests = json.loads(Path(__file__).with_name("releases.json").read_bytes())
    config_hash = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    release = manifests.get(config_hash)
    if not release or raw.get("compact_format") != FORMAT:
        raise ValueError("Unrecognized ZeroPruned config. This reader supports the three published P64 v3 releases.")
    expected = release["files"]
    actual = {name for name in files if name.endswith(".safetensors")}
    if actual != {name for name in expected if name.endswith(".safetensors")}:
        raise ValueError("ZeroPruned shard inventory is incomplete or contains unexpected weights.")
    # Licences, notices and Finder metadata do not affect model execution.
    skip = {"NOTICE", "LICENSE.md", "LICENSE", "README.md", ".DS_Store", "SHA256SUMS"}
    if set(files) - skip != set(expected) - skip:
        raise ValueError("ZeroPruned tokenizer, template or processor files differ from the release.")
    stamps = {}
    for name in sorted(set(expected) - skip):
        size, digest = expected[name]
        f = path / name
        if files[name].st_size != size:
            raise ValueError("Unexpected ZeroPruned file size: " + name)
        if not name.endswith(".safetensors") and hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed ZeroPruned release metadata: " + name)
        stamps[name] = stamp(files[name])
        if stamps[name] != stamp(regular(f)):
            raise ValueError("ZeroPruned input changed during validation.")
    return release["label"], stamps


def stable(path, stamps):
    from .format import regular
    for name, before in stamps.items():
        if stamp(regular(path / name)) != before:
            raise ValueError("ZeroPruned model changed while loading. Retry with stable local files.")
