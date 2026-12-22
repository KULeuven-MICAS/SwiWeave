#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resolve cluster configurations from the same SoC CFG used by occamygen."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import hjson


REPO_ROOT = Path(__file__).resolve().parents[1]


def bingo_scheduler_enabled(cfg: dict) -> bool:
    """Resolve the scheduler enable independently of the number of clusters."""
    return cfg.get("bingo_scheduler", {}).get("enabled", bool(cfg.get("clusters")))


def cluster_config_paths(cfg_path: Path) -> list[Path]:
    """Return cluster HJSON paths in SoC order, including repeated clusters."""
    with cfg_path.open() as stream:
        cfg = hjson.load(stream)
    names = cfg.get("clusters", [])
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError(f"{cfg_path}: expected 'clusters' to be a list of names")
    if not names:
        return []
    paths = []
    for name in names:
        path = REPO_ROOT / "hw/swiglu" / f"{name}.hjson"
        if not path.is_file():
            raise ValueError(f"{cfg_path}: selected cluster config does not exist: {path}")
        paths.append(path.resolve())
    return paths


def update_stamp(stamp: Path, paths: list[Path]) -> bool:
    """Record selection and contents; preserve mtime when neither changed."""
    records = [{"path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for path in dict.fromkeys(paths)]
    content = json.dumps(records, indent=2) + "\n"
    if stamp.exists() and stamp.read_text() == content:
        return False
    stamp.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=stamp.parent,
                                         prefix=stamp.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, stamp)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, default=REPO_ROOT / "target/rtl/cfg/hemaia_moe.hjson")
    parser.add_argument("--stamp", type=Path,
                        help="update a Make dependency stamp only when config selection/content changes")
    parser.add_argument("--hwcfg", type=Path,
                        help="include an explicit workload GEMM_HWCFG override in the stamp")
    args = parser.parse_args()
    try:
        paths = cluster_config_paths(args.cfg)
        if args.stamp:
            inputs = [args.cfg, *paths]
            if args.hwcfg:
                inputs.append(args.hwcfg)
            update_stamp(args.stamp, inputs)
        else:
            print(" ".join(str(path) for path in dict.fromkeys(paths)))
    except (OSError, ValueError) as exc:
        print(f"Cluster configuration error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
