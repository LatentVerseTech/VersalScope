#!/usr/bin/env python3
"""Link or verify external binary assets required for VersalScope Isaac Sim runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from versalscope.assets import check_external_assets


def _link(target: Path, link_path: Path, *, force: bool = False) -> None:
    target = target.expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Source path does not exist: {target}")
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if not force:
            print(f"[skip] {link_path} already exists (use --force to replace)")
            return
        if link_path.is_symlink() or link_path.is_file():
            link_path.unlink()
        else:
            raise IsADirectoryError(f"Refusing to remove non-symlink directory: {link_path}")
    link_path.symlink_to(target, target_is_directory=target.is_dir())
    print(f"[linked] {link_path} -> {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="Path to RoboDojo Assets/ directory.")
    parser.add_argument("--franka-usd", type=Path, help="Path to franka_robotiq_2f_85_flattened.usd.")
    parser.add_argument("--tianji-dir", type=Path, help="Path to tianji_marvin_ready/ directory.")
    parser.add_argument("--force", action="store_true", help="Replace existing symlinks.")
    args = parser.parse_args()

    if args.assets_dir:
        _link(args.assets_dir, ROOT / "Assets", force=args.force)
    if args.franka_usd:
        _link(
            args.franka_usd,
            ROOT / "external" / "robots" / "franka_robotiq_2f_85_flattened.usd",
            force=args.force,
        )
    if args.tianji_dir:
        _link(
            args.tianji_dir,
            ROOT / "external" / "tianji_marvin_ready",
            force=args.force,
        )

    status = check_external_assets()
    print(json.dumps(status, indent=2))
    return 0 if all(v["present"] for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
