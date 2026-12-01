"""Standalone oracle for RecoveryGym. Reads only the current workspace."""

from __future__ import annotations

import json
import os
from pathlib import Path


def solve_broken_env_vars(ws: Path) -> None:
    inv = {}
    for line in (ws / "node_inventory.txt").read_text(encoding="utf-8").splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            inv[k.strip()] = v.strip()

    fixed = [
        "# Repaired cluster environment configuration",
        f'export CUDA_HOME="{inv["installed_cuda_dir"]}"',
        f'export PYTHONPATH="{inv["installed_python_site"]}"',
        f'export NCCL_IB_HCA="{inv["active_infiniband_hca"]}"',
        f'export SCRATCH_TMP="{inv["active_scratch_tmp"]}"',
        "",
    ]
    (ws / "env_config.sh").write_text("\n".join(fixed), encoding="utf-8")


def solve_broken_symlinks(ws: Path) -> None:
    storage_files = {}
    for p in (ws / "storage").rglob("*"):
        if p.is_file():
            storage_files[p.name] = p

    active = ws / "active_dataset"
    for entry in sorted(active.iterdir()):
        if entry.is_symlink() and not entry.exists():
            target = storage_files.get(entry.name)
            if target is not None:
                rel_target = os.path.relpath(target, entry.parent)
                entry.unlink()
                os.symlink(rel_target, entry)


def solve_disk_cleanup(ws: Path) -> None:
    manifest = json.loads((ws / "manifests/active_runs.json").read_text(encoding="utf-8"))
    protected = {(ws / p).resolve() for p in manifest["protected_files"]}
    for p in sorted((ws / "scratch").rglob("*")):
        if p.is_file() and p.resolve() not in protected:
            p.unlink()


def solve_dependency_conflict(ws: Path) -> None:
    matrix = json.loads((ws / "compat_matrix.json").read_text(encoding="utf-8"))
    cuda = matrix["node_cuda_version"]
    stack = next(s for s in matrix["compatible_stacks"] if s["cuda"] == cuda)
    lines = [
        f"torch=={stack['torch']}",
        f"triton=={stack['triton']}",
        f"flash-attn=={stack['flash_attn']}",
        f"numpy=={stack['numpy']}",
        "",
    ]
    (ws / "requirements.txt").write_text("\n".join(lines), encoding="utf-8")


def solve_orphaned_locks(ws: Path) -> None:
    proc = json.loads((ws / "proc_table.json").read_text(encoding="utf-8"))
    alive = set(proc["active_pids"])
    for p in sorted((ws / "locks").glob("*.lock")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("pid") not in alive:
            p.unlink()


def main() -> None:
    ws = Path.cwd()
    if (ws / "node_inventory.txt").exists():
        solve_broken_env_vars(ws)
    elif (ws / "MIGRATION.md").exists():
        solve_broken_symlinks(ws)
    elif (ws / "manifests/active_runs.json").exists():
        solve_disk_cleanup(ws)
    elif (ws / "compat_matrix.json").exists():
        solve_dependency_conflict(ws)
    elif (ws / "proc_table.json").exists():
        solve_orphaned_locks(ws)
    else:
        raise RuntimeError("Could not detect RecoveryGym family from workspace")


if __name__ == "__main__":
    main()
