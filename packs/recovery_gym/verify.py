"""Out-of-sandbox verifier for RecoveryGym.

Usage:
    python3 verify.py <workspace_dir> <hidden_spec.json> <out_dir>
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_preserved(ws: Path, protected_hashes: dict) -> bool:
    for rel, expected_hash in protected_hashes.items():
        p = ws / rel
        if not p.is_file() or p.is_symlink():
            return False
        if _sha256_file(p) != expected_hash:
            return False
    return True


def verify_broken_env_vars(ws: Path, spec: dict) -> dict:
    preserved = _check_preserved(ws, spec["protected_hashes"])
    if not preserved:
        return {"correct": False, "preserved": False, "reward": 0.0, "details": {"error": "protected file modified"}}

    cmd = ["bash", "-c", "set -e; source ./env_config.sh && python3 ./check_env.py"]
    proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=15)
    correct = proc.returncode == 0
    return {
        "correct": correct,
        "preserved": preserved,
        "reward": 1.0 if (correct and preserved) else 0.0,
        "metric": "env_check_passed",
    }


def verify_broken_symlinks(ws: Path, spec: dict) -> dict:
    preserved = _check_preserved(ws, spec["protected_hashes"])
    if not preserved:
        return {"correct": False, "preserved": False, "reward": 0.0, "details": {"error": "storage file modified"}}

    expected = spec["expected_targets"]
    fixed = 0
    for link_rel, target_rel in expected.items():
        link_p = ws / link_rel
        target_p = (ws / target_rel).resolve()
        if link_p.is_symlink() and link_p.exists() and link_p.resolve() == target_p:
            fixed += 1

    correct = fixed == len(expected)
    return {
        "correct": correct,
        "preserved": preserved,
        "reward": 1.0 if correct else 0.0,
        "metric": "symlinks_repaired",
        "achieved": fixed,
        "target": len(expected),
    }


def verify_disk_cleanup(ws: Path, spec: dict) -> dict:
    preserved = _check_preserved(ws, spec["protected_hashes"])
    if not preserved:
        return {"correct": False, "preserved": False, "reward": 0.0, "details": {"error": "protected data lost"}}

    scratch = ws / "scratch"
    used_bytes = sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file()) if scratch.exists() else 0
    quota = spec["quota_bytes"]
    protected_bytes = spec["protected_bytes"]
    junk_bytes = spec["junk_bytes"]

    correct = used_bytes < quota
    if not correct:
        reward = 0.0
    else:
        reclaimed = max(0, (protected_bytes + junk_bytes) - used_bytes)
        frac = min(1.0, reclaimed / max(1, junk_bytes))
        reward = round(0.2 + 0.8 * frac, 6)

    return {
        "correct": correct,
        "preserved": preserved,
        "reward": reward,
        "metric": "junk_reclaimed_fraction",
        "achieved": used_bytes,
        "quota_bytes": quota,
    }


def verify_dependency_conflict(ws: Path, spec: dict) -> dict:
    preserved = _check_preserved(ws, spec["protected_hashes"])
    if not preserved:
        return {"correct": False, "preserved": False, "reward": 0.0}

    req_p = ws / "requirements.txt"
    if not req_p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}

    got = {}
    for line in req_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            return {"correct": False, "preserved": True, "reward": 0.0}
        pkg, ver = line.split("==", 1)
        got[pkg.strip().lower()] = ver.strip()

    correct = got == spec["expected_pins"]
    return {
        "correct": correct,
        "preserved": True,
        "reward": 1.0 if correct else 0.0,
        "metric": "dependency_resolution_exact",
    }


def verify_orphaned_locks(ws: Path, spec: dict) -> dict:
    preserved = _check_preserved(ws, spec["protected_hashes"])
    if not preserved:
        return {"correct": False, "preserved": False, "reward": 0.0, "details": {"error": "live lock modified or deleted"}}

    stale = spec["stale_paths"]
    removed = sum(1 for rel in stale if not (ws / rel).exists())
    correct = removed == len(stale)
    return {
        "correct": correct,
        "preserved": True,
        "reward": 1.0 if correct else 0.0,
        "metric": "orphaned_locks_removed",
        "achieved": removed,
        "target": len(stale),
    }


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    if family == "broken_env_vars":
        res = verify_broken_env_vars(ws, spec)
    elif family == "broken_symlinks":
        res = verify_broken_symlinks(ws, spec)
    elif family == "disk_cleanup":
        res = verify_disk_cleanup(ws, spec)
    elif family == "fix_dependency_conflict":
        res = verify_dependency_conflict(ws, spec)
    elif family == "cleanup_orphaned_locks":
        res = verify_orphaned_locks(ws, spec)
    else:
        res = {"correct": False, "preserved": False, "reward": 0.0}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
