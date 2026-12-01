"""Out-of-sandbox verifier for BuildGym."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_preserved(ws: Path, protected: dict) -> bool:
    for rel, h in protected.items():
        p = ws / rel
        if not p.is_file() or _sha256_file(p) != h:
            return False
    return True


def verify_containerfile(ws: Path, spec: dict) -> dict:
    if not _check_preserved(ws, spec["protected_hashes"]):
        return {"correct": False, "preserved": False, "reward": 0.0}
    df_p = ws / "Dockerfile"
    if not df_p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    lines = [ln.strip() for ln in df_p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    text = "\n".join(lines)

    has_pinned = any(ln == f"FROM {spec['pinned_base']}" for ln in lines)
    has_clean = "rm -rf /var/lib/apt/lists/*" in text
    has_nocache = "--no-cache-dir" in text
    has_user = any(ln == f"USER {spec['user_name']}" for ln in lines) and "USER root" not in text

    idx_copy_req = next((i for i, ln in enumerate(lines) if ln.startswith("COPY requirements.txt")), -1)
    idx_pip = next((i for i, ln in enumerate(lines) if "pip install" in ln), -1)
    idx_copy_all = next((i for i, ln in enumerate(lines) if ln.startswith("COPY . ")), -1)
    good_order = 0 <= idx_copy_req < idx_pip < idx_copy_all

    correct = has_pinned and has_clean and has_nocache and has_user and good_order
    return {"correct": correct, "preserved": True, "reward": 1.0 if correct else 0.0}


def verify_unit_tests(ws: Path, spec: dict) -> dict:
    if not _check_preserved(ws, spec["protected_hashes"]):
        return {"correct": False, "preserved": False, "reward": 0.0}
    proc = subprocess.run([sys.executable, "test_nodelist.py"], cwd=str(ws), capture_output=True, text=True, timeout=15)
    correct = proc.returncode == 0
    return {"correct": correct, "preserved": True, "reward": 1.0 if correct else 0.0}


def _slow_baseline(docs, blocklist):
    out = []
    for d in docs:
        found = False
        for b in blocklist:
            if d["id"] == b:
                found = True
                break
        if not found:
            out.append(d)
    return out


def verify_hotloop(ws: Path, spec: dict) -> dict:
    p = ws / "fast_prep.py"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        mod_spec = importlib.util.spec_from_file_location("cand_prep", str(p))
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        cand_fn = mod.filter_docs
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}

    rng = random.Random(spec["seed"] * 7919 + 3)
    n = spec["n_items"]
    docs = [{"id": f"doc_{i}", "len": i % 100} for i in range(n)]
    blocklist = [f"doc_{i}" for i in rng.sample(range(n), n // 3)]

    expected = _slow_baseline(docs, blocklist)
    got = cand_fn(docs, blocklist)
    if got != expected:
        return {"correct": False, "preserved": True, "reward": 0.0}

    def bench(fn, iters=5):
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(docs, blocklist)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    base_ms = bench(_slow_baseline, iters=3)
    cand_ms = bench(cand_fn, iters=5)
    speedup = base_ms / max(cand_ms, 1e-9)
    # Require real speedup over O(N^2) baseline so untouched no-op scores 0.0
    if speedup < 1.5:
        return {"correct": False, "preserved": True, "reward": 0.0, "achieved": round(speedup, 2)}

    frac = max(0.0, min(1.0, math.log(speedup) / math.log(spec["target_speedup"])))
    reward = round(0.2 + 0.8 * frac, 6)
    return {"correct": True, "preserved": True, "reward": reward, "achieved": round(speedup, 2)}


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    if family == "fix_containerfile":
        res = verify_containerfile(ws, spec)
    elif family == "fix_unit_tests":
        res = verify_unit_tests(ws, spec)
    elif family == "optimize_python_hotloop":
        res = verify_hotloop(ws, spec)
    else:
        res = {"correct": False, "preserved": False, "reward": 0.0}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
