#!/usr/bin/env python3
"""Self-test harness for all natural-reward RL environment packs.

Checks per pack across multiple seeds & difficulties:
  1. Determinism: same (seed, difficulty, family) -> identical TaskSpec.
  2. No-op baseline: untouched workspace scores exactly 0.0.
  3. Oracle solvency: standalone oracle.py solves from workspace alone and passes.
  4. No leaks: hidden_spec.json is never written into the agent workspace.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.schema import write_workspace


def run_verify(verify_py: Path, ws: Path, hidden_spec: dict, out_dir: Path) -> dict:
    spec_path = out_dir / "hidden_spec.json"
    spec_path.write_text(json.dumps(hidden_spec), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(verify_py), str(ws), str(spec_path), str(out_dir)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"verify.py failed: {proc.stderr}")
    reward = float((out_dir / "reward.txt").read_text(encoding="utf-8").strip())
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert abs(reward - metrics["reward"]) < 1e-6
    return metrics


def test_pack(pack_dir: Path, seeds_per_family: int = 3) -> None:
    meta = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    mod = importlib.import_module(f"packs.{meta['module']}.gen")
    oracle_py = pack_dir / "oracle.py"
    verify_py = pack_dir / "verify.py"

    total = 0
    oracle_rewards = []

    for family in meta["families"]:
        for diff in meta["difficulty_levels"]:
            for seed in range(seeds_per_family):
                t1 = mod.generate(seed=seed, difficulty=diff, family=family)
                t2 = mod.generate(seed=seed, difficulty=diff, family=family)
                assert t1.to_manifest_row() == t2.to_manifest_row(), f"Non-deterministic: {t1.task_id}"

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    ws = tmp_path / "workspace"
                    out_noop = tmp_path / "out_noop"
                    out_oracle = tmp_path / "out_oracle"
                    out_noop.mkdir()
                    out_oracle.mkdir()

                    write_workspace(t1, ws)
                    assert not (ws / "hidden_spec.json").exists(), "Leak: hidden_spec.json in workspace"

                    # 1. No-op must score 0.0
                    noop_res = run_verify(verify_py, ws, t1.hidden_spec, out_noop)
                    assert noop_res["reward"] == 0.0, (
                        f"No-op scored {noop_res['reward']} on {t1.task_id}: {noop_res}"
                    )

                    # 2. Oracle must solve from workspace alone
                    proc = subprocess.run(
                        [sys.executable, str(oracle_py)],
                        cwd=str(ws),
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    assert proc.returncode == 0, f"Oracle failed on {t1.task_id}: {proc.stderr}"

                    oracle_res = run_verify(verify_py, ws, t1.hidden_spec, out_oracle)
                    assert oracle_res["correct"] and oracle_res["preserved"], (
                        f"Oracle failed gate on {t1.task_id}: {oracle_res}"
                    )
                    min_expected = 0.2 if meta["module"] == "kernel_gym" else 0.95
                    assert oracle_res["reward"] >= min_expected, (
                        f"Oracle reward {oracle_res['reward']} < {min_expected} on {t1.task_id}: {oracle_res}"
                    )
                    oracle_rewards.append(oracle_res["reward"])
                    total += 1

    avg_r = sum(oracle_rewards) / max(1, len(oracle_rewards))
    print(f"[PASS] {meta['name']:14s} | {total:3d} tasks | noop=0.000 | oracle_mean={avg_r:.3f} | tier={meta['resource_tier']}")


def main() -> None:
    packs_root = ROOT / "packs"
    target = sys.argv[1] if len(sys.argv) > 1 else None
    pack_dirs = sorted(p.parent for p in packs_root.glob("*/pack.json"))
    if target:
        pack_dirs = [p for p in pack_dirs if p.name == target or p.name.replace("_", "-") == target]
    if not pack_dirs:
        raise SystemExit("No packs found.")

    for pd in pack_dirs:
        test_pack(pd)


if __name__ == "__main__":
    main()
