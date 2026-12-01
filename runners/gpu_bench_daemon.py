#!/usr/bin/env python3
"""Host-side isolated GPU benchmark grader for KernelGym.

Runs OUTSIDE the agent's container on an exclusive GPU (`CUDA_VISIBLE_DEVICES`):
  1. Copies ONLY the agent's `kernel.py` into a fresh staging directory.
  2. Never exposes `hidden_spec.json` or the reference implementation to the agent.
  3. Runs `verify.py` in a locked subprocess with timeout and exclusive GPU lock.

Usage:
    python3 runners/gpu_bench_daemon.py \
        --agent-workspace /path/to/workspace \
        --verify-script packs/kernel_gym/verify.py \
        --hidden-spec /path/to/hidden_spec.json \
        --out-dir /path/to/logs/verifier \
        --gpu 0 --backend auto
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def grade_kernel(
    agent_workspace: Path,
    verify_script: Path,
    hidden_spec: Path,
    out_dir: Path,
    gpu: str,
    backend: str,
    timeout_sec: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = Path(tempfile.gettempdir()) / f"reward_sh_gpu_{gpu}.lock"

    with open(lock_path, "w") as lock_file:
        # Exclusive per-GPU lock so no two rollouts contaminate kernel timings
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            with tempfile.TemporaryDirectory(prefix="reward_sh_stage_") as stage:
                stage_ws = Path(stage) / "workspace"
                stage_ws.mkdir()
                cand = agent_workspace / "kernel.py"
                if cand.is_file():
                    shutil.copy2(cand, stage_ws / "kernel.py")

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["REWARD_SH_BACKEND"] = backend
                env["PYTHONNOUSERSITE"] = "1"

                try:
                    proc = subprocess.run(
                        [sys.executable, str(verify_script), str(stage_ws), str(hidden_spec), str(out_dir)],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                    return proc.returncode
                except subprocess.TimeoutExpired:
                    res = {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "benchmark timeout"}}
                    (out_dir / "reward.txt").write_text("0.000000\n", encoding="utf-8")
                    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                    return 0
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-workspace", required=True, type=Path)
    ap.add_argument("--verify-script", required=True, type=Path)
    ap.add_argument("--hidden-spec", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "tinygrad", "cpu"])
    ap.add_argument("--timeout", default=120, type=int)
    args = ap.parse_args()

    rc = grade_kernel(
        args.agent_workspace.resolve(),
        args.verify_script.resolve(),
        args.hidden_spec.resolve(),
        args.out_dir.resolve(),
        args.gpu,
        args.backend,
        args.timeout,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
