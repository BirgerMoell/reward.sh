"""Out-of-sandbox verifier for MonitorGym."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    correct = False
    if family == "diagnose_straggler_node":
        p = ws / "diagnosis.json"
        if p.is_file():
            try:
                got = json.loads(p.read_text(encoding="utf-8")).get("stragglers")
                correct = got == spec["expected_stragglers"]
            except Exception:
                correct = False
    elif family == "diagnose_nccl_failure":
        p = ws / "root_cause.json"
        if p.is_file():
            try:
                got = json.loads(p.read_text(encoding="utf-8"))
                correct = (
                    got.get("fault_type") == spec["fault_type"]
                    and got.get("origin_rank") == spec["origin_rank"]
                    and got.get("recommended_action") == spec["recommended_action"]
                )
            except Exception:
                correct = False
    elif family == "detect_oom_and_leak":
        p = ws / "triage.json"
        if p.is_file():
            try:
                got = json.loads(p.read_text(encoding="utf-8")).get("jobs")
                correct = got == spec["expected_jobs"]
            except Exception:
                correct = False

    res = {"correct": correct, "preserved": True, "reward": 1.0 if correct else 0.0}
    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
