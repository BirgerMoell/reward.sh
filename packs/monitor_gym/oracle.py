"""Standalone oracle for MonitorGym."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def solve_straggler(ws: Path) -> None:
    telemetry = json.loads((ws / "telemetry.json").read_text(encoding="utf-8"))
    rules = json.loads((ws / "triage_rules.json").read_text(encoding="utf-8"))
    thresh = rules["straggler_threshold_step_ms"]
    stragglers = {}
    for row in telemetry:
        if row["median_step_ms"] > thresh:
            if row["gpu_temp_c"] >= 85:
                cause = "thermal_throttle"
            elif row["ib_bandwidth_gbps"] < 100.0:
                cause = "ib_degraded"
            else:
                cause = "io_bottleneck"
            stragglers[row["node"]] = cause
    (ws / "diagnosis.json").write_text(json.dumps({"stragglers": stragglers}, indent=2), encoding="utf-8")


def solve_nccl(ws: Path) -> None:
    fault_type, origin_rank, action = None, None, None
    for p in sorted((ws / "logs").glob("rank_*.log")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"rank_(\d+)\.log", p.name)
        rank = int(m.group(1)) if m else -1
        if "NCCL_SOCKET_IFNAME" in text:
            fault_type, origin_rank, action = "bad_ifname", rank, "set_valid_nccl_socket_ifname"
            break
        if "EADDRINUSE" in text:
            fault_type, origin_rank, action = "port_collision", rank, "change_master_port"
            break
        if "Xid 79" in text:
            fault_type, origin_rank, action = "gpu_xid_error", rank, "drain_node_and_reschedule"
            break
    (ws / "root_cause.json").write_text(
        json.dumps({"fault_type": fault_type, "origin_rank": origin_rank, "recommended_action": action}, indent=2),
        encoding="utf-8",
    )


def solve_oom_triage(ws: Path) -> None:
    series = defaultdict(list)
    with open(ws / "gpu_metrics.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            series[row["job_id"]].append((int(row["step"]), int(row["vram_mb"]), int(row["gpu_util_pct"])))

    out = {}
    for jid, pts in sorted(series.items()):
        pts.sort()
        last3_zero = len(pts) >= 3 and all(p[2] == 0 for p in pts[-3:])
        delta_vram = pts[-1][1] - pts[0][1]
        if last3_zero:
            out[jid] = "stalled"
        elif delta_vram > 5000:
            out[jid] = "memory_leak"
        else:
            out[jid] = "healthy"
    (ws / "triage.json").write_text(json.dumps({"jobs": out}, indent=2), encoding="utf-8")


def main() -> None:
    ws = Path.cwd()
    if (ws / "telemetry.json").exists():
        solve_straggler(ws)
    elif (ws / "logs").exists():
        solve_nccl(ws)
    elif (ws / "gpu_metrics.csv").exists():
        solve_oom_triage(ws)
    else:
        raise RuntimeError("Could not detect MonitorGym family")


if __name__ == "__main__":
    main()
