"""Out-of-sandbox verifier for SlurmGym."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def _parse_time_min(time_str: str) -> int:
    m = re.fullmatch(r"(\d+):(\d{2}):(\d{2})", time_str.strip())
    if not m:
        return -1
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return hh * 60 + mm + (1 if ss > 0 else 0)


def verify_fix_sbatch(ws: Path, spec: dict) -> dict:
    sbatch_path = ws / "train.sbatch"
    if not sbatch_path.is_file():
        return {"correct": False, "preserved": False, "reward": 0.0}

    directives = {}
    for line in sbatch_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"#SBATCH\s+--([a-zA-Z0-9_-]+)=(.+)", line.strip())
        if m:
            directives[m.group(1)] = m.group(2).strip()

    cs = spec["cluster_spec"]
    req = cs["workload_requirements"]
    account = directives.get("account", "")
    part = directives.get("partition", "")
    try:
        gpus = int(directives.get("gpus", "-1"))
    except ValueError:
        gpus = -1
    mem_m = re.fullmatch(r"(\d+)G", directives.get("mem", ""))
    mem_gb = int(mem_m.group(1)) if mem_m else -1
    time_min = _parse_time_min(directives.get("time", ""))

    if account not in cs["valid_accounts"] or part not in cs["partitions"]:
        return {"correct": False, "preserved": True, "reward": 0.0}

    plim = cs["partitions"][part]
    valid = (
        req["min_gpus"] <= gpus <= plim["max_gpus_per_node"]
        and req["min_mem_gb"] <= mem_gb <= plim["max_mem_gb"]
        and req["min_time_min"] <= time_min <= plim["max_time_min"]
    )
    if not valid:
        return {"correct": False, "preserved": True, "reward": 0.0}

    eff = 0.5 * (req["min_gpus"] / max(1, gpus)) + 0.5 * (req["min_time_min"] / max(1, time_min))
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * max(0.0, min(1.0, eff)), 6)}


def verify_schedule_makespan(ws: Path, spec: dict) -> dict:
    sched_path = ws / "schedule.json"
    if not sched_path.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        schedule = json.loads(sched_path.read_text(encoding="utf-8"))
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}
    if not isinstance(schedule, list):
        return {"correct": False, "preserved": True, "reward": 0.0}

    cs = spec["cluster_spec"]
    valid_nodes = set(cs["node_ids"])
    cap = cs["gpus_per_node"]
    jobs = {j["job_id"]: j for j in spec["jobs"]}
    if len(schedule) != len(jobs):
        return {"correct": False, "preserved": True, "reward": 0.0}

    placed, usage, max_end = {}, {}, 0
    for item in schedule:
        if not isinstance(item, dict):
            return {"correct": False, "preserved": True, "reward": 0.0}
        jid, nid, start = item.get("job_id"), item.get("node_id"), item.get("start_min")
        if jid not in jobs or jid in placed or nid not in valid_nodes:
            return {"correct": False, "preserved": True, "reward": 0.0}
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            return {"correct": False, "preserved": True, "reward": 0.0}
        end = start + jobs[jid]["duration_min"]
        placed[jid] = (start, end, nid)
        max_end = max(max_end, end)
        for t in range(start, end):
            key = (t, nid)
            usage[key] = usage.get(key, 0) + jobs[jid]["gpus"]
            if usage[key] > cap:
                return {"correct": False, "preserved": True, "reward": 0.0}

    for jid, j in jobs.items():
        start, _, _ = placed[jid]
        for dep in j["deps"]:
            if start < placed[dep][1]:
                return {"correct": False, "preserved": True, "reward": 0.0}

    serial, target = spec["serial_makespan"], spec["target_makespan"]
    frac = max(0.0, min(1.0, (serial - max_end) / max(1, serial - target)))
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": max_end}


def verify_fix_job_array(ws: Path, spec: dict) -> dict:
    p = ws / "sweep.sbatch"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}

    directives = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"#SBATCH\s+--([a-zA-Z0-9_-]+)=(.+)", line.strip())
        if m:
            directives[m.group(1)] = m.group(2).strip()

    arr_m = re.fullmatch(r"0-(\d+)%(\d+)", directives.get("array", ""))
    if not arr_m:
        return {"correct": False, "preserved": True, "reward": 0.0}
    hi, throttle = int(arr_m.group(1)), int(arr_m.group(2))
    try:
        gpus = int(directives.get("gpus", "-1"))
    except ValueError:
        gpus = -1
    out_pat = directives.get("output", "")

    valid = (
        hi == spec["num_tasks"] - 1
        and gpus == spec["gpus_per_task"]
        and 1 <= throttle <= spec["max_throttle"]
        and "%A" in out_pat
        and "%a" in out_pat
    )
    if not valid:
        return {"correct": False, "preserved": True, "reward": 0.0}

    frac = throttle / max(1, spec["max_throttle"])
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": throttle}


def verify_recover_preempted(ws: Path, spec: dict) -> dict:
    p = ws / "resubmit_plan.json"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        plan = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}
    sel = plan.get("selected_job_ids") if isinstance(plan, dict) else None
    if not isinstance(sel, list) or len(sel) != len(set(sel)):
        return {"correct": False, "preserved": True, "reward": 0.0}

    jobs = {j["job_id"]: j for j in spec["jobs"]}
    total_cost, total_val = 0, 0
    for jid in sel:
        if jid not in jobs or not jobs[jid]["checkpoint_valid"]:
            return {"correct": False, "preserved": True, "reward": 0.0}
        total_cost += jobs[jid]["remaining_gpu_hours"]
        total_val += jobs[jid]["priority_value"]

    if total_cost > spec["budget"]:
        return {"correct": False, "preserved": True, "reward": 0.0}

    opt = max(1, spec["optimal_value"])
    frac = max(0.0, min(1.0, total_val / opt))
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": total_val, "target": opt}


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    if family == "fix_sbatch":
        res = verify_fix_sbatch(ws, spec)
    elif family == "schedule_makespan":
        res = verify_schedule_makespan(ws, spec)
    elif family == "fix_job_array":
        res = verify_fix_job_array(ws, spec)
    elif family == "recover_preempted_jobs":
        res = verify_recover_preempted(ws, spec)
    else:
        res = {"correct": False, "preserved": False, "reward": 0.0}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
