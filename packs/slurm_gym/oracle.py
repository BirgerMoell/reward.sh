"""Standalone oracle for SlurmGym. Reads only the current workspace."""

from __future__ import annotations

import json
from pathlib import Path


def solve_fix_sbatch(ws: Path) -> None:
    spec = json.loads((ws / "cluster_spec.json").read_text(encoding="utf-8"))
    req = spec["workload_requirements"]
    account = spec["valid_accounts"][0]
    gpus, mins, mem = req["min_gpus"], req["min_time_min"], req["min_mem_gb"]

    chosen_part = None
    for name, p in sorted(spec["partitions"].items(), key=lambda kv: kv[1]["max_gpus_per_node"]):
        if p["max_gpus_per_node"] >= gpus and p["max_time_min"] >= mins and p["max_mem_gb"] >= mem:
            chosen_part = name
            break
    time_str = f"{mins // 60:02d}:{mins % 60:02d}:00"

    out_lines = []
    for line in (ws / "train.sbatch").read_text(encoding="utf-8").splitlines():
        if line.startswith("#SBATCH --account="):
            out_lines.append(f"#SBATCH --account={account}")
        elif line.startswith("#SBATCH --partition="):
            out_lines.append(f"#SBATCH --partition={chosen_part}")
        elif line.startswith("#SBATCH --gpus="):
            out_lines.append(f"#SBATCH --gpus={gpus}")
        elif line.startswith("#SBATCH --mem="):
            out_lines.append(f"#SBATCH --mem={mem}G")
        elif line.startswith("#SBATCH --time="):
            out_lines.append(f"#SBATCH --time={time_str}")
        else:
            out_lines.append(line)
    (ws / "train.sbatch").write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def solve_schedule_makespan(ws: Path) -> None:
    cluster = json.loads((ws / "cluster_spec.json").read_text(encoding="utf-8"))
    jobs = json.loads((ws / "jobs.json").read_text(encoding="utf-8"))
    node_ids = cluster["node_ids"]
    n_nodes = len(node_ids)
    cap = cluster["gpus_per_node"]

    remaining = {j["job_id"]: j for j in jobs}
    done_end = {}
    usage = {}
    schedule = []
    t = 0
    while remaining:
        ready = [
            j for j in remaining.values()
            if all(dep in done_end and done_end[dep] <= t for dep in j["deps"])
        ]
        ready.sort(key=lambda x: (-x["gpus"], -x["duration_min"], x["job_id"]))
        for j in ready:
            dur, need = j["duration_min"], j["gpus"]
            for idx in range(n_nodes):
                if all(usage.get(tt, [0] * n_nodes)[idx] + need <= cap for tt in range(t, t + dur)):
                    for tt in range(t, t + dur):
                        row = usage.setdefault(tt, [0] * n_nodes)
                        row[idx] += need
                    done_end[j["job_id"]] = t + dur
                    schedule.append({"job_id": j["job_id"], "node_id": node_ids[idx], "start_min": t})
                    del remaining[j["job_id"]]
                    break
        t += 1

    (ws / "schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")


def solve_fix_job_array(ws: Path) -> None:
    cfg = json.loads((ws / "sweep_config.json").read_text(encoding="utf-8"))
    n = cfg["num_tasks"]
    gpus = cfg["gpus_per_task"]
    max_throttle = cfg["max_concurrent_gpus_quota"] // gpus

    out_lines = []
    for line in (ws / "sweep.sbatch").read_text(encoding="utf-8").splitlines():
        if line.startswith("#SBATCH --array="):
            out_lines.append(f"#SBATCH --array=0-{n - 1}%{max_throttle}")
        elif line.startswith("#SBATCH --gpus="):
            out_lines.append(f"#SBATCH --gpus={gpus}")
        elif line.startswith("#SBATCH --output="):
            out_lines.append("#SBATCH --output=logs/sweep_%A_%a.out")
        else:
            out_lines.append(line)
    (ws / "sweep.sbatch").write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def solve_recover_preempted(ws: Path) -> None:
    state = json.loads((ws / "preempted_state.json").read_text(encoding="utf-8"))
    budget = state["available_gpu_hours_budget"]
    valid_jobs = [j for j in state["preempted_jobs"] if j["checkpoint_valid"]]

    # Exact 0/1 knapsack DP
    n = len(valid_jobs)
    dp = [[0] * (budget + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost = valid_jobs[i - 1]["remaining_gpu_hours"]
        val = valid_jobs[i - 1]["priority_value"]
        for b in range(budget + 1):
            dp[i][b] = dp[i - 1][b]
            if cost <= b and dp[i - 1][b - cost] + val > dp[i][b]:
                dp[i][b] = dp[i - 1][b - cost] + val

    selected = []
    b = budget
    for i in range(n, 0, -1):
        if dp[i][b] != dp[i - 1][b]:
            selected.append(valid_jobs[i - 1]["job_id"])
            b -= valid_jobs[i - 1]["remaining_gpu_hours"]

    (ws / "resubmit_plan.json").write_text(
        json.dumps({"selected_job_ids": sorted(selected)}, indent=2), encoding="utf-8"
    )


def main() -> None:
    ws = Path.cwd()
    if (ws / "train.sbatch").exists():
        solve_fix_sbatch(ws)
    elif (ws / "jobs.json").exists():
        solve_schedule_makespan(ws)
    elif (ws / "sweep.sbatch").exists():
        solve_fix_job_array(ws)
    elif (ws / "preempted_state.json").exists():
        solve_recover_preempted(ws)
    else:
        raise RuntimeError("Could not detect SlurmGym family from workspace")


if __name__ == "__main__":
    main()
