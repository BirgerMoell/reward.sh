"""Procedural generator for SlurmGym (discrete-event HPC scheduling tasks)."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "slurm-gym"
FAMILIES = ("fix_sbatch", "schedule_makespan", "fix_job_array", "recover_preempted_jobs")


def _gen_fix_sbatch(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_sbatch", seed, difficulty)
    account = f"naiss2026-22-{rng.randint(100, 999)}"
    gpus_needed = rng.choice([1, 2, 4, 8])
    est_minutes = rng.choice([45, 90, 180, 300])
    mem_gb_needed = gpus_needed * rng.choice([32, 48, 64])

    partitions = {
        "berzelius-a100": {"max_gpus_per_node": 8, "max_time_min": 4320, "max_mem_gb": 1024},
        "alvis-a40": {"max_gpus_per_node": 4, "max_time_min": 2880, "max_mem_gb": 512},
        "debug": {"max_gpus_per_node": 2, "max_time_min": 60, "max_mem_gb": 128},
    }
    valid_parts = [
        name for name, p in partitions.items()
        if p["max_gpus_per_node"] >= gpus_needed
        and p["max_time_min"] >= est_minutes
        and p["max_mem_gb"] >= mem_gb_needed
    ]
    if not valid_parts:
        gpus_needed, est_minutes, mem_gb_needed = 4, 120, 192

    cluster_spec = {
        "valid_accounts": [account],
        "partitions": partitions,
        "workload_requirements": {
            "min_gpus": gpus_needed,
            "min_time_min": est_minutes,
            "min_mem_gb": mem_gb_needed,
        },
        "efficiency_rule": "Request exact required GPUs and tight wall time to avoid wasting allocation hours.",
    }

    bad_part = "debug" if gpus_needed > 2 or est_minutes > 60 else "nonexistent-gpu"
    bad_gpus = 16 if difficulty >= 2 else 0
    bad_time = "72:00:00" if difficulty >= 2 else "00:10:00"
    bad_account = "wrong-account-000" if difficulty >= 3 else account

    sbatch = (
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name=train_{seed}\n"
        f"#SBATCH --account={bad_account}\n"
        f"#SBATCH --partition={bad_part}\n"
        f"#SBATCH --gpus={bad_gpus}\n"
        f"#SBATCH --mem=8G\n"
        f"#SBATCH --time={bad_time}\n\n"
        "python3 train.py --epochs 10\n"
    )

    instruction = (
        "# Task: Fix and Right-Size a Slurm Submission Script\n\n"
        "`train.sbatch` fails cluster admission checks or wastes allocation resources.\n\n"
        "## Goal\n"
        "1. Inspect `cluster_spec.json` for valid accounts, partition limits, and workload requirements.\n"
        "2. Edit `train.sbatch` so `#SBATCH --account`, `--partition`, `--gpus`, `--mem` (in `G`), "
        "and `--time` (`HH:MM:SS`) satisfy both workload requirements and partition limits.\n"
        "3. Request tight resources to maximize efficiency reward.\n"
    )

    return TaskSpec(
        task_id=f"slurm-sbatch-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="fix_sbatch",
        seed=seed,
        difficulty=difficulty,
        resource_tier="simulator",
        base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"cluster_spec.json": json.dumps(cluster_spec, indent=2), "train.sbatch": sbatch},
        hidden_spec={"family": "fix_sbatch", "cluster_spec": cluster_spec},
        timeout_sec=60,
        reward_metric="submission_validity_and_efficiency",
        tags=["slurm", "sbatch", "hpc", "simulator"],
    )


def _greedy_makespan(n_nodes: int, gpus_per_node: int, jobs: List[dict]) -> int:
    remaining = {j["job_id"]: j for j in jobs}
    done_end: Dict[str, int] = {}
    usage: Dict[int, List[int]] = {}
    t = 0
    while remaining:
        ready = [
            j for j in remaining.values()
            if all(dep in done_end and done_end[dep] <= t for dep in j["deps"])
        ]
        ready.sort(key=lambda x: (-x["gpus"], -x["duration_min"], x["job_id"]))
        for j in ready:
            dur, need = j["duration_min"], j["gpus"]
            placed_node = None
            for node_idx in range(n_nodes):
                if all(usage.get(tt, [0] * n_nodes)[node_idx] + need <= gpus_per_node for tt in range(t, t + dur)):
                    placed_node = node_idx
                    break
            if placed_node is not None:
                for tt in range(t, t + dur):
                    row = usage.setdefault(tt, [0] * n_nodes)
                    row[placed_node] += need
                done_end[j["job_id"]] = t + dur
                del remaining[j["job_id"]]
        t += 1
    return max(done_end.values()) if done_end else 0


def _gen_schedule_makespan(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "schedule_makespan", seed, difficulty)
    n_nodes = 2 + difficulty
    gpus_per_node = 8
    n_jobs = 6 + difficulty * 4

    jobs = []
    for i in range(n_jobs):
        deps: List[str] = []
        if i >= 2 and difficulty >= 2 and rng.random() < 0.35:
            deps = [f"job_{rng.randint(0, i - 1):02d}"]
        jobs.append({
            "job_id": f"job_{i:02d}",
            "gpus": rng.choice([1, 2, 4, 8]),
            "duration_min": rng.choice([10, 15, 20, 30, 45, 60]),
            "deps": deps,
        })

    serial_makespan = sum(j["duration_min"] for j in jobs)
    target_makespan = _greedy_makespan(n_nodes, gpus_per_node, jobs)
    cluster_spec = {"num_nodes": n_nodes, "gpus_per_node": gpus_per_node, "node_ids": [f"node_{i}" for i in range(n_nodes)]}

    instruction = (
        "# Task: Minimize Cluster Makespan Under GPU & Dependency Constraints\n\n"
        "You are given a cluster topology in `cluster_spec.json` and a batch of GPU jobs in `jobs.json`.\n\n"
        "## Goal\n"
        'Write `schedule.json` as `[{"job_id": "job_00", "node_id": "node_0", "start_min": 0}, ...]` '
        "respecting node GPU capacity and dependency DAGs while minimizing total makespan.\n"
    )

    return TaskSpec(
        task_id=f"slurm-makespan-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="schedule_makespan",
        seed=seed,
        difficulty=difficulty,
        resource_tier="simulator",
        base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"cluster_spec.json": json.dumps(cluster_spec, indent=2), "jobs.json": json.dumps(jobs, indent=2)},
        hidden_spec={
            "family": "schedule_makespan",
            "cluster_spec": cluster_spec,
            "jobs": jobs,
            "serial_makespan": serial_makespan,
            "target_makespan": target_makespan,
        },
        timeout_sec=60,
        reward_metric="makespan_reduction",
        tags=["slurm", "scheduling", "makespan", "simulator"],
    )


def _gen_fix_job_array(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_job_array", seed, difficulty)
    num_tasks = rng.choice([16, 24, 32, 48])
    gpus_per_task = rng.choice([1, 2])
    max_concurrent_gpus = rng.choice([8, 12, 16])
    max_throttle = max_concurrent_gpus // gpus_per_task

    sweep_config = {
        "num_tasks": num_tasks,
        "index_base": 0,
        "gpus_per_task": gpus_per_task,
        "max_concurrent_gpus_quota": max_concurrent_gpus,
        "log_pattern_requirement": "Must include both %A and %a so array tasks never overwrite each other's logs.",
    }

    bad_array = f"1-{num_tasks}%{max_throttle * 4}" if difficulty >= 2 else f"0-{num_tasks}%99"
    bad_out = "logs/sweep.out"  # missing %A and %a!
    sbatch = (
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name=sweep_{seed}\n"
        f"#SBATCH --array={bad_array}\n"
        f"#SBATCH --gpus={gpus_per_task * 2 if difficulty >= 3 else gpus_per_task}\n"
        f"#SBATCH --output={bad_out}\n\n"
        "python3 eval_sweep.py --idx $SLURM_ARRAY_TASK_ID\n"
    )

    instruction = (
        "# Task: Fix Slurm Job Array Throttle & Log Collisions\n\n"
        "`sweep.sbatch` violates the cluster's concurrent GPU quota or has off-by-one array bounds / log collisions.\n\n"
        "## Goal\n"
        "1. Read `sweep_config.json`.\n"
        "2. Fix `#SBATCH --array=0-<N-1>%<max_concurrent>`, `#SBATCH --gpus=<gpus_per_task>`, and "
        "`#SBATCH --output=logs/sweep_%A_%a.out` in `sweep.sbatch`.\n"
        "3. Maximize concurrency up to `max_concurrent_gpus_quota // gpus_per_task` without exceeding quota.\n"
    )

    return TaskSpec(
        task_id=f"slurm-array-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="fix_job_array",
        seed=seed,
        difficulty=difficulty,
        resource_tier="simulator",
        base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"sweep_config.json": json.dumps(sweep_config, indent=2), "sweep.sbatch": sbatch},
        hidden_spec={
            "family": "fix_job_array",
            "num_tasks": num_tasks,
            "gpus_per_task": gpus_per_task,
            "max_throttle": max_throttle,
        },
        timeout_sec=60,
        reward_metric="array_concurrency_efficiency",
        tags=["slurm", "job-array", "hpc", "simulator"],
    )


def _knapsack_best_value(jobs: List[dict], budget: int) -> int:
    dp = [0] * (budget + 1)
    for j in jobs:
        if not j["checkpoint_valid"]:
            continue
        cost = j["remaining_gpu_hours"]
        val = j["priority_value"]
        for b in range(budget, cost - 1, -1):
            if dp[b - cost] + val > dp[b]:
                dp[b] = dp[b - cost] + val
    return dp[budget]


def _gen_recover_preempted_jobs(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "recover_preempted_jobs", seed, difficulty)
    n_jobs = 5 + difficulty * 3
    jobs = []
    for i in range(n_jobs):
        valid = rng.random() > 0.2
        rem = rng.randint(4, 24)
        val = rng.randint(10, 100)
        jobs.append({
            "job_id": f"preempt_{i:02d}",
            "checkpoint_path": f"ckpts/preempt_{i:02d}_step_{rng.randint(100, 900)}.pt",
            "checkpoint_valid": valid,
            "remaining_gpu_hours": rem,
            "priority_value": val,
        })
    # Guarantee at least 3 valid jobs
    for i in range(3):
        jobs[i]["checkpoint_valid"] = True

    total_valid_cost = sum(j["remaining_gpu_hours"] for j in jobs if j["checkpoint_valid"])
    budget = max(16, int(total_valid_cost * 0.55))
    optimal_val = _knapsack_best_value(jobs, budget)

    state = {
        "available_gpu_hours_budget": budget,
        "preempted_jobs": jobs,
        "rule": (
            "Select a subset of jobs with checkpoint_valid == true whose total remaining_gpu_hours "
            "does not exceed available_gpu_hours_budget, maximizing total priority_value."
        ),
    }

    instruction = (
        "# Task: Recover Preempted Jobs Under Fixed GPU-Hour Allocation\n\n"
        "A cluster maintenance event preempted several training runs listed in `preempted_state.json`.\n\n"
        "## Goal\n"
        "Write `resubmit_plan.json` with:\n"
        '```json\n{"selected_job_ids": ["preempt_00", ...]}\n```\n'
        "1. Only include jobs where `checkpoint_valid` is `true` (no duplicates).\n"
        "2. Total `remaining_gpu_hours` of selected jobs must be `<= available_gpu_hours_budget`.\n"
        "3. Natural reward scales with total `priority_value` recovered relative to the optimal subset.\n"
    )

    return TaskSpec(
        task_id=f"slurm-preempt-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="recover_preempted_jobs",
        seed=seed,
        difficulty=difficulty,
        resource_tier="simulator",
        base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"preempted_state.json": json.dumps(state, indent=2)},
        hidden_spec={
            "family": "recover_preempted_jobs",
            "budget": budget,
            "jobs": jobs,
            "optimal_value": optimal_val,
        },
        timeout_sec=60,
        reward_metric="recovered_priority_value_ratio",
        tags=["slurm", "preemption", "budget", "simulator"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "fix_sbatch":
        return _gen_fix_sbatch(seed, difficulty)
    if family == "schedule_makespan":
        return _gen_schedule_makespan(seed, difficulty)
    if family == "fix_job_array":
        return _gen_fix_job_array(seed, difficulty)
    if family == "recover_preempted_jobs":
        return _gen_recover_preempted_jobs(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
