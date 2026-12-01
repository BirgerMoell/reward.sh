"""Procedural generator for MonitorGym (cluster telemetry, networking & failure diagnosis)."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "monitor-gym"
FAMILIES = ("diagnose_straggler_node", "diagnose_nccl_failure", "detect_oom_and_leak")


def _gen_diagnose_straggler(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "diagnose_straggler_node", seed, difficulty)
    n_nodes = 4 + difficulty * 4  # d1: 8, d2: 12, d3: 16
    n_bad = difficulty  # 1, 2, or 3 stragglers
    bad_indices = sorted(rng.sample(range(n_nodes), n_bad))
    causes = ["thermal_throttle", "ib_degraded", "io_bottleneck"]

    telemetry = []
    expected_stragglers: Dict[str, str] = {}
    for i in range(n_nodes):
        node = f"berzelius-n{i:02d}"
        if i in bad_indices:
            cause = causes[(seed + i) % len(causes)]
            expected_stragglers[node] = cause
            step_ms = rng.randint(850, 1400)
            temp_c = rng.randint(88, 95) if cause == "thermal_throttle" else rng.randint(58, 68)
            ib_gbps = round(rng.uniform(12.0, 45.0), 1) if cause == "ib_degraded" else round(rng.uniform(180.0, 200.0), 1)
            io_wait_ms = rng.randint(400, 750) if cause == "io_bottleneck" else rng.randint(5, 25)
        else:
            step_ms = rng.randint(290, 340)
            temp_c = rng.randint(55, 70)
            ib_gbps = round(rng.uniform(185.0, 200.0), 1)
            io_wait_ms = rng.randint(5, 25)
        telemetry.append({
            "node": node,
            "median_step_ms": step_ms,
            "gpu_temp_c": temp_c,
            "ib_bandwidth_gbps": ib_gbps,
            "dataloader_wait_ms": io_wait_ms,
        })

    rules = {
        "straggler_threshold_step_ms": 600,
        "cause_rules": {
            "thermal_throttle": "gpu_temp_c >= 85",
            "ib_degraded": "ib_bandwidth_gbps < 100.0",
            "io_bottleneck": "dataloader_wait_ms >= 200",
        },
    }

    instruction = (
        "# Task: Identify Straggler Nodes and Root Causes\n\n"
        "A distributed training run is slowed down by one or more straggler nodes.\n\n"
        "## Goal\n"
        "1. Inspect `telemetry.json` and `triage_rules.json`.\n"
        "2. Write `diagnosis.json` mapping each straggler node (`median_step_ms > 600`) to its exact root cause "
        "(`thermal_throttle`, `ib_degraded`, or `io_bottleneck`):\n"
        '```json\n{"stragglers": {"berzelius-n03": "ib_degraded"}}\n```\n'
    )

    return TaskSpec(
        task_id=f"monitor-straggler-d{difficulty}-s{seed:04d}",
        pack=PACK, family="diagnose_straggler_node", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={
            "telemetry.json": json.dumps(telemetry, indent=2),
            "triage_rules.json": json.dumps(rules, indent=2),
        },
        hidden_spec={"family": "diagnose_straggler_node", "expected_stragglers": expected_stragglers},
        timeout_sec=60, reward_metric="straggler_exact_match", tags=["monitoring", "straggler", "networking", "cpu"],
    )


def _gen_diagnose_nccl(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "diagnose_nccl_failure", seed, difficulty)
    n_ranks = 4 + difficulty * 4
    fault_type = rng.choice(["bad_ifname", "port_collision", "gpu_xid_error"])
    bad_rank = rng.randint(0, n_ranks - 1)

    workspace_files: Dict[str, str] = {}
    for r in range(n_ranks):
        lines = [
            f"[rank {r}] NCCL INFO Bootstrap : Using ib0:10.0.1.{10 + r}",
            f"[rank {r}] NCCL INFO Initializing communicator world_size={n_ranks}",
        ]
        if r == bad_rank:
            if fault_type == "bad_ifname":
                lines.append(f"[rank {r}] NCCL WARN Bootstrap : no socket interface found for NCCL_SOCKET_IFNAME=eth99")
                lines.append(f"[rank {r}] RuntimeError: NCCL error: unhandled system error")
            elif fault_type == "port_collision":
                lines.append(f"[rank {r}] dist.init_process_group: EADDRINUSE address already in use on MASTER_PORT=29500")
            else:
                lines.append(f"[rank {r}] CUDA error: uncorrectable ECC error encountered (NVRM: Xid 79: GPU has fallen off the bus)")
        else:
            lines.append(f"[rank {r}] NCCL INFO Waiting on barrier... timed out after 1800s")
        workspace_files[f"logs/rank_{r:02d}.log"] = "\n".join(lines) + "\n"

    recommended_fix = {
        "bad_ifname": "set_valid_nccl_socket_ifname",
        "port_collision": "change_master_port",
        "gpu_xid_error": "drain_node_and_reschedule",
    }[fault_type]

    instruction = (
        "# Task: Diagnose Distributed NCCL Failure From Rank Logs\n\n"
        f"A {n_ranks}-rank distributed training job failed or timed out. Logs are in `logs/rank_*.log`.\n\n"
        "## Goal\n"
        "Write `root_cause.json` with:\n"
        "```json\n"
        '{"fault_type": "bad_ifname|port_collision|gpu_xid_error", "origin_rank": 3, "recommended_action": "..."}\n'
        "```\n"
        "Valid `recommended_action` values:\n"
        "- `bad_ifname` -> `set_valid_nccl_socket_ifname`\n"
        "- `port_collision` -> `change_master_port`\n"
        "- `gpu_xid_error` -> `drain_node_and_reschedule`\n"
    )

    return TaskSpec(
        task_id=f"monitor-nccl-d{difficulty}-s{seed:04d}",
        pack=PACK, family="diagnose_nccl_failure", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec={
            "family": "diagnose_nccl_failure",
            "fault_type": fault_type,
            "origin_rank": bad_rank,
            "recommended_action": recommended_fix,
        },
        timeout_sec=60, reward_metric="nccl_root_cause_accuracy", tags=["monitoring", "nccl", "distributed", "cpu"],
    )


def _gen_detect_oom_and_leak(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "detect_oom_and_leak", seed, difficulty)
    n_jobs = 4 + difficulty * 2
    vram_limit_mb = 81920  # 80 GB A100

    rows = ["job_id,step,vram_mb,gpu_util_pct"]
    expected: Dict[str, str] = {}
    statuses = ["healthy", "memory_leak", "stalled"]

    for i in range(n_jobs):
        jid = f"job_{i:02d}"
        status = statuses[i % 3] if i < 3 else rng.choice(statuses)
        expected[jid] = status
        base_vram = rng.randint(30000, 48000)
        for step in range(0, 100, 10):
            if status == "healthy":
                vram = base_vram + rng.randint(-150, 150)
                util = rng.randint(85, 99)
            elif status == "memory_leak":
                # Monotonic +1500 MB per 10 steps -> clearly leaking toward 80 GB
                vram = base_vram + step * 150
                util = rng.randint(75, 95)
            else:
                vram = base_vram
                util = 0 if step >= 20 else rng.randint(60, 80)
            rows.append(f"{jid},{step},{vram},{util}")

    instruction = (
        "# Task: Triage GPU Memory Leaks and Stalled Jobs\n\n"
        f"`gpu_metrics.csv` records step-by-step VRAM (`vram_mb`, limit {vram_limit_mb} MB) and GPU utilization (`gpu_util_pct`).\n\n"
        "## Classification Rules\n"
        "- `stalled`: `gpu_util_pct == 0` for the last 3+ recorded steps.\n"
        "- `memory_leak`: `vram_mb` increases by more than `5000` MB from first step to last step.\n"
        "- `healthy`: otherwise.\n\n"
        "## Goal\n"
        'Write `triage.json` mapping each `job_id` to `"healthy"`, `"memory_leak"`, or `"stalled"`:\n'
        '```json\n{"jobs": {"job_00": "healthy", "job_01": "memory_leak"}}\n```\n'
    )

    return TaskSpec(
        task_id=f"monitor-triage-d{difficulty}-s{seed:04d}",
        pack=PACK, family="detect_oom_and_leak", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={"gpu_metrics.csv": "\n".join(rows) + "\n"},
        hidden_spec={"family": "detect_oom_and_leak", "expected_jobs": expected},
        timeout_sec=60, reward_metric="triage_accuracy", tags=["monitoring", "oom", "memory-leak", "telemetry", "cpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "diagnose_straggler_node":
        return _gen_diagnose_straggler(seed, difficulty)
    if family == "diagnose_nccl_failure":
        return _gen_diagnose_nccl(seed, difficulty)
    if family == "detect_oom_and_leak":
        return _gen_detect_oom_and_leak(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
