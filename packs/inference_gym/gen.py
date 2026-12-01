"""Procedural generator for InferenceGym (LLM serving & KV-cache optimization)."""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "inference-gym"
FAMILIES = ("kv_cache_sizing", "replica_routing", "quantization_select")


def _gen_kv_cache_sizing(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "kv_cache_sizing", seed, difficulty)
    vram_gb = rng.choice([80.0, 141.0])
    weights_gb = rng.choice([16.0, 28.0, 42.0])
    overhead_gb = 4.0
    kv_per_token_mb = rng.choice([0.125, 0.25, 0.5])
    max_seq_len = rng.choice([4096, 8192, 16384])

    avail_mb = (vram_gb - weights_gb - overhead_gb) * 1024.0
    kv_per_req_mb = max_seq_len * kv_per_token_mb
    max_concurrent = int(avail_mb // kv_per_req_mb)

    spec_doc = {
        "vram_gb": vram_gb,
        "model_weights_gb": weights_gb,
        "runtime_overhead_gb": overhead_gb,
        "kv_cache_mb_per_token": kv_per_token_mb,
        "max_seq_len": max_seq_len,
        "formula": "total_kv_mb = max_num_seqs * max_seq_len * kv_cache_mb_per_token <= (vram_gb - model_weights_gb - runtime_overhead_gb) * 1024",
    }

    instruction = (
        "# Task: Maximize Concurrent LLM Requests Under KV-Cache VRAM Budget\n\n"
        "Inspect `serving_spec.json` and write `vllm_config.json` with `max_num_seqs` (positive integer) "
        "that fits strictly within GPU VRAM without OOM while maximizing concurrent requests.\n"
        '```json\n{"max_num_seqs": 32}\n```\n'
    )

    return TaskSpec(
        task_id=f"infer-kv-d{difficulty}-s{seed:04d}",
        pack=PACK, family="kv_cache_sizing", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"serving_spec.json": json.dumps(spec_doc, indent=2)},
        hidden_spec={"family": "kv_cache_sizing", "max_concurrent": max_concurrent},
        timeout_sec=60, reward_metric="kv_cache_concurrency_ratio", tags=["inference", "kv-cache", "vllm", "simulator"],
    )


def _gen_replica_routing(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "replica_routing", seed, difficulty)
    n_replicas = 2 + difficulty
    n_reqs = 8 + difficulty * 6
    replicas = [{"replica_id": f"rep_{i}", "tokens_per_sec": rng.choice([800, 1200, 1600])} for i in range(n_replicas)]
    requests = [{"req_id": f"req_{j:02d}", "tokens": rng.choice([256, 512, 1024, 2048, 4096])} for j in range(n_reqs)]

    # Reference LPT greedy tail latency
    loads = [0.0] * n_replicas
    for r in sorted(requests, key=lambda x: -x["tokens"]):
        best_i = min(range(n_replicas), key=lambda i: loads[i] + r["tokens"] / replicas[i]["tokens_per_sec"])
        loads[best_i] += r["tokens"] / replicas[best_i]["tokens_per_sec"]
    target_tail = max(loads)
    worst_tail = sum(r["tokens"] for r in requests) / min(rep["tokens_per_sec"] for rep in replicas)

    instruction = (
        "# Task: Minimize Tail Latency Across Heterogeneous Inference Replicas\n\n"
        "Assign every request in `requests.json` to a replica in `replicas.json` to minimize the maximum "
        "total processing time (`sum(tokens) / tokens_per_sec`) across replicas.\n\n"
        'Write `routing.json`: `{"assignments": {"req_00": "rep_0", ...}}`.\n'
    )

    return TaskSpec(
        task_id=f"infer-route-d{difficulty}-s{seed:04d}",
        pack=PACK, family="replica_routing", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={
            "replicas.json": json.dumps(replicas, indent=2),
            "requests.json": json.dumps(requests, indent=2),
        },
        hidden_spec={
            "family": "replica_routing",
            "replicas": replicas,
            "requests": requests,
            "target_tail": target_tail,
            "worst_tail": worst_tail,
        },
        timeout_sec=60, reward_metric="tail_latency_reduction", tags=["inference", "routing", "latency", "simulator"],
    )


def _gen_quantization_select(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "quantization_select", seed, difficulty)
    vram_limit_gb = rng.choice([40.0, 80.0])
    min_accuracy = round(rng.uniform(0.76, 0.84), 2)

    options = [
        {"name": "fp16", "vram_gb": 68.0, "accuracy": 0.88, "tokens_per_sec": 950},
        {"name": "fp8", "vram_gb": 36.0, "accuracy": 0.87, "tokens_per_sec": 1750},
        {"name": "int8", "vram_gb": 38.0, "accuracy": 0.85, "tokens_per_sec": 1520},
        {"name": "awq_int4", "vram_gb": 20.0, "accuracy": 0.82, "tokens_per_sec": 2400},
        {"name": "gptq_int4", "vram_gb": 21.0, "accuracy": 0.79, "tokens_per_sec": 2250},
        {"name": "nf3", "vram_gb": 15.0, "accuracy": 0.71, "tokens_per_sec": 2900},
    ]
    valid = [o for o in options if o["vram_gb"] <= vram_limit_gb and o["accuracy"] >= min_accuracy]
    best = max(valid, key=lambda o: o["tokens_per_sec"])

    spec_doc = {
        "vram_limit_gb": vram_limit_gb,
        "min_eval_accuracy": min_accuracy,
        "candidates": options,
        "rule": "Select the candidate with vram_gb <= vram_limit_gb and accuracy >= min_eval_accuracy that maximizes tokens_per_sec.",
    }

    instruction = (
        "# Task: Select Optimal Quantization Under Quality & VRAM Constraints\n\n"
        "Inspect `quant_candidates.json` and write `selection.json`:\n"
        '```json\n{"quantization": "fp8"}\n```\n'
    )

    return TaskSpec(
        task_id=f"infer-quant-d{difficulty}-s{seed:04d}",
        pack=PACK, family="quantization_select", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"quant_candidates.json": json.dumps(spec_doc, indent=2)},
        hidden_spec={
            "family": "quantization_select",
            "vram_limit_gb": vram_limit_gb,
            "min_accuracy": min_accuracy,
            "candidates": options,
            "best_tps": best["tokens_per_sec"],
        },
        timeout_sec=60, reward_metric="quality_constrained_throughput", tags=["inference", "quantization", "simulator"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "kv_cache_sizing":
        return _gen_kv_cache_sizing(seed, difficulty)
    if family == "replica_routing":
        return _gen_replica_routing(seed, difficulty)
    if family == "quantization_select":
        return _gen_quantization_select(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
