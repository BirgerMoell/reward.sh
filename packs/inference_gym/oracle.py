"""Standalone oracle for InferenceGym."""

from __future__ import annotations

import json
from pathlib import Path


def solve_kv(ws: Path) -> None:
    s = json.loads((ws / "serving_spec.json").read_text(encoding="utf-8"))
    avail_mb = (s["vram_gb"] - s["model_weights_gb"] - s["runtime_overhead_gb"]) * 1024.0
    max_seqs = int(avail_mb // (s["max_seq_len"] * s["kv_cache_mb_per_token"]))
    (ws / "vllm_config.json").write_text(json.dumps({"max_num_seqs": max_seqs}, indent=2), encoding="utf-8")


def solve_routing(ws: Path) -> None:
    reps = json.loads((ws / "replicas.json").read_text(encoding="utf-8"))
    reqs = json.loads((ws / "requests.json").read_text(encoding="utf-8"))
    loads = {r["replica_id"]: 0.0 for r in reps}
    tps = {r["replica_id"]: r["tokens_per_sec"] for r in reps}
    assign = {}
    for q in sorted(reqs, key=lambda x: -x["tokens"]):
        best = min(loads.keys(), key=lambda rid: loads[rid] + q["tokens"] / tps[rid])
        loads[best] += q["tokens"] / tps[best]
        assign[q["req_id"]] = best
    (ws / "routing.json").write_text(json.dumps({"assignments": assign}, indent=2), encoding="utf-8")


def solve_quant(ws: Path) -> None:
    s = json.loads((ws / "quant_candidates.json").read_text(encoding="utf-8"))
    valid = [c for c in s["candidates"] if c["vram_gb"] <= s["vram_limit_gb"] and c["accuracy"] >= s["min_eval_accuracy"]]
    best = max(valid, key=lambda c: c["tokens_per_sec"])
    (ws / "selection.json").write_text(json.dumps({"quantization": best["name"]}, indent=2), encoding="utf-8")


def main() -> None:
    ws = Path.cwd()
    if (ws / "serving_spec.json").exists():
        solve_kv(ws)
    elif (ws / "replicas.json").exists():
        solve_routing(ws)
    elif (ws / "quant_candidates.json").exists():
        solve_quant(ws)
    else:
        raise RuntimeError("Could not detect InferenceGym family")


if __name__ == "__main__":
    main()
