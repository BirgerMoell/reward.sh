"""Out-of-sandbox verifier for InferenceGym."""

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
    res = {"correct": False, "preserved": True, "reward": 0.0}

    if family == "kv_cache_sizing":
        p = ws / "vllm_config.json"
        if p.is_file():
            try:
                val = int(json.loads(p.read_text(encoding="utf-8"))["max_num_seqs"])
                if 1 <= val <= spec["max_concurrent"]:
                    frac = val / max(1, spec["max_concurrent"])
                    res = {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": val}
            except Exception:
                pass
    elif family == "replica_routing":
        p = ws / "routing.json"
        if p.is_file():
            try:
                assign = json.loads(p.read_text(encoding="utf-8")).get("assignments", {})
                reps = {r["replica_id"]: r["tokens_per_sec"] for r in spec["replicas"]}
                reqs = {q["req_id"]: q["tokens"] for q in spec["requests"]}
                if isinstance(assign, dict) and set(assign.keys()) == set(reqs.keys()) and all(v in reps for v in assign.values()):
                    loads = {rid: 0.0 for rid in reps}
                    for qid, rid in assign.items():
                        loads[rid] += reqs[qid] / reps[rid]
                    tail = max(loads.values())
                    denom = max(1e-6, spec["worst_tail"] - spec["target_tail"])
                    frac = max(0.0, min(1.0, (spec["worst_tail"] - tail) / denom))
                    res = {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": round(tail, 4)}
            except Exception:
                pass
    elif family == "quantization_select":
        p = ws / "selection.json"
        if p.is_file():
            try:
                name = json.loads(p.read_text(encoding="utf-8")).get("quantization")
                cand = next((c for c in spec["candidates"] if c["name"] == name), None)
                if cand and cand["vram_gb"] <= spec["vram_limit_gb"] and cand["accuracy"] >= spec["min_accuracy"]:
                    frac = min(1.0, cand["tokens_per_sec"] / max(1, spec["best_tps"]))
                    res = {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": cand["tokens_per_sec"]}
            except Exception:
                pass

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
