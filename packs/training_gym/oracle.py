"""Standalone oracle for TrainingGym."""

from __future__ import annotations

import json
from pathlib import Path


def solve_parallelism(ws: Path) -> None:
    doc = json.loads((ws / "model_cluster_spec.json").read_text(encoding="utf-8"))
    params_b = doc["model"]["params_billions"]
    num_layers = doc["model"]["num_layers"]
    num_nodes = doc["cluster"]["num_nodes"]
    gpn = doc["cluster"]["gpus_per_node"]
    vram = doc["cluster"]["vram_gb_per_gpu"]
    total = num_nodes * gpn

    best = None
    best_thr = -1.0
    for tp in range(1, gpn + 1):
        for pp in range(1, num_layers + 1):
            if num_layers % pp != 0 or total % (tp * pp) != 0:
                continue
            dp = total // (tp * pp)
            for ckpt in (False, True):
                mem = (params_b * 16.0 + params_b * (1.2 if ckpt else 3.6)) / (tp * pp) + 4.0
                if mem <= vram:
                    thr = total * (1.0 - 0.04 * (tp - 1)) * (1.0 - 0.06 * (pp - 1)) * (0.78 if ckpt else 1.0)
                    if thr > best_thr:
                        best_thr = thr
                        best = {"tp": tp, "pp": pp, "dp": dp, "activation_checkpointing": ckpt}
    (ws / "parallel_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


def solve_batch_and_accum(ws: Path) -> None:
    hw = json.loads((ws / "hardware_spec.json").read_text(encoding="utf-8"))
    per_gpu_total = hw["target_global_batch_size"] // hw["num_gpus"]
    best_mbs = 1
    for m in range(1, per_gpu_total + 1):
        if per_gpu_total % m == 0 and hw["model_state_gb"] + m * hw["activation_gb_per_sample"] <= hw["vram_gb_per_gpu"]:
            best_mbs = m
    out = {"micro_batch_size": best_mbs, "grad_accum_steps": per_gpu_total // best_mbs}
    (ws / "batch_config.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def solve_instability(ws: Path) -> None:
    cfg = json.loads((ws / "train_config.json").read_text(encoding="utf-8"))
    pol = json.loads((ws / "stability_policy.json").read_text(encoding="utf-8"))
    first_bad = None
    for line in (ws / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("loss") is None or row.get("loss", 0) > 10.0 or row.get("grad_norm", 0) > 10.0:
            first_bad = row["step"]
            break
    safe_ckpts = [s for s in cfg["available_checkpoints"] if first_bad is None or s < first_bad]
    cfg["dtype"] = pol["required_dtype"]
    cfg["learning_rate"] = pol["max_safe_learning_rate"] * 0.5
    cfg["grad_clip_norm"] = 1.0
    cfg["resume_from_step"] = max(safe_ckpts)
    (ws / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def main() -> None:
    ws = Path.cwd()
    if (ws / "model_cluster_spec.json").exists():
        solve_parallelism(ws)
    elif (ws / "hardware_spec.json").exists():
        solve_batch_and_accum(ws)
    elif (ws / "stability_policy.json").exists():
        solve_instability(ws)
    else:
        raise RuntimeError("Could not detect TrainingGym family")


if __name__ == "__main__":
    main()
