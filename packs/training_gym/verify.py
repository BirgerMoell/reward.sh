"""Out-of-sandbox verifier for TrainingGym."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def verify_parallelism(ws: Path, spec: dict) -> dict:
    p = ws / "parallel_config.json"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        tp, pp, dp = int(cfg["tp"]), int(cfg["pp"]), int(cfg["dp"])
        ckpt = cfg["activation_checkpointing"]
        if not isinstance(ckpt, bool):
            return {"correct": False, "preserved": True, "reward": 0.0}
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}

    total = spec["num_nodes"] * spec["gpus_per_node"]
    if tp <= 0 or pp <= 0 or dp <= 0 or tp * pp * dp != total:
        return {"correct": False, "preserved": True, "reward": 0.0}
    if tp > spec["gpus_per_node"] or spec["num_layers"] % pp != 0:
        return {"correct": False, "preserved": True, "reward": 0.0}

    pb = spec["params_b"]
    mem = (pb * 16.0 + pb * (1.2 if ckpt else 3.6)) / (tp * pp) + 4.0
    if mem > spec["vram_gb"]:
        return {"correct": False, "preserved": True, "reward": 0.0}

    thr = total * (1.0 - 0.04 * (tp - 1)) * (1.0 - 0.06 * (pp - 1)) * (0.78 if ckpt else 1.0)
    best, worst = spec["best_throughput"], spec["worst_throughput"]
    frac = 1.0 if best <= worst else max(0.0, min(1.0, (thr - worst) / (best - worst)))
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": round(thr, 3)}


def verify_batch_and_accum(ws: Path, spec: dict) -> dict:
    p = ws / "batch_config.json"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        mbs, acc = int(cfg["micro_batch_size"]), int(cfg["grad_accum_steps"])
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}

    hw = spec["hw_spec"]
    if mbs <= 0 or acc <= 0:
        return {"correct": False, "preserved": True, "reward": 0.0}
    if mbs * acc * hw["num_gpus"] != hw["target_global_batch_size"]:
        return {"correct": False, "preserved": True, "reward": 0.0}
    if hw["model_state_gb"] + mbs * hw["activation_gb_per_sample"] > hw["vram_gb_per_gpu"]:
        return {"correct": False, "preserved": True, "reward": 0.0}

    frac = min(1.0, mbs / max(1, spec["best_mbs"]))
    return {"correct": True, "preserved": True, "reward": round(0.2 + 0.8 * frac, 6), "achieved": mbs}


def verify_instability(ws: Path, spec: dict) -> dict:
    p = ws / "train_config.json"
    if not p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0}
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        dtype = cfg.get("dtype")
        lr = float(cfg.get("learning_rate", 1.0))
        clip = float(cfg.get("grad_clip_norm", 0.0))
        resume = int(cfg.get("resume_from_step", -1))
    except Exception:
        return {"correct": False, "preserved": True, "reward": 0.0}

    correct = (
        dtype == "bf16"
        and 0.0 < lr <= spec["max_lr"]
        and 0.5 <= clip <= 1.0
        and resume == spec["safe_ckpt_step"]
    )
    return {"correct": correct, "preserved": True, "reward": 1.0 if correct else 0.0}


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    if family == "plan_parallelism":
        res = verify_parallelism(ws, spec)
    elif family == "tune_batch_and_accum":
        res = verify_batch_and_accum(ws, spec)
    elif family == "fix_training_instability":
        res = verify_instability(ws, spec)
    else:
        res = {"correct": False, "preserved": False, "reward": 0.0}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
