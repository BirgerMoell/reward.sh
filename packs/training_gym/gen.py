"""Procedural generator for TrainingGym (GPU memory, 3D parallelism & LLM stability)."""

from __future__ import annotations

import json
from typing import Optional, Tuple

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "training-gym"
FAMILIES = ("plan_parallelism", "tune_batch_and_accum", "fix_training_instability")


def _eval_parallel_config(
    params_b: float,
    num_layers: int,
    num_nodes: int,
    gpus_per_node: int,
    vram_gb: float,
    tp: int,
    pp: int,
    dp: int,
    act_ckpt: bool,
) -> Tuple[bool, float, float]:
    """Analytical memory (GB/GPU) and relative throughput score."""
    total_gpus = num_nodes * gpus_per_node
    if tp <= 0 or pp <= 0 or dp <= 0 or tp * pp * dp != total_gpus:
        return False, 9999.0, 0.0
    if tp > gpus_per_node or num_layers % pp != 0:
        return False, 9999.0, 0.0

    # Mixed-precision AdamW model state ~ 16 bytes/param sharded across TP * PP (ZeRO-1 shards opt across DP)
    model_mem_gb = (params_b * 16.0) / (tp * pp)
    # Activation memory per GPU
    act_mem_gb = (params_b * (1.2 if act_ckpt else 3.6)) / (tp * pp)
    overhead_gb = 4.0
    total_mem_gb = model_mem_gb + act_mem_gb + overhead_gb
    if total_mem_gb > vram_gb:
        return False, total_mem_gb, 0.0

    # Communication & recompute efficiency model
    tp_eff = 1.0 - 0.04 * (tp - 1)
    pp_eff = 1.0 - 0.06 * (pp - 1)
    ckpt_eff = 0.78 if act_ckpt else 1.0
    throughput = total_gpus * tp_eff * pp_eff * ckpt_eff
    return True, round(total_mem_gb, 2), round(throughput, 4)


def _gen_plan_parallelism(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "plan_parallelism", seed, difficulty)
    configs = [
        (7.0, 32, 2, 8, 80.0),
        (14.0, 40, 4, 8, 80.0),
        (32.0, 64, 8, 8, 80.0),
        (70.0, 80, 16, 8, 80.0),
    ]
    params_b, num_layers, num_nodes, gpus_per_node, vram_gb = configs[min(difficulty, len(configs) - 1)]
    if seed % 2 == 1 and difficulty == 1:
        params_b, num_layers, num_nodes, gpus_per_node, vram_gb = configs[0]

    total_gpus = num_nodes * gpus_per_node
    best_tp_score = 0.0
    worst_tp_score = 1e9
    for tp in (1, 2, 4, 8):
        for pp in (1, 2, 4, 8, 16):
            if total_gpus % (tp * pp) != 0:
                continue
            dp = total_gpus // (tp * pp)
            for ckpt in (False, True):
                ok, _, thr = _eval_parallel_config(params_b, num_layers, num_nodes, gpus_per_node, vram_gb, tp, pp, dp, ckpt)
                if ok:
                    best_tp_score = max(best_tp_score, thr)
                    worst_tp_score = min(worst_tp_score, thr)

    spec_doc = {
        "model": {"params_billions": params_b, "num_layers": num_layers},
        "cluster": {"num_nodes": num_nodes, "gpus_per_node": gpus_per_node, "vram_gb_per_gpu": vram_gb},
        "constraints": {
            "grid": "tp * pp * dp == num_nodes * gpus_per_node",
            "nvlink_locality": "tp <= gpus_per_node",
            "layer_divisibility": "num_layers % pp == 0",
            "memory_formula_gb": "((params_b * 16.0) + (params_b * (1.2 if activation_checkpointing else 3.6))) / (tp * pp) + 4.0 <= vram_gb_per_gpu",
        },
        "throughput_model": "total_gpus * (1 - 0.04*(tp-1)) * (1 - 0.06*(pp-1)) * (0.78 if activation_checkpointing else 1.0)",
    }

    instruction = (
        "# Task: Plan Optimal 3D Parallelism (TP / PP / DP)\n\n"
        "Given `model_cluster_spec.json`, choose `tp`, `pp`, `dp`, and `activation_checkpointing` (bool) "
        "in `parallel_config.json` that satisfy all VRAM and divisibility constraints while maximizing throughput.\n\n"
        "## Output (`parallel_config.json`)\n"
        '```json\n{"tp": 2, "pp": 2, "dp": 4, "activation_checkpointing": false}\n```\n'
    )

    return TaskSpec(
        task_id=f"train-parallel-d{difficulty}-s{seed:04d}",
        pack=PACK, family="plan_parallelism", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"model_cluster_spec.json": json.dumps(spec_doc, indent=2)},
        hidden_spec={
            "family": "plan_parallelism",
            "params_b": params_b, "num_layers": num_layers,
            "num_nodes": num_nodes, "gpus_per_node": gpus_per_node, "vram_gb": vram_gb,
            "best_throughput": best_tp_score, "worst_throughput": worst_tp_score,
        },
        timeout_sec=60, reward_metric="parallelism_throughput_ratio", tags=["training", "megatron", "parallelism", "simulator"],
    )


def _gen_tune_batch_and_accum(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "tune_batch_and_accum", seed, difficulty)
    num_gpus = rng.choice([4, 8, 16])
    vram_gb = 80.0
    model_state_gb = rng.choice([24.0, 32.0, 44.0])
    act_per_sample_gb = rng.choice([2.5, 4.0, 5.5])
    target_global_batch = num_gpus * rng.choice([16, 32, 64])

    valid_mbs = [
        m for m in range(1, target_global_batch // num_gpus + 1)
        if (target_global_batch // num_gpus) % m == 0
        and model_state_gb + m * act_per_sample_gb <= vram_gb
    ]
    best_mbs = max(valid_mbs)

    hw_spec = {
        "num_gpus": num_gpus,
        "vram_gb_per_gpu": vram_gb,
        "model_state_gb": model_state_gb,
        "activation_gb_per_sample": act_per_sample_gb,
        "target_global_batch_size": target_global_batch,
        "rules": (
            "Choose positive integers micro_batch_size and grad_accum_steps such that "
            "micro_batch_size * grad_accum_steps * num_gpus == target_global_batch_size and "
            "model_state_gb + micro_batch_size * activation_gb_per_sample <= vram_gb_per_gpu. "
            "Larger micro_batch_size yields higher GPU utilization reward."
        ),
    }

    instruction = (
        "# Task: Tune Micro-Batch Size and Gradient Accumulation\n\n"
        "Inspect `hardware_spec.json` and write `batch_config.json`:\n"
        '```json\n{"micro_batch_size": 8, "grad_accum_steps": 4}\n```\n'
        "Hit `target_global_batch_size` exactly without exceeding `vram_gb_per_gpu`, maximizing `micro_batch_size`.\n"
    )

    return TaskSpec(
        task_id=f"train-batch-d{difficulty}-s{seed:04d}",
        pack=PACK, family="tune_batch_and_accum", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={"hardware_spec.json": json.dumps(hw_spec, indent=2)},
        hidden_spec={
            "family": "tune_batch_and_accum",
            "hw_spec": hw_spec,
            "best_mbs": best_mbs,
        },
        timeout_sec=60, reward_metric="micro_batch_utilization_ratio", tags=["training", "batch-size", "vram", "simulator"],
    )


def _gen_fix_training_instability(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_training_instability", seed, difficulty)
    spike_step = rng.choice([400, 600, 800])
    ckpt_interval = 200
    safe_ckpt_step = spike_step - ckpt_interval

    metrics_lines = []
    loss = 4.2
    for step in range(100, spike_step + 100, 100):
        if step < spike_step:
            loss = round(max(2.1, loss - 0.3), 3)
            gnorm = round(rng.uniform(0.8, 1.4), 2)
        else:
            loss = float("nan") if difficulty >= 2 else 18.7
            gnorm = 420.5
        metrics_lines.append(json.dumps({"step": step, "loss": None if loss != loss else loss, "grad_norm": gnorm}))

    broken_cfg = {
        "dtype": "fp16",
        "learning_rate": 3e-3,
        "grad_clip_norm": 0.0,
        "resume_from_step": spike_step,
        "available_checkpoints": list(range(ckpt_interval, spike_step + 1, ckpt_interval)),
    }

    stability_policy = {
        "required_dtype": "bf16",
        "max_safe_learning_rate": 6e-4,
        "required_grad_clip_norm_range": [0.5, 1.0],
        "resume_rule": "Must resume from the latest available checkpoint strictly BEFORE the first diverging step (grad_norm > 10 or null/high loss).",
    }

    instruction = (
        "# Task: Recover an Unstable LLM Training Run\n\n"
        "`metrics.jsonl` shows a training run that diverged with exploding gradients / NaN loss.\n\n"
        "## Goal\n"
        "1. Inspect `metrics.jsonl`, `train_config.json`, and `stability_policy.json`.\n"
        "2. Edit `train_config.json` to switch `dtype` to `bf16`, lower `learning_rate` into the safe range, "
        "enable `grad_clip_norm` within `[0.5, 1.0]`, and set `resume_from_step` to the latest healthy checkpoint "
        "strictly before divergence.\n"
    )

    return TaskSpec(
        task_id=f"train-stability-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fix_training_instability", seed=seed, difficulty=difficulty,
        resource_tier="simulator", base_image=BASE_IMAGES["simulator"],
        instruction=instruction,
        workspace_files={
            "metrics.jsonl": "\n".join(metrics_lines) + "\n",
            "train_config.json": json.dumps(broken_cfg, indent=2),
            "stability_policy.json": json.dumps(stability_policy, indent=2),
        },
        hidden_spec={
            "family": "fix_training_instability",
            "safe_ckpt_step": safe_ckpt_step,
            "max_lr": 6e-4,
        },
        timeout_sec=60, reward_metric="stability_recovery_exact", tags=["training", "stability", "nan", "simulator"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "plan_parallelism":
        return _gen_plan_parallelism(seed, difficulty)
    if family == "tune_batch_and_accum":
        return _gen_tune_batch_and_accum(seed, difficulty)
    if family == "fix_training_instability":
        return _gen_fix_training_instability(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
