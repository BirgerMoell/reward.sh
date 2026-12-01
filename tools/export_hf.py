#!/usr/bin/env python3
"""Export all packs into a Hugging Face multi-config dataset (naiss-se ready)
plus materialized Harbor sample tasks.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import GITHUB_URL, HF_DATASET_ID, LICENSE, PROJECT_NAME, PROJECT_TAGLINE
from core.schema import materialize_harbor_task


def build_hf_export(train_per_cell: int = 40, eval_per_cell: int = 5) -> None:
    dist = ROOT / "hf_dist"
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir(parents=True)

    pack_dirs = sorted(p.parent for p in (ROOT / "packs").glob("*/pack.json"))
    configs_yaml = []
    summary_rows = []
    total_tasks = 0
    total_families = 0

    for pd in pack_dirs:
        meta = json.loads((pd / "pack.json").read_text(encoding="utf-8"))
        mod = importlib.import_module(f"packs.{meta['module']}.gen")
        pack_slug = meta["name"]
        total_families += len(meta["families"])

        data_dir = dist / "data" / pack_slug
        data_dir.mkdir(parents=True, exist_ok=True)

        train_rows = []
        eval_rows = []
        sample_written = False

        for family in meta["families"]:
            for diff in meta["difficulty_levels"]:
                for s in range(train_per_cell):
                    task = mod.generate(seed=s, difficulty=diff, family=family)
                    train_rows.append(task.to_manifest_row())
                    if not sample_written:
                        materialize_harbor_task(
                            task,
                            dist / "harbor_samples" / pack_slug / task.task_id,
                            pd / "oracle.py",
                            pd / "verify.py",
                        )
                        sample_written = True
                for s in range(1000, 1000 + eval_per_cell):
                    task = mod.generate(seed=s, difficulty=diff, family=family)
                    eval_rows.append(task.to_manifest_row())

        (data_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
        )
        (data_dir / "eval.jsonl").write_text(
            "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
        )

        configs_yaml.append(
            f"- config_name: {pack_slug}\n"
            f"  data_files:\n"
            f"  - split: train\n"
            f"    path: data/{pack_slug}/train.jsonl\n"
            f"  - split: eval\n"
            f"    path: data/{pack_slug}/eval.jsonl"
        )
        total_tasks += len(train_rows) + len(eval_rows)
        summary_rows.append(
            f"| `{pack_slug}` | {meta['title']} | `{meta['resource_tier']}` | "
            f"{len(meta['families'])} | {len(train_rows)} | {len(eval_rows)} | {meta['summary']} |"
        )

    readme = f"""---
pretty_name: {PROJECT_NAME}
license: {LICENSE.lower()}
language:
- en
task_categories:
- other
tags:
- rl-environment
- harbor
- agents
- reinforcement-learning
- verifiable-rewards
- hpc
- slurm
- kernels
- tinygrad
- triton
- cuda
size_categories:
- 1K<n<10K
configs:
{chr(10).join(configs_yaml)}
---

# {PROJECT_NAME}

{PROJECT_TAGLINE}

Hosted by **[NAISS](https://huggingface.co/naiss-se)** (National Academic Infrastructure for Supercomputing in Sweden).
Source generators, Harbor runners, isolated GPU benchmark harness, and contributor specification live at [{GITHUB_URL}]({GITHUB_URL}).

## Why {PROJECT_NAME}?

Most coding benchmarks reward functional correctness or judge preferences. {PROJECT_NAME} trains RL agents against **physical reality on real clusters and GPUs**:

- **Hard gate first, physical efficiency second:** Correctness and data-preservation checks are binary gates (`0.0` on failure). Passing solutions earn `0.2 -> 1.0` based on same-device, baseline-normalized efficiency (kernel speedup, makespan reduction, compression ratio, throughput under VRAM limits).
- **Resource-tier routing:** Every task declares `resource_tier` (`cpu_container`, `simulator`, `gpu_exclusive`, `gpu_multi`) so cheap CPU/simulator rollouts never tie up GPUs.
- **Harbor + SkyRL native:** Exports directly to standard Harbor tasks for Marin, SkyRL, Daytona, and rootless Apptainer + Landlock on NAISS Berzelius.

## Environment Packs ({len(pack_dirs)} packs, {total_families} procedural families, {total_tasks:,} tasks)

| Config | Pack | Resource Tier | Families | Train | Eval | Description |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
{chr(10).join(summary_rows)}

## RL for Fast Kernels & Open Post-Training Contributions (`tinygrad`, Triton, CUDA)

`kernel-gym` provides a **standard, framework-agnostic contract** so tensor framework maintainers (such as **tinygrad / tiny corp**, Triton, and CUDA teams) can contribute fast-kernel RL environments directly to open post-training runs without touching training infrastructure:

- **Supported backends:** `tinygrad` (`forward_tinygrad` with `Tensor.realize()` + `Device.synchronize()`), PyTorch/Triton/CUDA (`forward_torch` with `torch.cuda.Event` + 64 MB L2 cache flush), and pure-Python CPU fallback for CI.
- **Anti-reward-hacking by construction:** Candidates are graded **outside** the agent container via `runners/gpu_bench_daemon.py` with an exclusive per-GPU `flock`, hidden randomized & overflow-stress shapes, and same-device median latency against a hidden baseline.
- **4-file pack contract:** Drop a new pack (`pack.json`, `gen.py`, `oracle.py`, `verify.py`), run `python3 tools/selftest.py <pack>`, and publish to Hugging Face with tags `rl-environment`, `harbor`, `verifiable-rewards` (or open a PR to join the `naiss-se` collection).

## Quickstart

```python
from datasets import load_dataset

# Load fast-kernel RL tasks
kernels = load_dataset("{HF_DATASET_ID}", "kernel-gym", split="train")

# Or load cluster recovery, Slurm scheduling, monitoring, training, inference, or build packs
recovery = load_dataset("{HF_DATASET_ID}", "recovery-gym", split="train")
print(kernels[0]["task_id"], kernels[0]["resource_tier"])
```
"""
    (dist / "README.md").write_text(readme, encoding="utf-8")
    print(f"Exported {total_tasks} tasks across {len(pack_dirs)} packs ({total_families} families) into {dist}")


if __name__ == "__main__":
    build_hf_export()
