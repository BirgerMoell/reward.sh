# reward.sh

**Open RL environments with natural physical rewards for cluster engineering and fast GPU kernels.**

- **Docs & Pack Explorer:** [birgermoell.github.io/reward.sh](https://birgermoell.github.io/reward.sh/)
- **Hugging Face Dataset (`naiss-se`):** [huggingface.co/datasets/naiss-se/reward-sh](https://huggingface.co/datasets/naiss-se/reward-sh)
- **Standard Contract:** [SPEC.md](SPEC.md) · **tinygrad / Kernel Guide:** [packs/kernel_gym/TINYGRAD_EXAMPLE.md](packs/kernel_gym/TINYGRAD_EXAMPLE.md)

---

## Why `reward.sh`?

Most coding benchmarks grade functional correctness or rely on an LLM judge. A compute cluster is different: almost every action has an **objective, measurable physical consequence**.

`reward.sh` trains language-model agents against **reality**:
- Did the broken environment recover *without* deleting active checkpoints?
- How much scratch space or GPU allocation time was saved?
- How tightly did the Slurm schedule pack onto nodes without violating dependencies?
- Did the 3D parallelism plan fit in VRAM, and what throughput did it achieve?
- Is the candidate GPU kernel numerically exact on hidden shapes, and how much faster is it on the same device?

By turning cluster operations, systems debugging, and kernel engineering into **procedural RL generators** with deterministic, out-of-sandbox verifiers, `reward.sh` lets open post-training runs (such as Marin, SkyRL, and NAISS supercomputing workflows) train agents that can actually operate clusters and optimize hardware.

---

## How Rewards Work

Every task uses a **two-stage gated natural reward**:

1. **Hard gate (`0.0` on failure):** Correctness, schema/constraint validity, and data-preservation checks must all pass. Cleaning up a full disk in one second by deleting active checkpoints scores `0.0`.
2. **Baseline-normalized physical efficiency (`0.2 -> 1.0`):** Once the gate passes, reward starts at `0.2` (preserving RL gradient signal for valid solutions) and scales smoothly up to `1.0` with measured efficiency relative to a baseline on the **exact same hardware** (e.g. log-speedup for kernels, makespan reduction for Slurm, compression ratio for storage, throughput under VRAM limits).

---

## Environment Packs (8 Packs · 33 Procedural Families · 4,455 Exported Tasks)

Tasks are grouped by **`resource_tier`** so cheap CPU containers and discrete-event simulators never hold GPU allocations:

| Pack (`naiss-se/reward-sh` config) | Resource Tier | Families | What the Agent Learns |
| :--- | :--- | :---: | :--- |
| **`recovery-gym`** | `cpu_container` | 5 | Repair broken env vars, symlinks after storage migrations, full scratch disks (with protected checkpoints), CUDA/PyTorch dependency conflicts, and orphaned lockfiles. |
| **`slurm-gym`** | `simulator` | 4 | Fix & right-size `sbatch` scripts, schedule GPU DAGs to minimize makespan, throttle Slurm job arrays without log collisions, and recover preempted jobs under a fixed GPU-hour budget. |
| **`data-gym`** | `cpu_container` | 3 | Consolidate small files for parallel filesystems (Lustre/GPFS), clean & deduplicate noisy JSONL corpora, and quarantine corrupted shards (checksum, JSON, schema). |
| **`monitor-gym`** | `cpu_container` | 3 | Identify straggler nodes (`thermal_throttle`, `ib_degraded`, `io_bottleneck`), diagnose NCCL distributed failures from rank logs, and triage VRAM leaks & stalled jobs. |
| **`training-gym`** | `simulator` | 3 | Plan optimal 3D parallelism (`TP`/`PP`/`DP` + activation checkpointing) under VRAM limits, tune micro-batch & gradient accumulation, and recover unstable/NaN training runs. |
| **`inference-gym`** | `simulator` | 3 | Size KV-cache concurrency (`max_num_seqs`), route requests across heterogeneous replicas to minimize tail latency, and pick quality-constrained quantization. |
| **`build-gym`** | `cpu_container` | 3 | Fix Dockerfiles for HPC digest pinning, layer caching & rootless security, repair broken Slurm utility unit tests, and optimize O(N²) Python preprocessing loops. |
| **`kernel-gym`** | `gpu_exclusive` | 9 | Write faster kernels (`tiled_matmul`, `quant_gemv_q8`, `causal_sdpa`, `gated_deltanet`, `fused_rmsnorm`, `fused_softmax`, `fused_swiglu`, `fused_cross_entropy`, `fused_rope`) for **tinygrad / UIR**, **Triton**, **CUDA**, or **PyTorch** with AST purity checks and peak-scaled `atol`. |

---

## Open RL for Fast Kernels (`tinygrad`, Triton, CUDA)

`reward.sh` defines a **standard 4-file pack contract** so tensor framework maintainers (such as `tinygrad` / tiny corp, Triton, and CUDA teams) can contribute fast-kernel RL environments to open post-training runs without touching cluster or training infrastructure:

- **Framework-agnostic grading:** [packs/kernel_gym/verify.py](packs/kernel_gym/verify.py) supports `tinygrad` (`forward_tinygrad` + `Device.synchronize()`), PyTorch/Triton/CUDA (`torch.cuda.Event` + 64 MB L2 cache flush), and a pure-Python CPU fallback for CI.
- **Anti-reward-hacking by construction:** [runners/gpu_bench_daemon.py](runners/gpu_bench_daemon.py) runs **outside** the agent container under an exclusive per-GPU `flock`, copying only `kernel.py` into a clean directory and validating against hidden randomized and overflow-stress shapes.
- **Drop-in 4-file contribution:**
  ```text
  packs/<your_pack>/
    pack.json    # metadata, resource_tier, shared base_image
    gen.py       # generate(seed, difficulty, family) -> TaskSpec
    oracle.py    # standalone reference solver reading only the workspace
    verify.py    # out-of-sandbox grader -> reward.txt + metrics.json
  ```

See [SPEC.md](SPEC.md) and [packs/kernel_gym/TINYGRAD_EXAMPLE.md](packs/kernel_gym/TINYGRAD_EXAMPLE.md) for the full contract.

---

## Quickstart

### Load from Hugging Face

```python
from datasets import load_dataset

kernels = load_dataset("naiss-se/reward-sh", "kernel-gym", split="train")
recovery = load_dataset("naiss-se/reward-sh", "recovery-gym", split="train")
print(kernels[0]["task_id"], kernels[0]["resource_tier"])
```

### Run Locally (Python 3.9+, stdlib only)

```bash
# 1. Verify determinism, no-op == 0.0, oracle solvency, and zero hidden_spec leaks
python3 tools/selftest.py

# 2. Export Hugging Face multi-config dataset + sample Harbor tasks into hf_dist/
python3 tools/export_hf.py

# 3. Rebuild the static GitHub Pages site into docs/
python3 tools/build_site.py
```

### Run on NAISS Berzelius or Marin / SkyRL

- **Berzelius (Slurm + rootless Apptainer + exclusive GPU grading):** [runners/berzelius_smoke.sbatch](runners/berzelius_smoke.sbatch)
- **Marin / Harbor / SkyRL policy:** [runners/marin_harbor_policy.yaml](runners/marin_harbor_policy.yaml)

---

## License

MIT — hosted by [NAISS](https://huggingface.co/naiss-se) (National Academic Infrastructure for Supercomputing in Sweden).
