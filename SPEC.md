# Standard Specification: Natural-Reward Cluster & Kernel RL Environments

This specification defines a minimal, open contract so that any lab, HPC center, or framework maintainer (e.g. NAISS, Marin, tiny corp / tinygrad) can author procedural RL environments that plug directly into Harbor, SkyRL, and Slurm/Apptainer post-training runs.

## 1. Design Principles

1. **Optimize against reality, not a judge.** Rewards come from deterministic, measurable physical outcomes: passing system checks, recovery without data loss, cluster makespan, I/O throughput, and GPU kernel latency.
2. **Hard gate first, efficiency second.** Correctness and preservation are binary gates (`0.0` if any fail). Once gated, reward starts at `0.2` and scales smoothly to `1.0` with physical efficiency.
3. **Baseline-normalized on the same hardware.** Latency and throughput vary across GPUs (H100, MI300X, 4090, tinybox) and CPUs. Graders benchmark a reference baseline in the same grading pass and score relative speedup rather than hardcoded millisecond thresholds.
4. **Two code paths.** Generators (`gen.py`) and oracles (`oracle.py`) share no code. Oracles solve the task solely from the agent-visible workspace.
5. **Resource-tier routing.** Every task declares `resource_tier` (`cpu_container`, `simulator`, `gpu_exclusive`, `gpu_multi`) so cheap CPU/simulator rollouts never tie up GPUs.
6. **Shared base images.** All tasks in a pack share one pinned base image digest plus a small seed-generated workspace overlay, avoiding container/snapshot quota explosion.

## 2. Pack Layout

```text
packs/<pack_name>/
  pack.json        # Pack metadata (name, title, summary, resource_tier, families, base_image)
  gen.py           # generate(seed: int, difficulty: int, family: str | None) -> TaskSpec
  oracle.py        # Standalone stdlib/target-framework solver reading only the workspace
  verify.py        # Out-of-sandbox grader: verify.py <workspace> <hidden_spec.json> <out_dir>
```

## 3. Materialized Harbor Layout

Running `tools/export_hf.py` materializes any pack into standard Harbor tasks and Hugging Face multi-config JSONL splits:

```text
<task_id>/
  task.toml                    # resource_tier, difficulty, timeout, reward_type="continuous"
  instruction.md               # Agent prompt
  environment/
    Dockerfile                 # Thin layer over shared base_image
    workspace/                 # Agent-visible files only (NO hidden_spec)
  solution/
    solve.sh                   # Runs oracle.py inside /workspace
    oracle.py
  tests/
    test.sh                    # Runs verify.py -> /logs/verifier/reward.txt & metrics.json
    verify.py
    hidden_spec.json           # Never mounted during rollout
```

## 4. Verifier Output Contract

`verify.py` writes two files into `<out_dir>` (`/logs/verifier/` in Harbor):

- `reward.txt`: single floating-point number in `[0.0, 1.0]` (consumed by Harbor / SkyRL).
- `metrics.json`: structured telemetry for logging and debugging:
  ```json
  {
    "correct": true,
    "preserved": true,
    "reward": 0.784,
    "metric": "speedup_vs_baseline",
    "achieved": 2.41,
    "baseline": 1.0,
    "target": 3.0,
    "details": {}
  }
  ```

## 5. Anti-Reward-Hacking Rules

- `tests/` and `hidden_spec.json` are injected **only after** the agent finishes its episode.
- Network access is disabled (`network = "none"`) inside the sandbox (Landlock + seccomp on Berzelius/Apptainer, bubblewrap in Shellbox local, network-isolated Daytona sandboxes).
- For `gpu_exclusive` kernel tasks, the agent writes candidate kernel code only; a separate host-side harness with exclusive GPU access compiles, validates against randomized hidden shapes/dtypes using peak-scaled tolerance (`atol = max(atol, rtol * max(|ref|))`), flushes L2 cache, and measures median latency over warmed-up runs.
- For `tinygrad` pure-`UOp` / `.uir` kernel builders (`build_uop`, matching `tinygrad/slopkernels`), the verifier enforces an **AST purity boundary** forbidding `Tensor`, `Buffer`, `Device`, `getenv`, `nn`, and `.realize()` / `.numpy()` / `.item()` calls.

## 6. Contributing an External Pack (e.g. tinygrad kernels)

External contributors do **not** need to fork the whole repo:
1. Create a folder or repo matching the 4-file pack layout (`pack.json`, `gen.py`, `oracle.py`, `verify.py`).
2. Run `python3 tools/selftest.py <pack_path>` — it verifies determinism, `oracle` achieves target reward, `no-op` scores `0.0`, and `hidden_spec` never leaks into `workspace/`.
3. Publish to Hugging Face with tags `rl-environment`, `harbor`, `verifiable-rewards` (or open a PR to add to `naiss-se` collection).
