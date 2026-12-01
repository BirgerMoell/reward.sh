# Runners

`reward.sh` separates **task generation** from **execution backends** so the same Harbor tasks run on:

1. **NAISS Berzelius (Slurm + rootless Apptainer + Landlock)** — `runners/berzelius_smoke.sbatch`
   - Runs `cpu_container` and `simulator` packs without holding GPU allocations.
   - Grades `gpu_exclusive` kernel tasks via `runners/gpu_bench_daemon.py` using an exclusive per-GPU `flock`, L2 cache flush, and zero agent access to `hidden_spec.json`.
2. **Marin / SkyRL / Harbor** — `runners/marin_harbor_policy.yaml`
   - Consumes materialized Harbor tasks exported from `naiss-se/reward-sh` via `tools/export_hf.py`.
   - Routes tasks by `resource_tier` (`cpu_container`, `simulator`, `gpu_exclusive`, `gpu_multi`).
3. **Local / CI** — `python3 tools/selftest.py`
   - Runs every pack's generator, `no-op == 0.0` check, and standalone `oracle.py` check on any laptop with Python 3.9+ (stdlib only).
