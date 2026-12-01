# reward.sh

Open RL environments with **natural physical rewards** for cluster engineering, Slurm scheduling, and fast GPU kernels—built to export directly into **Harbor** tasks and **Hugging Face** multi-config datasets at [`https://huggingface.co/naiss-se`](https://huggingface.co/naiss-se).

## Architecture

1. **Procedural Generators (`packs/`)**: Modular packs grouped by hardware tier (`cpu_container`, `simulator`, `gpu_exclusive`, `gpu_multi`). Each pack implements `pack.json`, `gen.py`, `oracle.py`, and out-of-sandbox `verify.py`.
2. **Harbor + Natural Reward Contract ([SPEC.md](SPEC.md))**: Correctness and preservation are hard gates (`0.0` on failure); passing solutions earn `0.2 -> 1.0` based on same-device, baseline-normalized efficiency (space reclaimed, makespan reduction, kernel speedup).
3. **Self-Test Gate (`tools/selftest.py`)**: Every pack must pass determinism, `no-op == 0.0`, standalone `oracle` solvency, and zero `hidden_spec` leakage before export.

## Quickstart

```bash
# 1. Run self-tests across all packs (Python 3.9+, stdlib only)
python3 tools/selftest.py

# 2. Export Hugging Face dataset + Harbor sample tasks into hf_dist/
python3 tools/export_hf.py

# 3. Build the static GitHub Pages site into docs/
python3 tools/build_site.py
```

## Renaming

All project branding lives in [`core/config.py`](core/config.py). Update `PROJECT_NAME` and `PROJECT_SLUG`, then re-run `tools/export_hf.py` and `tools/build_site.py`.
