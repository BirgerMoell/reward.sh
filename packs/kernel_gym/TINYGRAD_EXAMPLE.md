# Contributing `tinygrad` (`slopkernels` / UIR), Triton, or CUDA Kernel Packs to `reward.sh`

`reward.sh` aligns directly with `tinygrad`'s `slopkernels` architecture (see [tinygrad/tinygrad#19665](https://github.com/tinygrad/tinygrad/pull/19665)) so framework maintainers can contribute fast-kernel RL environments to open post-training runs (Marin, SkyRL, Harbor) without touching training infrastructure.

## 1. Pure `UOp` / `.uir` AST Purity Boundary (Anti-Reward-Hacking)

When a `kernel.py` candidate exports `build_uop` (a pure `UOp` builder emitting templated `.uir`, matching `slopkernels`), `packs/kernel_gym/verify.py` enforces an **AST purity gate** before execution:

- **Forbidden names / imports:** `Tensor`, `Buffer`, `Device`, `getenv`, `nn`
- **Forbidden attribute calls:** `.realize()`, `.numpy()`, `.item()`

This prevents an RL agent from sneaking Python/NumPy fallbacks, caching tricks, or environment-variable hacks into a kernel builder.

## 2. Scale-Aware Numerical Tolerance

Following `slopkernels/test/test_slopkernels.py`, numerical correctness uses peak-scaled `atol`:

```python
eff_atol = max(atol, rtol * max_abs(ref))
```

This avoids false rejections on quantized (`Q8_0`, `Q4_K`, `MXFP4`) and low-precision reductions while remaining strict on relative accuracy.

## 3. Supported Workloads in `kernel-gym`

`kernel-gym` ships 9 procedural families covering the real inference/training bottlenecks on AMD (RDNA3/RDNA4/CDNA) and NVIDIA GPUs:

- `tiled_matmul` — Matrix multiplication
- `quant_gemv_q8` — Block-wise Q8_0 quantized GEMV (32-element int8 blocks)
- `causal_sdpa` — Causal Scaled Dot-Product / Flash Attention
- `gated_deltanet` — Gated DeltaNet (GDN) recurrent state update
- `fused_rmsnorm`, `fused_softmax`, `fused_swiglu`, `fused_cross_entropy`, `fused_rope`

## 4. Host-Side Isolated Grading

On a GPU worker (e.g. NAISS Berzelius or tinybox), grade candidates outside the agent container via `runners/gpu_bench_daemon.py`:

```bash
python3 runners/gpu_bench_daemon.py \
  --agent-workspace /tmp/rollout_42/workspace \
  --verify-script packs/kernel_gym/verify.py \
  --hidden-spec /tmp/rollout_42/tests/hidden_spec.json \
  --out-dir /tmp/rollout_42/logs/verifier \
  --gpu 0 \
  --backend tinygrad
```
