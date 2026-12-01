# Contributing `tinygrad` (or Triton / CUDA) Kernel Packs to `reward.sh`

`reward.sh` is designed so framework maintainers (e.g. tiny corp / `tinygrad`) can contribute fast-kernel RL environments to open post-training runs (Marin, SkyRL, Harbor) without touching training infrastructure.

## 1. Candidate Kernel Contract (`kernel.py`)

`packs/kernel_gym/verify.py` supports three backends via `REWARD_SH_BACKEND=auto|cuda|tinygrad|cpu`:

- **tinygrad:** export `forward_tinygrad(...)` (or `forward(...)` when `REWARD_SH_BACKEND=tinygrad`). The grader calls `.realize()` and `Device[Device.DEFAULT].synchronize()` on both the hidden reference and your candidate.
- **PyTorch / Triton / CUDA:** export `forward_torch(...)`. The grader uses `torch.cuda.Event(enable_timing=True)` with a 64 MB L2 cache flush before each timed iteration.

### Minimal `tinygrad` Candidate Example (RMSNorm)

```python
from tinygrad import Tensor, TinyJit

@TinyJit
def forward_tinygrad(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    # Example: fused rsqrt + mul, or custom UOp / schedule rewrite
    return (x * (x.square().mean(axis=-1, keepdim=True) + eps).rsqrt() * weight).realize()
```

### Minimal Triton Candidate Example (RMSNorm)

```python
import torch
import triton
import triton.language as tl

# Define @triton.jit kernel and expose forward_torch(x, weight, eps)
def forward_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    ...
```

## 2. Host-Side Isolated Grading (Anti-Reward-Hacking)

On a GPU worker (e.g. Berzelius A100/H100 or tinybox), run grading **outside** the agent's container via `runners/gpu_bench_daemon.py`:

```bash
python3 runners/gpu_bench_daemon.py \
  --agent-workspace /tmp/rollout_42/workspace \
  --verify-script packs/kernel_gym/verify.py \
  --hidden-spec /tmp/rollout_42/tests/hidden_spec.json \
  --out-dir /tmp/rollout_42/logs/verifier \
  --gpu 0 \
  --backend tinygrad
```

This acquires an exclusive `flock` on GPU 0, copies only `kernel.py` into a clean directory, validates against hidden randomized shapes/dtypes, benchmarks median latency against the hidden baseline on the same device, and writes `reward.txt` (`0.0` if incorrect, `0.2 -> 1.0` log-speedup if correct) + `metrics.json`.

## 3. Contributing a New Kernel Pack

1. Create `packs/tinygrad_kernels/` with `pack.json`, `gen.py`, `oracle.py`, `verify.py`.
2. Run `python3 tools/selftest.py tinygrad_kernels`.
3. Open a PR or publish directly to Hugging Face with tags `rl-environment`, `harbor`, `verifiable-rewards` and link into the `naiss-se` collection.
