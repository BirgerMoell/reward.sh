"""Procedural generator for KernelGym (fast kernels for tinygrad / Triton / CUDA / PyTorch)."""

from __future__ import annotations

import json
from typing import Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "kernel-gym"
FAMILIES = (
    "tiled_matmul",
    "fused_rmsnorm",
    "fused_softmax",
    "fused_swiglu",
    "fused_cross_entropy",
    "fused_rope",
)


def _gen_tiled_matmul(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "tiled_matmul", seed, difficulty)
    m = 16 * difficulty
    k = rng.choice([24, 32])
    n = rng.choice([24, 32])
    baseline_code = (
        '"""Naive triple-loop MatMul baseline."""\n\n'
        "def forward(a, b):\n"
        "    m, k, n = len(a), len(a[0]), len(b[0])\n"
        "    out = [[0.0] * n for _ in range(m)]\n"
        "    for i in range(m):\n"
        "        for j in range(n):\n"
        "            acc = 0.0\n"
        "            for p in range(k):\n"
        "                acc += a[i][p] * b[p][j]\n"
        "            out[i][j] = acc\n"
        "    return out\n"
    )
    kernel_stub = '"""Candidate MatMul kernel (export forward_tinygrad / forward_torch / forward)."""\n\ndef forward(a, b):\n    raise NotImplementedError\n'
    op_spec = {"op": "matmul", "example_shape": [m, k, n], "rtol": 1e-4, "atol": 1e-4, "target_speedup": 2.0}
    instruction = (
        f"# Task: Optimize Matrix Multiplication Kernel (`[{m}x{k}] @ [{k}x{n}]`)\n\n"
        "Implement a faster MatMul in `kernel.py` (`forward_tinygrad`, `forward_torch`, or `forward`). "
        "Scored by same-device median speedup over the hidden baseline after randomized correctness verification.\n"
    )
    return TaskSpec(
        task_id=f"kernel-matmul-d{difficulty}-s{seed:04d}",
        pack=PACK, family="tiled_matmul", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={
            "family": "tiled_matmul", "seed": seed, "rtol": 1e-4, "atol": 1e-4, "target_speedup": 2.0,
            "hidden_shapes": [[m, k, n], [max(8, m // 2), k + 3, n + 5], [4, k, n]],
        },
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "matmul", "tinygrad", "triton", "gpu"],
    )


def _gen_fused_rmsnorm(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_rmsnorm", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    eps = rng.choice([1e-5, 1e-6])
    baseline_code = (
        '"""Unfused baseline RMSNorm."""\nimport math\n\n'
        "def forward(x, weight, eps=1e-6):\n"
        "    out = []\n"
        "    for row in x:\n"
        "        sq = [v * v for v in row]\n"
        "        denom = math.sqrt(sum(sq) / float(len(row)) + eps)\n"
        "        normed = [v / denom for v in row]\n"
        "        out.append([normed[i] * weight[i] for i in range(len(row))])\n"
        "    return out\n"
    )
    kernel_stub = '"""Candidate RMSNorm kernel."""\n\ndef forward(x, weight, eps=1e-6):\n    raise NotImplementedError\n'
    op_spec = {"op": "rmsnorm", "example_shape": [rows, cols], "eps": eps, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.8}
    instruction = f"# Task: Optimize RMSNorm Kernel\n\nImplement faster `forward(x, weight, eps)` in `kernel.py` matching `reference.py` (`[{rows}, {cols}]`, `eps={eps}`).\n"
    return TaskSpec(
        task_id=f"kernel-rmsnorm-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_rmsnorm", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={"family": "fused_rmsnorm", "seed": seed, "rows": rows, "cols": cols, "eps": eps, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.8, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 7], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "rmsnorm", "tinygrad", "gpu"],
    )


def _gen_fused_softmax(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_softmax", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline Softmax."""\nimport math\n\n'
        "def forward(x):\n"
        "    out = []\n"
        "    for row in x:\n"
        "        m = max(row)\n"
        "        shifted = [v - m for v in row]\n"
        "        exps = [math.exp(v) for v in shifted]\n"
        "        denom = sum(exps)\n"
        "        out.append([e / denom for e in exps])\n"
        "    return out\n"
    )
    kernel_stub = '"""Candidate Softmax kernel."""\n\ndef forward(x):\n    raise NotImplementedError\n'
    op_spec = {"op": "softmax", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6}
    instruction = f"# Task: Optimize Row-Wise Softmax Kernel\n\nImplement faster, overflow-safe `forward(x)` in `kernel.py` matching `reference.py` (`[{rows}, {cols}]`).\n"
    return TaskSpec(
        task_id=f"kernel-softmax-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_softmax", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={"family": "fused_softmax", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 5], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "softmax", "tinygrad", "gpu"],
    )


def _gen_fused_swiglu(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_swiglu", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline SwiGLU: silu(gate) * up."""\nimport math\n\n'
        "def forward(gate, up):\n"
        "    out = []\n"
        "    for g_row, u_row in zip(gate, up):\n"
        "        sig = [1.0 / (1.0 + math.exp(-v)) for v in g_row]\n"
        "        silu = [g_row[i] * sig[i] for i in range(len(g_row))]\n"
        "        out.append([silu[i] * u_row[i] for i in range(len(g_row))])\n"
        "    return out\n"
    )
    kernel_stub = '"""Candidate SwiGLU kernel."""\n\ndef forward(gate, up):\n    raise NotImplementedError\n'
    op_spec = {"op": "swiglu", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7}
    instruction = f"# Task: Optimize Fused SwiGLU Kernel\n\nImplement faster `forward(gate, up)` computing `silu(gate) * up` in `kernel.py` (`[{rows}, {cols}]`).\n"
    return TaskSpec(
        task_id=f"kernel-swiglu-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_swiglu", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={"family": "fused_swiglu", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 3], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "swiglu", "fusion", "gpu"],
    )


def _gen_fused_cross_entropy(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_cross_entropy", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline Cross-Entropy loss (mean over batch)."""\nimport math\n\n'
        "def forward(logits, targets):\n"
        "    losses = []\n"
        "    for row, tgt in zip(logits, targets):\n"
        "        m = max(row)\n"
        "        shifted = [v - m for v in row]\n"
        "        exps = [math.exp(v) for v in shifted]\n"
        "        losses.append((m + math.log(sum(exps))) - row[tgt])\n"
        "    return sum(losses) / float(len(losses))\n"
    )
    kernel_stub = '"""Candidate Cross-Entropy kernel."""\n\ndef forward(logits, targets):\n    raise NotImplementedError\n'
    op_spec = {"op": "cross_entropy", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6}
    instruction = f"# Task: Optimize Fused Cross-Entropy Loss Kernel\n\nImplement faster `forward(logits, targets)` returning scalar mean cross-entropy loss (`[{rows}, {cols}]`).\n"
    return TaskSpec(
        task_id=f"kernel-ce-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_cross_entropy", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={"family": "fused_cross_entropy", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 7], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "cross-entropy", "gpu"],
    )


def _gen_fused_rope(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_rope", seed, difficulty)
    seq_len = 32 * difficulty
    head_dim = rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline Rotary Position Embedding (RoPE)."""\n\n'
        "def forward(x, cos, sin):\n"
        "    out = []\n"
        "    half = len(x[0]) // 2\n"
        "    for row, c_row, s_row in zip(x, cos, sin):\n"
        "        x1 = [row[i] for i in range(half)]\n"
        "        x2 = [row[i + half] for i in range(half)]\n"
        "        r1 = [x1[i] * c_row[i] - x2[i] * s_row[i] for i in range(half)]\n"
        "        r2 = [x1[i] * s_row[i] + x2[i] * c_row[i] for i in range(half)]\n"
        "        out.append(r1 + r2)\n"
        "    return out\n"
    )
    kernel_stub = '"""Candidate RoPE kernel."""\n\ndef forward(x, cos, sin):\n    raise NotImplementedError\n'
    op_spec = {"op": "rope", "example_shape": [seq_len, head_dim], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7}
    instruction = f"# Task: Optimize Rotary Position Embedding (RoPE) Kernel\n\nImplement faster `forward(x, cos, sin)` in `kernel.py` (`[{seq_len}, {head_dim}]`).\n"
    return TaskSpec(
        task_id=f"kernel-rope-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_rope", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=instruction,
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": kernel_stub},
        hidden_spec={"family": "fused_rope", "seed": seed, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7, "hidden_shapes": [[seq_len, head_dim], [max(8, seq_len // 2), head_dim], [4, head_dim]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "rope", "tinygrad", "gpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "tiled_matmul":
        return _gen_tiled_matmul(seed, difficulty)
    if family == "fused_rmsnorm":
        return _gen_fused_rmsnorm(seed, difficulty)
    if family == "fused_softmax":
        return _gen_fused_softmax(seed, difficulty)
    if family == "fused_swiglu":
        return _gen_fused_swiglu(seed, difficulty)
    if family == "fused_cross_entropy":
        return _gen_fused_cross_entropy(seed, difficulty)
    if family == "fused_rope":
        return _gen_fused_rope(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
