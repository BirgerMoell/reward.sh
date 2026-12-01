"""Procedural generator for KernelGym (fast kernels for tinygrad/UIR, Triton, CUDA, PyTorch)."""

from __future__ import annotations

import json
from typing import Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "kernel-gym"
FAMILIES = (
    "tiled_matmul",
    "quant_gemv_q8",
    "causal_sdpa",
    "gated_deltanet",
    "fused_rmsnorm",
    "fused_softmax",
    "fused_swiglu",
    "fused_cross_entropy",
    "fused_rope",
)


def _gen_tiled_matmul(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "tiled_matmul", seed, difficulty)
    m, k, n = 16 * difficulty, rng.choice([24, 32]), rng.choice([24, 32])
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
    stub = '"""Candidate MatMul kernel."""\n\ndef forward(a, b):\n    raise NotImplementedError\n'
    op_spec = {"op": "matmul", "example_shape": [m, k, n], "rtol": 1e-4, "atol": 1e-4, "target_speedup": 2.0}
    return TaskSpec(
        task_id=f"kernel-matmul-d{difficulty}-s{seed:04d}",
        pack=PACK, family="tiled_matmul", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize MatMul (`[{m}x{k}] @ [{k}x{n}]`)\n\nImplement faster `forward(a, b)` (or `forward_tinygrad` / `forward_torch`) in `kernel.py`.\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "tiled_matmul", "seed": seed, "rtol": 1e-4, "atol": 1e-4, "target_speedup": 2.0, "hidden_shapes": [[m, k, n], [max(8, m // 2), k + 3, n + 5], [4, k, n]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "matmul", "tinygrad", "gpu"],
    )


def _gen_quant_gemv_q8(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "quant_gemv_q8", seed, difficulty)
    out_f = 16 * difficulty
    n_blocks = rng.choice([2, 3, 4])  # 32 elements per Q8_0 block -> in_f = 64..128
    in_f = n_blocks * 32
    baseline_code = (
        '"""Unfused Q8_0 quantized GEMV baseline (32-element int8 blocks with per-block scale)."""\n\n'
        "def forward(q_weights, scales, x):\n"
        "    # Materializes full dequantized float weight matrix before dot product\n"
        "    out_f = len(q_weights)\n"
        "    in_f = len(x)\n"
        "    w_f32 = [[0.0] * in_f for _ in range(out_f)]\n"
        "    for r in range(out_f):\n"
        "        for blk in range(in_f // 32):\n"
        "            s = scales[r][blk]\n"
        "            base = blk * 32\n"
        "            for j in range(32):\n"
        "                w_f32[r][base + j] = float(q_weights[r][base + j]) * s\n"
        "    out = []\n"
        "    for r in range(out_f):\n"
        "        acc = 0.0\n"
        "        for c in range(in_f):\n"
        "            acc += w_f32[r][c] * x[c]\n"
        "        out.append(acc)\n"
        "    return out\n"
    )
    stub = '"""Candidate Q8_0 GEMV kernel."""\n\ndef forward(q_weights, scales, x):\n    raise NotImplementedError\n'
    op_spec = {"op": "quant_gemv_q8", "block_size": 32, "example_shape": [out_f, in_f], "rtol": 1e-3, "atol": 1e-3, "target_speedup": 1.8}
    return TaskSpec(
        task_id=f"kernel-q8gemv-d{difficulty}-s{seed:04d}",
        pack=PACK, family="quant_gemv_q8", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize Q8_0 Quantized GEMV (`[{out_f}, {in_f}]`)\n\nFuse block-wise int8 dequantization (block size 32) with the dot product in `kernel.py`.\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "quant_gemv_q8", "seed": seed, "rtol": 1e-3, "atol": 1e-3, "target_speedup": 1.8, "hidden_shapes": [[out_f, in_f], [out_f + 4, in_f], [8, 64]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "quantization", "q8_0", "tinygrad", "gpu"],
    )


def _gen_causal_sdpa(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "causal_sdpa", seed, difficulty)
    seq_len = 16 * difficulty
    head_dim = rng.choice([16, 24, 32])
    baseline_code = (
        '"""Unfused Causal Scaled Dot-Product Attention baseline."""\nimport math\n\n'
        "def forward(q, k, v):\n"
        "    n, d = len(q), len(q[0])\n"
        "    scale = 1.0 / math.sqrt(float(d))\n"
        "    scores = [[-1e30] * n for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        for j in range(i + 1):\n"
        "            s = 0.0\n"
        "            for p in range(d):\n"
        "                s += q[i][p] * k[j][p]\n"
        "            scores[i][j] = s * scale\n"
        "    probs = []\n"
        "    for i in range(n):\n"
        "        m = max(scores[i][:i + 1])\n"
        "        exps = [math.exp(scores[i][j] - m) for j in range(i + 1)]\n"
        "        denom = sum(exps)\n"
        "        probs.append([e / denom for e in exps])\n"
        "    out = [[0.0] * d for _ in range(n)]\n"
        "    for i in range(n):\n"
        "        for j in range(i + 1):\n"
        "            w = probs[i][j]\n"
        "            for p in range(d):\n"
        "                out[i][p] += w * v[j][p]\n"
        "    return out\n"
    )
    stub = '"""Candidate Causal SDPA / Flash Attention kernel."""\n\ndef forward(q, k, v):\n    raise NotImplementedError\n'
    op_spec = {"op": "causal_sdpa", "example_shape": [seq_len, head_dim], "rtol": 1e-4, "atol": 1e-4, "target_speedup": 1.7}
    return TaskSpec(
        task_id=f"kernel-sdpa-d{difficulty}-s{seed:04d}",
        pack=PACK, family="causal_sdpa", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize Causal Flash Attention / SDPA (`[{seq_len}, {head_dim}]`)\n\nImplement faster causal SDPA `forward(q, k, v)` in `kernel.py`.\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "causal_sdpa", "seed": seed, "rtol": 1e-4, "atol": 1e-4, "target_speedup": 1.7, "hidden_shapes": [[seq_len, head_dim], [max(8, seq_len // 2), head_dim], [6, 16]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "attention", "sdpa", "tinygrad", "gpu"],
    )


def _gen_gated_deltanet(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "gated_deltanet", seed, difficulty)
    steps = 12 * difficulty
    dim = rng.choice([16, 24])
    baseline_code = (
        '"""Unfused Gated DeltaNet (GDN) recurrent step baseline (matches tinygrad slopkernels _gdn_ref)."""\n\n'
        "def forward(q, k, v, beta, alpha):\n"
        "    # q, k, v: [T, D]; beta, alpha: [T]\n"
        "    t_len, d = len(q), len(q[0])\n"
        "    st = [[0.0] * d for _ in range(d)]\n"
        "    outs = []\n"
        "    for t in range(t_len):\n"
        "        a, b = alpha[t], beta[t]\n"
        "        st = [[st[i][j] * a for j in range(d)] for i in range(d)]\n"
        "        sk = [sum(st[i][j] * k[t][j] for j in range(d)) for i in range(d)]\n"
        "        delta = [(v[t][i] - sk[i]) * b for i in range(d)]\n"
        "        st = [[st[i][j] + delta[i] * k[t][j] for j in range(d)] for i in range(d)]\n"
        "        outs.append([sum(st[i][j] * q[t][j] for j in range(d)) for i in range(d)])\n"
        "    return outs\n"
    )
    stub = '"""Candidate Gated DeltaNet (GDN) kernel."""\n\ndef forward(q, k, v, beta, alpha):\n    raise NotImplementedError\n'
    op_spec = {"op": "gated_deltanet", "example_shape": [steps, dim], "rtol": 1e-4, "atol": 1e-4, "target_speedup": 1.7}
    return TaskSpec(
        task_id=f"kernel-gdn-d{difficulty}-s{seed:04d}",
        pack=PACK, family="gated_deltanet", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize Gated DeltaNet (GDN) Kernel (`[{steps}, {dim}]`)\n\nFuse state decay, delta update, and query projection in `kernel.py`.\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "gated_deltanet", "seed": seed, "rtol": 1e-4, "atol": 1e-4, "target_speedup": 1.7, "hidden_shapes": [[steps, dim], [max(6, steps // 2), dim], [4, 16]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "gdn", "deltanet", "tinygrad", "gpu"],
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
    stub = '"""Candidate RMSNorm kernel."""\n\ndef forward(x, weight, eps=1e-6):\n    raise NotImplementedError\n'
    op_spec = {"op": "rmsnorm", "example_shape": [rows, cols], "eps": eps, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.8}
    return TaskSpec(
        task_id=f"kernel-rmsnorm-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_rmsnorm", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize RMSNorm Kernel (`[{rows}, {cols}]`, `eps={eps}`)\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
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
    stub = '"""Candidate Softmax kernel."""\n\ndef forward(x):\n    raise NotImplementedError\n'
    op_spec = {"op": "softmax", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6}
    return TaskSpec(
        task_id=f"kernel-softmax-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_softmax", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize Softmax Kernel (`[{rows}, {cols}]`)\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "fused_softmax", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 5], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "softmax", "tinygrad", "gpu"],
    )


def _gen_fused_swiglu(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_swiglu", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline SwiGLU."""\nimport math\n\n'
        "def forward(gate, up):\n"
        "    out = []\n"
        "    for g_row, u_row in zip(gate, up):\n"
        "        sig = [1.0 / (1.0 + math.exp(-v)) for v in g_row]\n"
        "        silu = [g_row[i] * sig[i] for i in range(len(g_row))]\n"
        "        out.append([silu[i] * u_row[i] for i in range(len(g_row))])\n"
        "    return out\n"
    )
    stub = '"""Candidate SwiGLU kernel."""\n\ndef forward(gate, up):\n    raise NotImplementedError\n'
    op_spec = {"op": "swiglu", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7}
    return TaskSpec(
        task_id=f"kernel-swiglu-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_swiglu", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize SwiGLU Kernel (`[{rows}, {cols}]`)\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "fused_swiglu", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 3], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "swiglu", "fusion", "gpu"],
    )


def _gen_fused_cross_entropy(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_cross_entropy", seed, difficulty)
    rows, cols = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline Cross-Entropy loss."""\nimport math\n\n'
        "def forward(logits, targets):\n"
        "    losses = []\n"
        "    for row, tgt in zip(logits, targets):\n"
        "        m = max(row)\n"
        "        shifted = [v - m for v in row]\n"
        "        exps = [math.exp(v) for v in shifted]\n"
        "        losses.append((m + math.log(sum(exps))) - row[tgt])\n"
        "    return sum(losses) / float(len(losses))\n"
    )
    stub = '"""Candidate Cross-Entropy kernel."""\n\ndef forward(logits, targets):\n    raise NotImplementedError\n'
    op_spec = {"op": "cross_entropy", "example_shape": [rows, cols], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6}
    return TaskSpec(
        task_id=f"kernel-ce-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_cross_entropy", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize Cross-Entropy Kernel (`[{rows}, {cols}]`)\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "fused_cross_entropy", "seed": seed, "rows": rows, "cols": cols, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.6, "hidden_shapes": [[rows, cols], [max(8, rows // 2), cols + 7], [4, cols]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "cross-entropy", "gpu"],
    )


def _gen_fused_rope(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fused_rope", seed, difficulty)
    seq_len, head_dim = 32 * difficulty, rng.choice([64, 96, 128])
    baseline_code = (
        '"""Unfused baseline RoPE."""\n\n'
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
    stub = '"""Candidate RoPE kernel."""\n\ndef forward(x, cos, sin):\n    raise NotImplementedError\n'
    op_spec = {"op": "rope", "example_shape": [seq_len, head_dim], "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7}
    return TaskSpec(
        task_id=f"kernel-rope-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fused_rope", seed=seed, difficulty=difficulty,
        resource_tier="gpu_exclusive", base_image=BASE_IMAGES["gpu_exclusive"],
        instruction=f"# Task: Optimize RoPE Kernel (`[{seq_len}, {head_dim}]`)\n",
        workspace_files={"op_spec.json": json.dumps(op_spec, indent=2), "reference.py": baseline_code, "kernel.py": stub},
        hidden_spec={"family": "fused_rope", "seed": seed, "rtol": 1e-4, "atol": 1e-5, "target_speedup": 1.7, "hidden_shapes": [[seq_len, head_dim], [max(8, seq_len // 2), head_dim], [4, head_dim]]},
        timeout_sec=120, reward_metric="baseline_normalized_speedup", tags=["kernels", "rope", "tinygrad", "gpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    dispatch = {
        "tiled_matmul": _gen_tiled_matmul,
        "quant_gemv_q8": _gen_quant_gemv_q8,
        "causal_sdpa": _gen_causal_sdpa,
        "gated_deltanet": _gen_gated_deltanet,
        "fused_rmsnorm": _gen_fused_rmsnorm,
        "fused_softmax": _gen_fused_softmax,
        "fused_swiglu": _gen_fused_swiglu,
        "fused_cross_entropy": _gen_fused_cross_entropy,
        "fused_rope": _gen_fused_rope,
    }
    if family not in dispatch:
        raise ValueError(f"Unknown family: {family}")
    return dispatch[family](seed, difficulty)
