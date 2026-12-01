"""Out-of-sandbox isolated verifier & benchmark harness for KernelGym.

Features:
  - Peak-scaled numerical tolerance (`atol = max(atol, rtol * max(|ref|))`, matching tinygrad slopkernels).
  - Pure-UOp AST purity check (`_check_uop_purity`) for tinygrad UIR kernel builders (`build_uop`).
  - Backends via `REWARD_SH_BACKEND=auto|cuda|tinygrad|cpu`.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path


# Matches tinygrad/slopkernels/test/test_slopkernels.py purity boundary
_UOP_FORBIDDEN_NAMES = {"Tensor", "Buffer", "Device", "getenv", "nn"}
_UOP_FORBIDDEN_ATTRS = {"realize", "numpy", "item"}


def check_uop_purity(source_text: str) -> tuple:
    """Verify a pure-UOp kernel builder obeys tinygrad's slopkernels AST purity boundary."""
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _UOP_FORBIDDEN_NAMES:
            return False, f"forbidden name in pure UOp builder: {node.id}"
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _UOP_FORBIDDEN_NAMES:
                    return False, f"forbidden import in pure UOp builder: {alias.name}"
        if isinstance(node, ast.Attribute) and node.attr in _UOP_FORBIDDEN_ATTRS:
            return False, f"forbidden attribute call in pure UOp builder: .{node.attr}()"
    return True, "ok"


# ---------------------------------------------------------------------------
# Pure-Python hidden references
# ---------------------------------------------------------------------------

def _ref_matmul_py(a, b):
    m, k, n = len(a), len(a[0]), len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += a[i][p] * b[p][j]
            out[i][j] = acc
    return out


def _ref_q8_gemv_py(q_weights, scales, x):
    out_f, in_f = len(q_weights), len(x)
    w_f32 = [[0.0] * in_f for _ in range(out_f)]
    for r in range(out_f):
        for blk in range(in_f // 32):
            s, base = scales[r][blk], blk * 32
            for j in range(32):
                w_f32[r][base + j] = float(q_weights[r][base + j]) * s
    out = []
    for r in range(out_f):
        acc = 0.0
        for c in range(in_f):
            acc += w_f32[r][c] * x[c]
        out.append(acc)
    return out


def _ref_sdpa_py(q, k, v):
    n, d = len(q), len(q[0])
    scale = 1.0 / math.sqrt(float(d))
    scores = [[-1e30] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for p in range(d):
                s += q[i][p] * k[j][p]
            scores[i][j] = s * scale
    probs = []
    for i in range(n):
        m = max(scores[i][:i + 1])
        exps = [math.exp(scores[i][j] - m) for j in range(i + 1)]
        denom = sum(exps)
        probs.append([e / denom for e in exps])
    out = [[0.0] * d for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            w = probs[i][j]
            for p in range(d):
                out[i][p] += w * v[j][p]
    return out


def _ref_gdn_py(q, k, v, beta, alpha):
    t_len, d = len(q), len(q[0])
    st = [[0.0] * d for _ in range(d)]
    outs = []
    for t in range(t_len):
        a, b = alpha[t], beta[t]
        st = [[st[i][j] * a for j in range(d)] for i in range(d)]
        sk = [sum(st[i][j] * k[t][j] for j in range(d)) for i in range(d)]
        delta = [(v[t][i] - sk[i]) * b for i in range(d)]
        st = [[st[i][j] + delta[i] * k[t][j] for j in range(d)] for i in range(d)]
        outs.append([sum(st[i][j] * q[t][j] for j in range(d)) for i in range(d)])
    return outs


def _ref_rmsnorm_py(x, weight, eps):
    out = []
    for row in x:
        sq = [v * v for v in row]
        denom = math.sqrt(sum(sq) / float(len(row)) + eps)
        normed = [v / denom for v in row]
        out.append([normed[i] * weight[i] for i in range(len(row))])
    return out


def _ref_softmax_py(x):
    out = []
    for row in x:
        m = max(row)
        shifted = [v - m for v in row]
        exps = [math.exp(v) for v in shifted]
        denom = sum(exps)
        out.append([e / denom for e in exps])
    return out


def _ref_swiglu_py(gate, up):
    out = []
    for g_row, u_row in zip(gate, up):
        sig = [1.0 / (1.0 + math.exp(-v)) for v in g_row]
        silu = [g_row[i] * sig[i] for i in range(len(g_row))]
        out.append([silu[i] * u_row[i] for i in range(len(g_row))])
    return out


def _ref_ce_py(logits, targets):
    losses = []
    for row, tgt in zip(logits, targets):
        m = max(row)
        shifted = [v - m for v in row]
        exps = [math.exp(v) for v in shifted]
        losses.append((m + math.log(sum(exps))) - row[tgt])
    return sum(losses) / float(len(losses))


def _ref_rope_py(x, cos, sin):
    out = []
    half = len(x[0]) // 2
    for row, c_row, s_row in zip(x, cos, sin):
        x1 = [row[i] for i in range(half)]
        x2 = [row[i + half] for i in range(half)]
        r1 = [x1[i] * c_row[i] - x2[i] * s_row[i] for i in range(half)]
        r2 = [x1[i] * s_row[i] + x2[i] * c_row[i] for i in range(half)]
        out.append(r1 + r2)
    return out


def _max_abs(obj) -> float:
    if isinstance(obj, (int, float)):
        return abs(float(obj))
    if isinstance(obj, list) and obj:
        return max(_max_abs(x) for x in obj)
    return 0.0


def _allclose_py(a, b, rtol: float, atol: float) -> bool:
    eff_atol = max(atol, rtol * _max_abs(b))

    def _rec(x, y) -> bool:
        if isinstance(y, (int, float)):
            if not isinstance(x, (int, float)) or math.isnan(x) or math.isinf(x):
                return False
            return abs(x - y) <= eff_atol + rtol * abs(y)
        if not isinstance(x, list) or len(x) != len(y):
            return False
        return all(_rec(xi, yi) for xi, yi in zip(x, y))

    return _rec(a, b)


def _load_module(kernel_path: Path):
    spec = importlib.util.spec_from_file_location("candidate_kernel", str(kernel_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load kernel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gated_speedup_reward(speedup: float, target_speedup: float, base: float = 0.2) -> float:
    if speedup <= 1.0 or target_speedup <= 1.0:
        return base
    frac = max(0.0, min(1.0, math.log(speedup) / math.log(target_speedup)))
    return round(base + (1.0 - base) * frac, 6)


def _bench_median_ms_py(fn, args, warmup: int = 3, iters: int = 9) -> float:
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def _run_cpu_backend(mod, spec: dict) -> dict:
    cand_fn = mod.forward
    family = spec["family"]
    rng = random.Random(spec["seed"] * 9973 + 17)
    rtol, atol = spec["rtol"], spec["atol"]

    bench_args = None
    for idx, shape in enumerate(spec["hidden_shapes"]):
        if family == "tiled_matmul":
            m, k, n = shape
            a = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(m)]
            b = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(k)]
            args, ref_fn = (a, b), _ref_matmul_py
        elif family == "quant_gemv_q8":
            out_f, in_f = shape
            qw = [[rng.randint(-60, 60) for _ in range(in_f)] for _ in range(out_f)]
            sc = [[rng.uniform(0.005, 0.02) for _ in range(in_f // 32)] for _ in range(out_f)]
            x = [rng.uniform(-1.0, 1.0) for _ in range(in_f)]
            args, ref_fn = (qw, sc, x), _ref_q8_gemv_py
        elif family == "causal_sdpa":
            n, d = shape
            q = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n)]
            k = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n)]
            v = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n)]
            args, ref_fn = (q, k, v), _ref_sdpa_py
        elif family == "gated_deltanet":
            t_len, d = shape
            q = [[rng.uniform(-0.5, 0.5) for _ in range(d)] for _ in range(t_len)]
            k = [[rng.uniform(-0.5, 0.5) for _ in range(d)] for _ in range(t_len)]
            v = [[rng.uniform(-0.5, 0.5) for _ in range(d)] for _ in range(t_len)]
            beta = [rng.uniform(0.05, 0.3) for _ in range(t_len)]
            alpha = [rng.uniform(0.85, 0.99) for _ in range(t_len)]
            args, ref_fn = (q, k, v, beta, alpha), _ref_gdn_py
        else:
            r, c = shape
            scale = 50.0 if (family in ("fused_softmax", "fused_cross_entropy") and idx == len(spec["hidden_shapes"]) - 1) else 2.0
            x = [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]
            if family == "fused_rmsnorm":
                w = [rng.uniform(0.5, 1.5) for _ in range(c)]
                args, ref_fn = (x, w, spec["eps"]), _ref_rmsnorm_py
            elif family == "fused_swiglu":
                u = [[rng.uniform(-2.0, 2.0) for _ in range(c)] for _ in range(r)]
                args, ref_fn = (x, u), _ref_swiglu_py
            elif family == "fused_rope":
                ang = [[rng.uniform(0.0, 3.14) for _ in range(c // 2)] for _ in range(r)]
                cs = [[math.cos(v) for v in row] for row in ang]
                sn = [[math.sin(v) for v in row] for row in ang]
                args, ref_fn = (x, cs, sn), _ref_rope_py
            elif family == "fused_cross_entropy":
                tgt = [rng.randint(0, c - 1) for _ in range(r)]
                args, ref_fn = (x, tgt), _ref_ce_py
            else:
                args, ref_fn = (x,), _ref_softmax_py

        if not _allclose_py(cand_fn(*args), ref_fn(*args), rtol, atol):
            return {"correct": False, "preserved": True, "reward": 0.0, "backend": "cpu"}
        if idx == 0:
            bench_args = (ref_fn, args)

    ref_fn, args = bench_args
    base_ms = _bench_median_ms_py(ref_fn, args)
    cand_ms = _bench_median_ms_py(cand_fn, args)
    speedup = base_ms / max(cand_ms, 1e-9)
    return {
        "correct": True, "preserved": True,
        "reward": _gated_speedup_reward(speedup, spec["target_speedup"]),
        "backend": "cpu", "metric": "speedup_vs_baseline",
        "achieved": round(speedup, 4), "baseline_ms": round(base_ms, 4), "candidate_ms": round(cand_ms, 4),
    }


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel_path = ws / "kernel.py"
    if not kernel_path.is_file():
        res = {"correct": False, "preserved": True, "reward": 0.0}
    else:
        try:
            src = kernel_path.read_text(encoding="utf-8")
            mod = _load_module(kernel_path)
            # Enforce slopkernels AST purity boundary when candidate uses pure UOp builder mode
            if hasattr(mod, "build_uop"):
                pure, reason = check_uop_purity(src)
                if not pure:
                    res = {"correct": False, "preserved": True, "reward": 0.0, "details": {"purity_error": reason}}
                    (out_dir / "reward.txt").write_text("0.000000\n", encoding="utf-8")
                    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                    return
            res = _run_cpu_backend(mod, spec)
        except Exception as exc:
            res = {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": str(exc)}}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
