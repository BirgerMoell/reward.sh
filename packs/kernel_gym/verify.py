"""Out-of-sandbox isolated verifier & benchmark harness for KernelGym.

Supports `REWARD_SH_BACKEND=auto|cuda|tinygrad|cpu` across all 6 kernel families:
  tiled_matmul, fused_rmsnorm, fused_softmax, fused_swiglu, fused_cross_entropy, fused_rope.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path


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


def _scalar_close(a: float, b: float, rtol: float, atol: float) -> bool:
    if not isinstance(a, (int, float)) or math.isnan(a) or math.isinf(a):
        return False
    return abs(a - b) <= atol + rtol * abs(b)


def _allclose_py(a, b, rtol: float, atol: float) -> bool:
    if isinstance(b, (int, float)):
        return _scalar_close(a, b, rtol, atol)
    if not isinstance(a, list) or len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return False
        for va, vb in zip(row_a, row_b):
            if not _scalar_close(va, vb, rtol, atol):
                return False
    return True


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


def _run_cuda_backend(mod, spec: dict) -> dict:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    cand_fn = getattr(mod, "forward_torch", getattr(mod, "forward"))
    family = spec["family"]
    rtol, atol = spec["rtol"], spec["atol"]
    gen = torch.Generator(device=device).manual_seed(spec["seed"] * 9973 + 17)
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device=device)

    def ref_fn(*args):
        if family == "tiled_matmul":
            return args[0] @ args[1]
        if family == "fused_rmsnorm":
            x, w, eps = args
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
        if family == "fused_softmax":
            x = args[0]
            m = x.max(dim=-1, keepdim=True).values
            e = torch.exp(x - m)
            return e / e.sum(dim=-1, keepdim=True)
        if family == "fused_swiglu":
            return F.silu(args[0]) * args[1]
        if family == "fused_rope":
            x, c, s = args
            half = x.shape[-1] // 2
            x1, x2 = x[..., :half], x[..., half:]
            return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
        return F.cross_entropy(args[0], args[1])

    bench_args = None
    for idx, shape in enumerate(spec["hidden_shapes"]):
        if family == "tiled_matmul":
            m, k, n = shape[0] * 16, shape[1] * 16, shape[2] * 16
            a = torch.randn((m, k), generator=gen, device=device, dtype=torch.float32)
            b = torch.randn((k, n), generator=gen, device=device, dtype=torch.float32)
            args = (a, b)
        else:
            r_gpu, c_gpu = shape[0] * 16, shape[1] * 8
            scale = 50.0 if (family in ("fused_softmax", "fused_cross_entropy") and idx == len(spec["hidden_shapes"]) - 1) else 2.0
            x = (torch.rand((r_gpu, c_gpu), generator=gen, device=device, dtype=torch.float32) * 2 - 1) * scale
            if family == "fused_rmsnorm":
                w = torch.rand((c_gpu,), generator=gen, device=device, dtype=torch.float32) + 0.5
                args = (x, w, spec["eps"])
            elif family == "fused_swiglu":
                u = (torch.rand((r_gpu, c_gpu), generator=gen, device=device, dtype=torch.float32) * 2 - 1) * 2.0
                args = (x, u)
            elif family == "fused_rope":
                ang = torch.rand((r_gpu, c_gpu // 2), generator=gen, device=device, dtype=torch.float32)
                args = (x, torch.cos(ang), torch.sin(ang))
            elif family == "fused_cross_entropy":
                tgt = torch.randint(0, c_gpu, (r_gpu,), generator=gen, device=device, dtype=torch.long)
                args = (x, tgt)
            else:
                args = (x,)

        with torch.no_grad():
            expected, got = ref_fn(*args), cand_fn(*args)
            torch.cuda.synchronize()
            if not isinstance(got, torch.Tensor) or not torch.allclose(got, expected, rtol=rtol, atol=atol):
                return {"correct": False, "preserved": True, "reward": 0.0, "backend": "cuda"}
        if idx == 0:
            bench_args = args

    def bench_cuda(fn, args, warmup: int = 10, iters: int = 30) -> float:
        with torch.no_grad():
            for _ in range(warmup):
                fn(*args)
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                l2_flush.zero_()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn(*args)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        return statistics.median(times)

    base_ms = bench_cuda(ref_fn, bench_args)
    cand_ms = bench_cuda(cand_fn, bench_args)
    speedup = base_ms / max(cand_ms, 1e-9)
    return {
        "correct": True, "preserved": True,
        "reward": _gated_speedup_reward(speedup, spec["target_speedup"]),
        "backend": "cuda", "device": torch.cuda.get_device_name(0),
        "metric": "speedup_vs_baseline", "achieved": round(speedup, 4),
    }


def _run_tinygrad_backend(mod, spec: dict) -> dict:
    from tinygrad import Device, Tensor

    cand_fn = getattr(mod, "forward_tinygrad", getattr(mod, "forward"))
    family = spec["family"]
    rtol, atol = spec["rtol"], spec["atol"]
    rng = random.Random(spec["seed"] * 9973 + 17)

    def ref_fn(*args):
        if family == "tiled_matmul":
            return args[0] @ args[1]
        if family == "fused_rmsnorm":
            x, w, eps = args
            return x * (x.pow(2).mean(axis=-1, keepdim=True) + eps).rsqrt() * w
        if family == "fused_softmax":
            x = args[0]
            m = x.max(axis=-1, keepdim=True)
            e = (x - m).exp()
            return e / e.sum(axis=-1, keepdim=True)
        if family == "fused_swiglu":
            return args[0].silu() * args[1]
        if family == "fused_rope":
            x, c, s = args
            half = x.shape[-1] // 2
            x1, x2 = x[:, :half], x[:, half:]
            return (x1 * c - x2 * s).cat(x1 * s + x2 * c, dim=-1)
        return args[0].sparse_categorical_crossentropy(args[1])

    bench_args = None
    for idx, shape in enumerate(spec["hidden_shapes"]):
        if family == "tiled_matmul":
            m, k, n = shape
            a = Tensor([[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(m)]).realize()
            b = Tensor([[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(k)]).realize()
            args = (a, b)
        else:
            r, c = shape
            scale = 50.0 if (family in ("fused_softmax", "fused_cross_entropy") and idx == len(spec["hidden_shapes"]) - 1) else 2.0
            x = Tensor([[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]).realize()
            if family == "fused_rmsnorm":
                w = Tensor([rng.uniform(0.5, 1.5) for _ in range(c)]).realize()
                args = (x, w, spec["eps"])
            elif family == "fused_swiglu":
                u = Tensor([[rng.uniform(-2.0, 2.0) for _ in range(c)] for _ in range(r)]).realize()
                args = (x, u)
            elif family == "fused_rope":
                ang = [[rng.uniform(0.0, 3.14) for _ in range(c // 2)] for _ in range(r)]
                args = (x, Tensor([[math.cos(v) for v in row] for row in ang]).realize(), Tensor([[math.sin(v) for v in row] for row in ang]).realize())
            elif family == "fused_cross_entropy":
                tgt = Tensor([rng.randint(0, c - 1) for _ in range(r)]).realize()
                args = (x, tgt)
            else:
                args = (x,)

        if not _allclose_py(cand_fn(*args).realize().tolist(), ref_fn(*args).realize().tolist(), rtol, atol):
            return {"correct": False, "preserved": True, "reward": 0.0, "backend": "tinygrad"}
        if idx == 0:
            bench_args = args

    def bench_tg(fn, args, warmup: int = 5, iters: int = 15) -> float:
        dev = Device[Device.DEFAULT]
        for _ in range(warmup):
            fn(*args).realize()
        dev.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(*args).realize()
            dev.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    base_ms = bench_tg(ref_fn, bench_args)
    cand_ms = bench_tg(cand_fn, bench_args)
    speedup = base_ms / max(cand_ms, 1e-9)
    return {
        "correct": True, "preserved": True,
        "reward": _gated_speedup_reward(speedup, spec["target_speedup"]),
        "backend": "tinygrad", "device": str(Device.DEFAULT),
        "metric": "speedup_vs_baseline", "achieved": round(speedup, 4),
    }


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


def _select_backend(mod) -> str:
    req = os.environ.get("REWARD_SH_BACKEND", "auto").strip().lower()
    if req in ("cuda", "tinygrad", "cpu"):
        return req
    if hasattr(mod, "forward_tinygrad"):
        try:
            import tinygrad  # noqa: F401
            return "tinygrad"
        except Exception:
            pass
    if hasattr(mod, "forward_torch"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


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
            mod = _load_module(kernel_path)
            backend = _select_backend(mod)
            if backend == "cuda":
                res = _run_cuda_backend(mod, spec)
            elif backend == "tinygrad":
                res = _run_tinygrad_backend(mod, spec)
            else:
                res = _run_cpu_backend(mod, spec)
        except Exception as exc:
            res = {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": str(exc)}}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
