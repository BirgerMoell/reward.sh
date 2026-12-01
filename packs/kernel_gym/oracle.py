"""Standalone oracle for KernelGym."""

from __future__ import annotations

import json
from pathlib import Path

MATMUL_ORACLE = '''"""Cache-friendly transposed MatMul oracle."""
from operator import mul

def forward(a, b):
    bt = list(zip(*b))
    return [[sum(map(mul, row, col)) for col in bt] for row in a]
'''

Q8_GEMV_ORACLE = '''"""Fused block-wise Q8_0 GEMV oracle (no intermediate float matrix)."""
from operator import mul

def forward(q_weights, scales, x):
    n_blocks = len(x) // 32
    x_blocks = [x[b * 32:(b + 1) * 32] for b in range(n_blocks)]
    out = []
    append = out.append
    for q_row, s_row in zip(q_weights, scales):
        acc = 0.0
        for b in range(n_blocks):
            base = b * 32
            acc += sum(map(mul, q_row[base:base + 32], x_blocks[b])) * s_row[b]
        append(acc)
    return out
'''

SDPA_ORACLE = '''"""Fused row-wise Causal SDPA oracle."""
import math
from operator import mul

def forward(q, k, v):
    n, d = len(q), len(q[0])
    scale = 1.0 / math.sqrt(float(d))
    exp = math.exp
    vt = list(zip(*v))
    out = []
    append = out.append
    for i in range(n):
        qi = q[i]
        row_s = [sum(map(mul, qi, k[j])) * scale for j in range(i + 1)]
        m = max(row_s)
        exps = [exp(s - m) for s in row_s]
        inv_sum = 1.0 / sum(exps)
        probs = [e * inv_sum for e in exps]
        append([sum(map(mul, probs, col[:i + 1])) for col in vt])
    return out
'''

GDN_ORACLE = '''"""In-place fused Gated DeltaNet (GDN) oracle."""
from operator import mul

def forward(q, k, v, beta, alpha):
    d = len(q[0])
    st = [[0.0] * d for _ in range(d)]
    outs = []
    append = outs.append
    for qt, kt, vt, b, a in zip(q, k, v, beta, alpha):
        out_t = []
        for i in range(d):
            row = st[i]
            sk = sum(map(mul, row, kt)) * a
            delta = (vt[i] - sk) * b
            new_row = [r * a + delta * kj for r, kj in zip(row, kt)]
            st[i] = new_row
            out_t.append(sum(map(mul, new_row, qt)))
        append(out_t)
    return outs
'''

RMSNORM_ORACLE = '''"""Fused RMSNorm oracle."""
import math
from operator import mul

def forward(x, weight, eps=1e-6):
    inv_d = 1.0 / len(weight)
    sqrt = math.sqrt
    out = []
    append = out.append
    for row in x:
        inv_rms = 1.0 / sqrt(sum(map(mul, row, row)) * inv_d + eps)
        append([v * inv_rms * w for v, w in zip(row, weight)])
    return out
'''

SOFTMAX_ORACLE = '''"""Fused Softmax oracle."""
import math

def forward(x):
    exp = math.exp
    out = []
    append = out.append
    for row in x:
        m = max(row)
        exps = [exp(v - m) for v in row]
        inv_sum = 1.0 / sum(exps)
        append([e * inv_sum for e in exps])
    return out
'''

SWIGLU_ORACLE = '''"""Fused SwiGLU oracle."""
import math

def forward(gate, up):
    exp = math.exp
    return [[(g / (1.0 + exp(-g))) * u for g, u in zip(gr, ur)] for gr, ur in zip(gate, up)]
'''

CE_ORACLE = '''"""Fused Cross-Entropy oracle."""
import math

def forward(logits, targets):
    exp = math.exp
    log = math.log
    total = 0.0
    for row, tgt in zip(logits, targets):
        m = max(row)
        total += (m + log(sum(exp(v - m) for v in row))) - row[tgt]
    return total / len(targets)
'''

ROPE_ORACLE = '''"""Fused RoPE oracle."""

def forward(x, cos, sin):
    half = len(x[0]) // 2
    out = []
    append = out.append
    for row, c, s in zip(x, cos, sin):
        r1 = [row[i] * c[i] - row[i + half] * s[i] for i in range(half)]
        r2 = [row[i] * s[i] + row[i + half] * c[i] for i in range(half)]
        append(r1 + r2)
    return out
'''


def main() -> None:
    ws = Path.cwd()
    op = json.loads((ws / "op_spec.json").read_text(encoding="utf-8"))["op"]
    mapping = {
        "matmul": MATMUL_ORACLE,
        "quant_gemv_q8": Q8_GEMV_ORACLE,
        "causal_sdpa": SDPA_ORACLE,
        "gated_deltanet": GDN_ORACLE,
        "rmsnorm": RMSNORM_ORACLE,
        "softmax": SOFTMAX_ORACLE,
        "swiglu": SWIGLU_ORACLE,
        "cross_entropy": CE_ORACLE,
        "rope": ROPE_ORACLE,
    }
    if op not in mapping:
        raise RuntimeError(f"Unknown op: {op}")
    (ws / "kernel.py").write_text(mapping[op], encoding="utf-8")


if __name__ == "__main__":
    main()
