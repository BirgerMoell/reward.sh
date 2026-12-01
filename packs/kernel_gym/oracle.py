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

RMSNORM_ORACLE = '''"""Fused oracle kernel for RMSNorm."""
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

SOFTMAX_ORACLE = '''"""Fused oracle kernel for Softmax."""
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

SWIGLU_ORACLE = '''"""Fused single-pass oracle kernel for SwiGLU."""
import math

def forward(gate, up):
    exp = math.exp
    return [[(g / (1.0 + exp(-g))) * u for g, u in zip(gr, ur)] for gr, ur in zip(gate, up)]
'''

CE_ORACLE = '''"""Fused single-pass oracle kernel for Cross-Entropy."""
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

ROPE_ORACLE = '''"""Fused single-pass oracle kernel for RoPE."""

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
