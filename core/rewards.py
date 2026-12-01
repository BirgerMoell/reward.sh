"""Gated, baseline-normalized natural reward functions.

Core principle:
    Correctness and safety/preservation are hard gates. If either fails,
    reward is 0.0. Once the gate passes, reward starts at `base_correct_reward`
    (default 0.2) and scales smoothly up to 1.0 with physical efficiency.
"""

from __future__ import annotations

import math


def clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def gated_speedup_reward(
    correct: bool,
    preserved: bool,
    speedup: float,
    target_speedup: float = 2.0,
    base_correct_reward: float = 0.2,
) -> float:
    """Reward for latency/throughput tasks (e.g. GPU kernels, data pipelines).

    - speedup <= 1.0 (same or slower than baseline) -> base_correct_reward (0.2)
    - speedup >= target_speedup -> 1.0
    - logarithmic interpolation in between so doubling from 1x->2x and 2x->4x
      carry consistent marginal reward.
    """
    if not (correct and preserved):
        return 0.0
    if speedup <= 1.0 or target_speedup <= 1.0:
        return round(base_correct_reward, 6)
    frac = clip(math.log(speedup) / math.log(target_speedup), 0.0, 1.0)
    return round(base_correct_reward + (1.0 - base_correct_reward) * frac, 6)


def gated_ratio_reward(
    correct: bool,
    preserved: bool,
    achieved: float,
    baseline: float,
    target: float,
    higher_is_better: bool = True,
    base_correct_reward: float = 0.2,
) -> float:
    """Reward for bounded efficiency metrics (makespan, utilization, space reclaimed).

    Maps `baseline -> base_correct_reward` and `target -> 1.0` linearly.
    """
    if not (correct and preserved):
        return 0.0
    if higher_is_better:
        denom = target - baseline
        frac = 1.0 if denom <= 0 else clip((achieved - baseline) / denom, 0.0, 1.0)
    else:
        denom = baseline - target
        frac = 1.0 if denom <= 0 else clip((baseline - achieved) / denom, 0.0, 1.0)
    return round(base_correct_reward + (1.0 - base_correct_reward) * frac, 6)
