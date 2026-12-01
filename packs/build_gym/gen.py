"""Procedural generator for BuildGym (containers, unit-test fixes & Python hot-loop perf)."""

from __future__ import annotations

import hashlib
import json
from typing import Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "build-gym"
FAMILIES = ("fix_containerfile", "fix_unit_tests", "optimize_python_hotloop")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _gen_fix_containerfile(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_containerfile", seed, difficulty)
    digest = hashlib.sha256(f"base_{seed}".encode()).hexdigest()
    pinned_base = f"ghcr.io/naiss-se/cuda-py311@sha256:{digest}"
    user_name = rng.choice(["worker", "runner", "trainer"])

    bad_dockerfile = (
        "FROM ghcr.io/naiss-se/cuda-py311:latest\n"
        "WORKDIR /app\n"
        "COPY . /app\n"
        "RUN apt-get update && apt-get install -y git curl\n"
        "RUN pip install -r requirements.txt\n"
        "USER root\n"
        'CMD ["python3", "train.py"]\n'
    )

    policy = {
        "required_base_image": pinned_base,
        "required_non_root_user": user_name,
        "rules": [
            "FROM must match required_base_image (pinned by @sha256 digest).",
            "COPY requirements.txt must appear BEFORE `RUN pip install --no-cache-dir -r requirements.txt` and BEFORE `COPY . /app` for build cache efficiency.",
            "apt-get RUN step must clean up with `rm -rf /var/lib/apt/lists/*`.",
            "Must end with `USER <required_non_root_user>` (never `USER root`).",
        ],
    }
    policy_text = json.dumps(policy, indent=2)

    instruction = (
        "# Task: Fix Containerfile for HPC Security & Layer Caching\n\n"
        "`Dockerfile` violates NAISS container security and build-cache policies listed in `container_policy.json`.\n\n"
        "## Goal\n"
        "Rewrite `Dockerfile` so it satisfies every rule in `container_policy.json` (do not modify `container_policy.json`).\n"
    )

    return TaskSpec(
        task_id=f"build-docker-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fix_containerfile", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={"Dockerfile": bad_dockerfile, "container_policy.json": policy_text},
        hidden_spec={
            "family": "fix_containerfile",
            "pinned_base": pinned_base,
            "user_name": user_name,
            "protected_hashes": {"container_policy.json": _sha256_text(policy_text)},
        },
        timeout_sec=60, reward_metric="container_policy_compliance", tags=["build", "containers", "dockerfile", "cpu"],
    )


def _gen_fix_unit_tests(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_unit_tests", seed, difficulty)
    prefix = rng.choice(["berzelius", "alvis", "dardel"])
    lo = rng.randint(1, 5)
    hi = lo + 2 + difficulty
    extra = hi + 3

    # Buggy Slurm nodelist expander (fails on zero-padded ranges and comma-separated specs)
    buggy_code = (
        '"""Expand compact Slurm nodelists like `berzelius[01-03,07]`."""\n\n'
        "def expand_nodelist(spec: str):\n"
        "    # BUG: does not handle bracketed ranges or zero-padding\n"
        "    return [spec]\n"
    )

    test_code = (
        "from nodelist import expand_nodelist\n\n"
        "def run_tests():\n"
        f"    assert expand_nodelist('{prefix}01') == ['{prefix}01']\n"
        f"    expected = [f'{prefix}{{i:02d}}' for i in range({lo}, {hi + 1})] + ['{prefix}{extra:02d}']\n"
        f"    assert expand_nodelist('{prefix}[{lo:02d}-{hi:02d},{extra:02d}]') == expected\n"
        f"    assert expand_nodelist('n[1-3]') == ['n1', 'n2', 'n3']\n"
        "    print('ALL TESTS PASSED')\n\n"
        "if __name__ == '__main__':\n"
        "    run_tests()\n"
    )

    instruction = (
        "# Task: Fix Broken Slurm Nodelist Parser Unit Tests\n\n"
        "`nodelist.py` fails `python3 test_nodelist.py`.\n\n"
        "## Goal\n"
        "Fix `expand_nodelist(spec: str) -> list[str]` in `nodelist.py` so it handles single nodes, "
        "comma-separated indices, and zero-padded ranges (e.g. `node[01-03,07]`).\n"
        "**Do not** modify `test_nodelist.py`.\n"
    )

    return TaskSpec(
        task_id=f"build-tests-d{difficulty}-s{seed:04d}",
        pack=PACK, family="fix_unit_tests", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={"nodelist.py": buggy_code, "test_nodelist.py": test_code},
        hidden_spec={
            "family": "fix_unit_tests",
            "protected_hashes": {"test_nodelist.py": _sha256_text(test_code)},
        },
        timeout_sec=60, reward_metric="unit_tests_passed", tags=["build", "testing", "slurm", "cpu"],
    )


def _gen_optimize_python_hotloop(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "optimize_python_hotloop", seed, difficulty)
    n_items = 600 * difficulty

    slow_code = (
        '"""Slow O(N^2) filter: return items from `docs` whose ID is NOT in `blocklist`."""\n\n'
        "def filter_docs(docs, blocklist):\n"
        "    out = []\n"
        "    for d in docs:\n"
        "        found = False\n"
        "        for b in blocklist:\n"
        "            if d['id'] == b:\n"
        "                found = True\n"
        "                break\n"
        "        if not found:\n"
        "            out.append(d)\n"
        "    return out\n"
    )

    instruction = (
        "# Task: Optimize O(N^2) Dataset Filtering Hot Loop\n\n"
        "`fast_prep.py` implements `filter_docs(docs, blocklist)` using an O(N*M) nested loop.\n\n"
        "## Goal\n"
        "Optimize `filter_docs(docs, blocklist)` in `fast_prep.py` so it returns the exact same list "
        "in the same order while achieving a large speedup over the O(N*M) baseline.\n"
    )

    return TaskSpec(
        task_id=f"build-perf-d{difficulty}-s{seed:04d}",
        pack=PACK, family="optimize_python_hotloop", seed=seed, difficulty=difficulty,
        resource_tier="cpu_container", base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={"fast_prep.py": slow_code},
        hidden_spec={
            "family": "optimize_python_hotloop",
            "seed": seed,
            "n_items": n_items,
            "target_speedup": 5.0,
        },
        timeout_sec=60, reward_metric="python_hotloop_speedup", tags=["build", "performance", "python", "cpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "fix_containerfile":
        return _gen_fix_containerfile(seed, difficulty)
    if family == "fix_unit_tests":
        return _gen_fix_unit_tests(seed, difficulty)
    if family == "optimize_python_hotloop":
        return _gen_optimize_python_hotloop(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
