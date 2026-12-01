"""Shared task schema, deterministic RNG, and Harbor materializer."""

from __future__ import annotations

import hashlib
import json
import os
import random
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


VALID_RESOURCE_TIERS = ("cpu_container", "simulator", "gpu_exclusive", "gpu_multi")


def rng_for(pack: str, family: str, seed: int, difficulty: int) -> random.Random:
    """Deterministic RNG derived solely from (pack, family, seed, difficulty)."""
    key = f"{pack}/{family}/d{difficulty}/s{seed}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@dataclass
class TaskSpec:
    task_id: str
    pack: str
    family: str
    seed: int
    difficulty: int
    resource_tier: str
    base_image: str
    instruction: str
    workspace_files: Dict[str, str]
    hidden_spec: Dict[str, Any]
    executable_files: List[str] = field(default_factory=list)
    symlinks: Dict[str, str] = field(default_factory=dict)  # link_rel_path -> target
    timeout_sec: int = 120
    reward_metric: str = "score"
    tags: List[str] = field(default_factory=list)

    def to_manifest_row(self) -> Dict[str, Any]:
        """Compact JSONL row suitable for Hugging Face datasets."""
        return {
            "task_id": self.task_id,
            "pack": self.pack,
            "family": self.family,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "resource_tier": self.resource_tier,
            "base_image": self.base_image,
            "timeout_sec": self.timeout_sec,
            "reward_metric": self.reward_metric,
            "tags": self.tags,
            "instruction": self.instruction,
            "workspace_files": self.workspace_files,
            "executable_files": self.executable_files,
            "symlinks": self.symlinks,
            "hidden_spec": self.hidden_spec,
        }


def write_workspace(task: TaskSpec, workspace_dir: Path) -> None:
    """Materialize only the agent-visible workspace files (never hidden_spec)."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in task.workspace_files.items():
        full = workspace_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    for rel_path in task.executable_files:
        full = workspace_dir / rel_path
        if full.exists():
            full.chmod(full.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for link_rel, target in task.symlinks.items():
        link_path = workspace_dir / link_rel
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(target, link_path)


def materialize_harbor_task(
    task: TaskSpec,
    dest_dir: Path,
    oracle_src: Path,
    verify_src: Path,
) -> Path:
    """Materialize a TaskSpec into standard Harbor directory layout.

    Layout:
        <dest_dir>/
            task.toml
            instruction.md
            environment/
                Dockerfile
                workspace/...
            solution/
                solve.sh
                oracle.py
            tests/
                test.sh
                verify.py
                hidden_spec.json
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    env_dir = dest_dir / "environment"
    ws_dir = env_dir / "workspace"
    sol_dir = dest_dir / "solution"
    test_dir = dest_dir / "tests"
    for d in (env_dir, ws_dir, sol_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Agent-visible instruction and workspace
    (dest_dir / "instruction.md").write_text(task.instruction, encoding="utf-8")
    write_workspace(task, ws_dir)

    # 2. Thin Dockerfile over shared base image (prevents snapshot explosion)
    dockerfile = (
        f"FROM {task.base_image}\n"
        f"WORKDIR /workspace\n"
        f"COPY workspace/ /workspace/\n"
    )
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    # 3. Harbor task.toml with resource tier & natural-reward metadata
    tags_toml = ", ".join(f'"{t}"' for t in task.tags)
    task_toml = (
        f'version = "1.0"\n\n'
        f"[metadata]\n"
        f'task_id = "{task.task_id}"\n'
        f'pack = "{task.pack}"\n'
        f'family = "{task.family}"\n'
        f"seed = {task.seed}\n"
        f"difficulty = {task.difficulty}\n"
        f'resource_tier = "{task.resource_tier}"\n'
        f'reward_metric = "{task.reward_metric}"\n'
        f"tags = [{tags_toml}]\n\n"
        f"[verifier]\n"
        f"timeout_sec = {task.timeout_sec}\n"
        f'reward_type = "continuous"\n\n'
        f"[agent]\n"
        f"timeout_sec = {task.timeout_sec * 3}\n\n"
        f"[environment]\n"
        f'network = "none"\n'
        f'base_image = "{task.base_image}"\n'
    )
    (dest_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    # 4. Oracle solution (standalone, proves solvability)
    (sol_dir / "oracle.py").write_text(oracle_src.read_text(encoding="utf-8"), encoding="utf-8")
    solve_sh = "#!/usr/bin/env bash\nset -euo pipefail\ncd /workspace\npython3 /solution/oracle.py\n"
    solve_sh_path = sol_dir / "solve.sh"
    solve_sh_path.write_text(solve_sh, encoding="utf-8")
    solve_sh_path.chmod(0o755)

    # 5. Out-of-sandbox verifier + hidden_spec.json (NEVER mounted during rollout)
    (test_dir / "verify.py").write_text(verify_src.read_text(encoding="utf-8"), encoding="utf-8")
    (test_dir / "hidden_spec.json").write_text(
        json.dumps(task.hidden_spec, indent=2, sort_keys=True), encoding="utf-8"
    )
    test_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p /logs/verifier\n"
        "python3 /tests/verify.py /workspace /tests/hidden_spec.json /logs/verifier\n"
    )
    test_sh_path = test_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)

    return dest_dir
