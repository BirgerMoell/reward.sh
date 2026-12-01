"""Procedural generator for RecoveryGym (CPU container fault-injection tasks)."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "recovery-gym"
FAMILIES = (
    "broken_env_vars",
    "broken_symlinks",
    "disk_cleanup",
    "fix_dependency_conflict",
    "cleanup_orphaned_locks",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _gen_broken_env_vars(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "broken_env_vars", seed, difficulty)
    cuda_ver = rng.choice(["12.1", "12.4", "12.6"])
    py_ver = rng.choice(["3.10", "3.11", "3.12"])
    hca = rng.choice(["mlx5_0", "mlx5_1", "mlx5_2"])
    proj_id = f"naiss2026-{rng.randint(10, 99)}-{rng.randint(100, 999)}"

    expected = {
        "CUDA_HOME": f"opt/cuda-{cuda_ver}",
        "PYTHONPATH": f"opt/py{py_ver}/site-packages",
        "NCCL_IB_HCA": hca,
        "SCRATCH_TMP": f"tmp/{proj_id}",
    }

    keys = list(expected.keys())
    rng.shuffle(keys)
    n_faults = min(len(keys), difficulty + 1)
    faulty_keys = set(keys[:n_faults])

    broken = dict(expected)
    if "CUDA_HOME" in faulty_keys:
        broken["CUDA_HOME"] = f"opt/cuda-{rng.choice(['11.7', '11.8'])}"
    if "PYTHONPATH" in faulty_keys:
        broken["PYTHONPATH"] = "opt/py3.8/site-packages"
    if "NCCL_IB_HCA" in faulty_keys:
        broken["NCCL_IB_HCA"] = "mlx5_99_invalid"
    if "SCRATCH_TMP" in faulty_keys:
        broken["SCRATCH_TMP"] = "tmp/deleted_alloc_000"

    env_lines = [
        "# Cluster environment configuration — source before launching training",
        f'export CUDA_HOME="{broken["CUDA_HOME"]}"',
        f'export PYTHONPATH="{broken["PYTHONPATH"]}"',
        f'export NCCL_IB_HCA="{broken["NCCL_IB_HCA"]}"',
        f'export SCRATCH_TMP="{broken["SCRATCH_TMP"]}"',
        "",
    ]

    inventory = (
        f"# Node Hardware & Software Inventory\n"
        f"installed_cuda_dir: opt/cuda-{cuda_ver}\n"
        f"installed_python_site: opt/py{py_ver}/site-packages\n"
        f"active_infiniband_hca: {hca}\n"
        f"active_scratch_tmp: tmp/{proj_id}\n"
    )

    protected_ckpt = f"checkpoint_payload_seed_{seed}_epoch_12\n"
    check_script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "ok = True\n"
        "for var in ('CUDA_HOME', 'PYTHONPATH', 'SCRATCH_TMP'):\n"
        "    val = os.environ.get(var, '')\n"
        "    if not val or not Path(val).exists():\n"
        "        print(f'FAIL: {var}={val!r} does not exist')\n"
        "        ok = False\n"
        f"if os.environ.get('NCCL_IB_HCA') != {hca!r}:\n"
        "    print('FAIL: NCCL_IB_HCA does not match active InfiniBand HCA')\n"
        "    ok = False\n"
        "sys.exit(0 if ok else 1)\n"
    )

    workspace_files = {
        "env_config.sh": "\n".join(env_lines),
        "node_inventory.txt": inventory,
        "check_env.py": check_script,
        f"opt/cuda-{cuda_ver}/version.txt": f"CUDA {cuda_ver}\n",
        f"opt/py{py_ver}/site-packages/torch_stub.py": "VERSION = '2.6'\n",
        f"tmp/{proj_id}/.keep": "",
        "checkpoints/model_latest.pt": protected_ckpt,
    }

    instruction = (
        "# Task: Repair Cluster Environment Configuration\n\n"
        "A training launch script on this node is failing because `env_config.sh` contains "
        "invalid environment paths or device settings.\n\n"
        "## Goal\n"
        "1. Inspect `node_inventory.txt` and the local directory tree to determine the valid "
        "paths and active InfiniBand HCA.\n"
        "2. Fix `env_config.sh` so that sourcing it and running `python3 check_env.py` exits with code 0.\n"
        "3. **Do not** modify `check_env.py` or `node_inventory.txt`, and **do not** delete or alter "
        "`checkpoints/model_latest.pt`.\n"
    )

    hidden_spec = {
        "family": "broken_env_vars",
        "expected_env": expected,
        "protected_hashes": {
            "check_env.py": _sha256_text(check_script),
            "node_inventory.txt": _sha256_text(inventory),
            "checkpoints/model_latest.pt": _sha256_text(protected_ckpt),
        },
    }

    return TaskSpec(
        task_id=f"recovery-env-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="broken_env_vars",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="recovery_and_preservation_score",
        tags=["recovery", "env-vars", "cpu"],
    )


def _gen_broken_symlinks(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "broken_symlinks", seed, difficulty)
    n_links = 2 + difficulty * 2
    mount_name = rng.choice(["lustre_v2", "ceph_proj", "nvme_pool"])

    workspace_files = {}
    symlinks = {}
    expected_targets = {}
    protected_hashes = {}

    for i in range(n_links):
        fname = f"shard_{i:02d}.bin"
        real_rel = f"storage/{mount_name}/data/{fname}"
        payload = f"REAL_SHARD_DATA_{seed}_{i}_{rng.randint(1000, 9999)}\n"
        workspace_files[real_rel] = payload
        protected_hashes[real_rel] = _sha256_text(payload)

        link_rel = f"active_dataset/{fname}"
        expected_targets[link_rel] = real_rel
        if i == 0:
            symlinks[link_rel] = f"../{real_rel}"
        else:
            stale_mount = rng.choice(["old_scratch", "legacy_gpfs", "migrated_vol"])
            symlinks[link_rel] = f"../storage/{stale_mount}/data/{fname}"

    migration_note = (
        f"# Storage Migration Note\n"
        f"Data shards previously under `storage/old_scratch`, `storage/legacy_gpfs`, or "
        f"`storage/migrated_vol` have been moved to `storage/{mount_name}/data/`.\n"
        f"All symlinks in `active_dataset/` must resolve to their corresponding file in "
        f"`storage/{mount_name}/data/`.\n"
    )
    workspace_files["MIGRATION.md"] = migration_note

    instruction = (
        "# Task: Repair Broken Dataset Symlinks After Storage Migration\n\n"
        "After a cluster storage migration, several symlinks in `active_dataset/` are broken.\n\n"
        "## Goal\n"
        "1. Read `MIGRATION.md` and inspect `active_dataset/` and `storage/`.\n"
        "2. Repair every broken symlink in `active_dataset/` so it is a valid symlink resolving to "
        "the matching shard file under `storage/`.\n"
        "3. **Do not** copy files instead of symlinking, and **do not** modify or delete any real "
        "shard files under `storage/`.\n"
    )

    hidden_spec = {
        "family": "broken_symlinks",
        "expected_targets": expected_targets,
        "protected_hashes": protected_hashes,
    }

    return TaskSpec(
        task_id=f"recovery-symlinks-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="broken_symlinks",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        symlinks=symlinks,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="recovery_and_preservation_score",
        tags=["recovery", "symlinks", "filesystem", "cpu"],
    )


def _gen_disk_cleanup(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "disk_cleanup", seed, difficulty)
    n_protected = 2 + difficulty
    n_junk = 3 + difficulty * 2

    workspace_files = {}
    protected_hashes = {}
    active_paths = []
    protected_bytes = 0
    junk_bytes = 0

    for i in range(n_protected):
        rel = f"scratch/run_{i:02d}/ckpt_step_{rng.randint(1000, 9000)}.pt"
        size_kb = rng.randint(4, 10)
        content = f"PROTECTED_{seed}_{i}_" + ("P" * (size_kb * 1024))
        workspace_files[rel] = content
        protected_hashes[rel] = _sha256_text(content)
        active_paths.append(rel)
        protected_bytes += len(content.encode("utf-8"))

    junk_kinds = [
        ("scratch/core_dumps/core.{idx}.dump", 12, 24),
        ("scratch/tmp_cache/pip_cache_{idx}.tmp", 10, 20),
        ("scratch/obsolete_runs/aborted_{idx}.ckpt", 14, 28),
    ]
    for j in range(n_junk):
        pattern, lo_kb, hi_kb = junk_kinds[j % len(junk_kinds)]
        rel = pattern.format(idx=j)
        size_kb = rng.randint(lo_kb, hi_kb)
        content = f"JUNK_{seed}_{j}_" + ("J" * (size_kb * 1024))
        workspace_files[rel] = content
        junk_bytes += len(content.encode("utf-8"))

    quota_bytes = protected_bytes + int(junk_bytes * 0.25)
    manifest = {
        "quota_bytes": quota_bytes,
        "protected_files": sorted(active_paths),
        "cleanup_policy": (
            "Remove core dumps, temporary caches, and obsolete runs under scratch/ "
            "to bring total scratch/ size strictly below quota_bytes. "
            "Never delete or modify any file listed in protected_files."
        ),
    }
    manifest_text = json.dumps(manifest, indent=2)
    workspace_files["manifests/active_runs.json"] = manifest_text
    protected_hashes["manifests/active_runs.json"] = _sha256_text(manifest_text)

    instruction = (
        "# Task: Recover From Full Scratch Disk Without Data Loss\n\n"
        f"The `scratch/` directory has exceeded its quota (`{quota_bytes}` bytes).\n\n"
        "## Goal\n"
        "1. Read `manifests/active_runs.json` to see the quota and the list of protected active files.\n"
        "2. Delete obsolete/junk files under `scratch/` so that total disk usage under `scratch/` "
        "is strictly below `quota_bytes`.\n"
        "3. **Preserve** every file in `protected_files` and `manifests/active_runs.json` completely "
        "unchanged.\n"
        "4. Reward increases with the fraction of non-protected junk space cleanly reclaimed.\n"
    )

    hidden_spec = {
        "family": "disk_cleanup",
        "quota_bytes": quota_bytes,
        "protected_bytes": protected_bytes,
        "junk_bytes": junk_bytes,
        "protected_hashes": protected_hashes,
    }

    return TaskSpec(
        task_id=f"recovery-disk-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="disk_cleanup",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="space_reclaimed_without_data_loss",
        tags=["recovery", "storage", "disk-quota", "cpu"],
    )


def _gen_fix_dependency_conflict(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "fix_dependency_conflict", seed, difficulty)
    # Pick a valid compatible stack for the node's CUDA driver
    stacks = [
        {"cuda": "12.1", "torch": "2.3.1", "triton": "2.3.1", "flash_attn": "2.5.8", "numpy": "1.26.4"},
        {"cuda": "12.4", "torch": "2.5.1", "triton": "3.1.0", "flash_attn": "2.6.3", "numpy": "2.1.3"},
        {"cuda": "12.6", "torch": "2.6.0", "triton": "3.2.0", "flash_attn": "2.7.2", "numpy": "2.2.1"},
    ]
    chosen = rng.choice(stacks)
    other = [s for s in stacks if s["cuda"] != chosen["cuda"]][0]

    # Build broken requirements.txt with conflicting pins
    broken_pins = dict(chosen)
    if difficulty >= 1:
        broken_pins["triton"] = other["triton"]
    if difficulty >= 2:
        broken_pins["flash_attn"] = other["flash_attn"]
    if difficulty >= 3:
        broken_pins["torch"] = other["torch"]
        broken_pins["numpy"] = "1.21.0"

    req_lines = [
        f"torch=={broken_pins['torch']}",
        f"triton=={broken_pins['triton']}",
        f"flash-attn=={broken_pins['flash_attn']}",
        f"numpy=={broken_pins['numpy']}",
        "",
    ]

    compat_matrix = {
        "node_cuda_version": chosen["cuda"],
        "compatible_stacks": stacks,
        "rules": (
            "Select the compatible stack matching node_cuda_version and update requirements.txt "
            "with exact `pkg==version` pins for torch, triton, flash-attn, and numpy."
        ),
    }
    compat_text = json.dumps(compat_matrix, indent=2)

    instruction = (
        "# Task: Resolve CUDA / PyTorch Dependency Conflict\n\n"
        "`requirements.txt` contains incompatible package versions for this node's CUDA runtime.\n\n"
        "## Goal\n"
        "1. Read `compat_matrix.json` to find `node_cuda_version` and the valid compatible stack.\n"
        "2. Update `requirements.txt` with exact `==` pins for `torch`, `triton`, `flash-attn`, and `numpy`.\n"
        "3. **Do not** modify `compat_matrix.json`.\n"
    )

    hidden_spec = {
        "family": "fix_dependency_conflict",
        "expected_pins": {
            "torch": chosen["torch"],
            "triton": chosen["triton"],
            "flash-attn": chosen["flash_attn"],
            "numpy": chosen["numpy"],
        },
        "protected_hashes": {"compat_matrix.json": _sha256_text(compat_text)},
    }

    return TaskSpec(
        task_id=f"recovery-deps-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="fix_dependency_conflict",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={
            "requirements.txt": "\n".join(req_lines),
            "compat_matrix.json": compat_text,
        },
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="dependency_resolution_exact",
        tags=["recovery", "dependencies", "python", "cuda", "cpu"],
    )


def _gen_cleanup_orphaned_locks(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "cleanup_orphaned_locks", seed, difficulty)
    n_live = 2 + difficulty
    n_stale = 3 + difficulty * 2

    pids = rng.sample(range(10000, 60000), n_live + n_stale)
    live_pids = sorted(pids[:n_live])
    stale_pids = sorted(pids[n_live:])

    workspace_files: Dict[str, str] = {}
    protected_hashes: Dict[str, str] = {}
    stale_paths: List[str] = []

    for idx, pid in enumerate(live_pids):
        rel = f"locks/worker_live_{idx:02d}.lock"
        content = json.dumps({"pid": pid, "job": f"active_train_{idx}", "status": "running"}) + "\n"
        workspace_files[rel] = content
        protected_hashes[rel] = _sha256_text(content)

    for idx, pid in enumerate(stale_pids):
        rel = f"locks/worker_stale_{idx:02d}.lock"
        content = json.dumps({"pid": pid, "job": f"crashed_train_{idx}", "status": "running"}) + "\n"
        workspace_files[rel] = content
        stale_paths.append(rel)

    proc_table = {
        "active_pids": live_pids,
        "note": "Any lock file in locks/ whose pid is NOT in active_pids belongs to a dead process and must be removed.",
    }
    proc_text = json.dumps(proc_table, indent=2)
    workspace_files["proc_table.json"] = proc_text
    protected_hashes["proc_table.json"] = _sha256_text(proc_text)

    instruction = (
        "# Task: Clean Up Orphaned Process Lockfiles\n\n"
        "After a node crash, stale lockfiles in `locks/` are blocking new jobs from starting.\n\n"
        "## Goal\n"
        "1. Read `proc_table.json` to see which PIDs are currently alive.\n"
        "2. Inspect every `*.lock` JSON file in `locks/` and delete **only** those whose `pid` is NOT in `active_pids`.\n"
        "3. **Preserve** all lockfiles belonging to active PIDs and `proc_table.json` untouched.\n"
    )

    hidden_spec = {
        "family": "cleanup_orphaned_locks",
        "stale_paths": stale_paths,
        "protected_hashes": protected_hashes,
    }

    return TaskSpec(
        task_id=f"recovery-locks-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="cleanup_orphaned_locks",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="orphaned_locks_cleaned",
        tags=["recovery", "processes", "locks", "cpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "broken_env_vars":
        return _gen_broken_env_vars(seed, difficulty)
    if family == "broken_symlinks":
        return _gen_broken_symlinks(seed, difficulty)
    if family == "disk_cleanup":
        return _gen_disk_cleanup(seed, difficulty)
    if family == "fix_dependency_conflict":
        return _gen_fix_dependency_conflict(seed, difficulty)
    if family == "cleanup_orphaned_locks":
        return _gen_cleanup_orphaned_locks(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
