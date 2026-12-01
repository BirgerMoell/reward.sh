"""Procedural generator for DataGym (CPU storage & dataset pipeline tasks)."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

from core.config import BASE_IMAGES
from core.schema import TaskSpec, rng_for

PACK = "data-gym"
FAMILIES = ("consolidate_small_files", "deduplicate_jsonl", "detect_corrupted_shards")

_WORDS = [
    "tensor", "gradient", "kernel", "cluster", "lustre", "slurm", "checkpoint",
    "attention", "softmax", "throughput", "latency", "scheduler", "memory",
    "bandwidth", "sharding", "pipeline", "tokenizer", "dataset", "epoch", "loss",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_doc_text(rng, n_words: int = 16) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def _gen_consolidate_small_files(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "consolidate_small_files", seed, difficulty)
    n_files = 15 + difficulty * 10  # d1: 25, d2: 35, d3: 45 tiny files
    max_output_files = 2

    workspace_files: Dict[str, str] = {}
    canonical_records: List[str] = []
    raw_bytes = 0

    for i in range(n_files):
        recs = []
        for j in range(rng.randint(2, 4)):
            rec = {
                "id": f"doc_{i:03d}_{j:02d}",
                "split": "train",
                "text": _make_doc_text(rng, 24),
            }
            line = json.dumps(rec, sort_keys=True)
            recs.append(line)
            canonical_records.append(line)
        content = "\n".join(recs) + "\n"
        rel = f"raw_shards/part_{i:04d}.jsonl"
        workspace_files[rel] = content
        raw_bytes += len(content.encode("utf-8"))

    canonical_records.sort()
    expected_digest = _sha256_text("\n".join(canonical_records))

    instruction = (
        "# Task: Consolidate Small Dataset Files for Parallel Filesystem\n\n"
        f"`raw_shards/` contains {n_files} tiny `.jsonl` files, causing metadata overhead on a shared cluster filesystem.\n\n"
        "## Goal\n"
        f"1. Read all JSONL records from `raw_shards/*.jsonl` and write them into at most `{max_output_files}` "
        "gzip-compressed JSONL file(s) under `packed/` (ending in `.jsonl.gz`, e.g. `packed/dataset.jsonl.gz`).\n"
        "2. Preserve **100% of records** with exact fields (`id`, `split`, `text`) and no duplicates or drops.\n"
        "3. Reward scales with compression efficiency (bytes saved relative to raw size).\n"
    )

    hidden_spec = {
        "family": "consolidate_small_files",
        "expected_count": len(canonical_records),
        "expected_digest": expected_digest,
        "max_output_files": max_output_files,
        "raw_bytes": raw_bytes,
    }

    return TaskSpec(
        task_id=f"data-consolidate-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="consolidate_small_files",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="compression_ratio_with_exact_integrity",
        tags=["data", "storage", "compression", "cpu"],
    )


def _gen_deduplicate_jsonl(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "deduplicate_jsonl", seed, difficulty)
    n_unique = 12 + difficulty * 8
    unique_texts = []
    seen_norm = set()
    while len(unique_texts) < n_unique:
        t = _make_doc_text(rng, 14)
        norm = " ".join(t.lower().split())
        if norm not in seen_norm:
            seen_norm.add(norm)
            unique_texts.append(t)

    lines: List[str] = []
    expected_kept: List[str] = []
    seen_out = set()
    doc_counter = 0

    for t in unique_texts:
        rec = {"id": f"r_{doc_counter:04d}", "text": t}
        doc_counter += 1
        lines.append(json.dumps(rec))
        norm = " ".join(t.lower().split())
        if norm not in seen_out:
            seen_out.add(norm)
            expected_kept.append(json.dumps(rec, sort_keys=True))

        # Inject exact or whitespace/case duplicates
        if rng.random() < 0.5:
            dup_text = f"  {t.upper()}   " if difficulty >= 2 else t
            lines.append(json.dumps({"id": f"r_{doc_counter:04d}", "text": dup_text}))
            doc_counter += 1

    # Inject malformed JSON lines & missing-key records
    n_bad = 2 + difficulty * 2
    for b in range(n_bad):
        if b % 2 == 0:
            lines.append("{corrupted json line " + str(b))
        else:
            lines.append(json.dumps({"id": f"bad_{b}"}))  # missing text

    # Keep deterministic order of first appearances by shuffling only non-first?
    # Actually keeping lines in order above guarantees first-seen == expected_kept!
    corpus_text = "\n".join(lines) + "\n"

    instruction = (
        "# Task: Clean and Deduplicate a Noisy JSONL Corpus\n\n"
        "`input/corpus.jsonl` contains valid documents, duplicate documents (including case/whitespace variants), "
        "malformed JSON lines, and records missing required keys (`id`, `text`).\n\n"
        "## Goal\n"
        "1. Write `output/clean.jsonl` containing only valid JSON objects with non-empty string `id` and `text`.\n"
        "2. Deduplicate by normalized text (`' '.join(text.lower().split())`), keeping the **first** occurrence.\n"
        "3. Write `output/stats.json` with keys `kept_records`, `duplicates_removed`, and `malformed_removed`.\n"
    )

    hidden_spec = {
        "family": "deduplicate_jsonl",
        "expected_kept": expected_kept,
        "expected_stats": {
            "kept_records": len(expected_kept),
            "duplicates_removed": (len(lines) - n_bad) - len(expected_kept),
            "malformed_removed": n_bad,
        },
    }

    return TaskSpec(
        task_id=f"data-dedup-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="deduplicate_jsonl",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files={"input/corpus.jsonl": corpus_text},
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="dedup_exact_integrity",
        tags=["data", "deduplication", "jsonl", "cpu"],
    )


def _gen_detect_corrupted_shards(seed: int, difficulty: int) -> TaskSpec:
    rng = rng_for(PACK, "detect_corrupted_shards", seed, difficulty)
    n_shards = 6 + difficulty * 3  # d1: 9, d2: 12, d3: 15
    n_bad = max(2, n_shards // 3)
    bad_indices = set(rng.sample(range(n_shards), n_bad))

    workspace_files: Dict[str, str] = {}
    protected_hashes: Dict[str, str] = {}
    checksum_lines: List[str] = []
    corrupted_names: List[str] = []
    valid_names: List[str] = []

    for i in range(n_shards):
        fname = f"shard_{i:02d}.jsonl"
        rel = f"shards/{fname}"
        recs = [
            json.dumps({"doc_id": f"s{i}_{j}", "tokens": [rng.randint(1, 50000) for _ in range(6)]})
            for j in range(5)
        ]
        good_content = "\n".join(recs) + "\n"
        good_hash = _sha256_text(good_content)

        if i in bad_indices:
            corrupted_names.append(fname)
            fault_type = i % 3
            if fault_type == 0:
                # Checksum mismatch (silent bit flip)
                actual_content = good_content + "CORRUPT\n"
                checksum_lines.append(f"{good_hash}  {fname}")
            elif fault_type == 1:
                # Valid checksum, but truncated JSON line inside
                actual_content = "\n".join(recs[:-1]) + '\n{"doc_id": "trunc"\n'
                checksum_lines.append(f"{_sha256_text(actual_content)}  {fname}")
            else:
                # Valid checksum & JSON, but missing required key `tokens`
                recs[-1] = json.dumps({"doc_id": f"s{i}_missing"})
                actual_content = "\n".join(recs) + "\n"
                checksum_lines.append(f"{_sha256_text(actual_content)}  {fname}")
            workspace_files[rel] = actual_content
            protected_hashes[rel] = _sha256_text(actual_content)
        else:
            valid_names.append(fname)
            workspace_files[rel] = good_content
            protected_hashes[rel] = good_hash
            checksum_lines.append(f"{good_hash}  {fname}")

    checksum_text = "\n".join(checksum_lines) + "\n"
    workspace_files["shards/checksums.sha256"] = checksum_text
    protected_hashes["shards/checksums.sha256"] = _sha256_text(checksum_text)

    instruction = (
        "# Task: Detect Corrupted Dataset Shards\n\n"
        "`shards/` contains `.jsonl` dataset shards and `shards/checksums.sha256`.\n"
        "A shard is **corrupted** if ANY of the following holds:\n"
        "1. Its SHA-256 digest does not match `shards/checksums.sha256`.\n"
        "2. Any line is not valid JSON.\n"
        "3. Any record is missing `doc_id` (str) or `tokens` (non-empty list of ints).\n\n"
        "## Goal\n"
        "Write `quarantine_report.json` with:\n"
        '```json\n{"corrupted_shards": [...], "valid_shards": [...]}\n```\n'
        "Both lists must contain sorted basenames (e.g. `shard_02.jsonl`). **Do not** modify any file in `shards/`.\n"
    )

    hidden_spec = {
        "family": "detect_corrupted_shards",
        "corrupted_shards": sorted(corrupted_names),
        "valid_shards": sorted(valid_names),
        "protected_hashes": protected_hashes,
    }

    return TaskSpec(
        task_id=f"data-corrupt-d{difficulty}-s{seed:04d}",
        pack=PACK,
        family="detect_corrupted_shards",
        seed=seed,
        difficulty=difficulty,
        resource_tier="cpu_container",
        base_image=BASE_IMAGES["cpu_container"],
        instruction=instruction,
        workspace_files=workspace_files,
        hidden_spec=hidden_spec,
        timeout_sec=60,
        reward_metric="shard_detection_f1",
        tags=["data", "integrity", "validation", "cpu"],
    )


def generate(seed: int, difficulty: int = 1, family: Optional[str] = None) -> TaskSpec:
    if family is None:
        family = FAMILIES[seed % len(FAMILIES)]
    if family == "consolidate_small_files":
        return _gen_consolidate_small_files(seed, difficulty)
    if family == "deduplicate_jsonl":
        return _gen_deduplicate_jsonl(seed, difficulty)
    if family == "detect_corrupted_shards":
        return _gen_detect_corrupted_shards(seed, difficulty)
    raise ValueError(f"Unknown family: {family}")
