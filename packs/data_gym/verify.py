"""Out-of-sandbox verifier for DataGym.

Usage:
    python3 verify.py <workspace_dir> <hidden_spec.json> <out_dir>
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_consolidate(ws: Path, spec: dict) -> dict:
    packed = ws / "packed"
    if not packed.is_dir():
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "packed/ missing"}}

    files = sorted(p for p in packed.glob("*.jsonl.gz") if p.is_file())
    if not files or len(files) > spec["max_output_files"]:
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "invalid output file count"}}

    records = []
    out_bytes = 0
    try:
        for f in files:
            out_bytes += f.stat().st_size
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        obj = json.loads(line)
                        records.append(json.dumps(obj, sort_keys=True))
    except Exception as exc:
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": str(exc)}}

    records.sort()
    digest = _sha256_text("\n".join(records))
    correct = len(records) == spec["expected_count"] and digest == spec["expected_digest"]
    if not correct:
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "record mismatch"}}

    ratio = spec["raw_bytes"] / max(1, out_bytes)
    # 1.0x -> 0.2, >= 4.0x -> 1.0
    frac = max(0.0, min(1.0, (ratio - 1.0) / 3.0))
    reward = round(0.2 + 0.8 * frac, 6)
    return {
        "correct": True,
        "preserved": True,
        "reward": reward,
        "metric": "compression_ratio",
        "achieved": round(ratio, 3),
        "raw_bytes": spec["raw_bytes"],
        "packed_bytes": out_bytes,
    }


def verify_dedup(ws: Path, spec: dict) -> dict:
    clean_p = ws / "output/clean.jsonl"
    stats_p = ws / "output/stats.json"
    if not clean_p.is_file() or not stats_p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "output files missing"}}

    try:
        got = [
            json.dumps(json.loads(line), sort_keys=True)
            for line in clean_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        stats = json.loads(stats_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": str(exc)}}

    correct = got == spec["expected_kept"] and stats == spec["expected_stats"]
    return {
        "correct": correct,
        "preserved": True,
        "reward": 1.0 if correct else 0.0,
        "metric": "dedup_exact_match",
    }


def verify_detect_corrupted(ws: Path, spec: dict) -> dict:
    for rel, expected_hash in spec["protected_hashes"].items():
        p = ws / rel
        if not p.is_file() or _sha256_file(p) != expected_hash:
            return {"correct": False, "preserved": False, "reward": 0.0, "details": {"error": "shards modified"}}

    rep_p = ws / "quarantine_report.json"
    if not rep_p.is_file():
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": "report missing"}}

    try:
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"correct": False, "preserved": True, "reward": 0.0, "details": {"error": str(exc)}}

    exp_bad = set(spec["corrupted_shards"])
    exp_good = set(spec["valid_shards"])
    got_bad = set(rep.get("corrupted_shards", [])) if isinstance(rep.get("corrupted_shards"), list) else set()
    got_good = set(rep.get("valid_shards", [])) if isinstance(rep.get("valid_shards"), list) else set()

    correct = (got_bad == exp_bad) and (got_good == exp_good)
    return {
        "correct": correct,
        "preserved": True,
        "reward": 1.0 if correct else 0.0,
        "metric": "corrupted_shard_exact_detection",
    }


def main() -> None:
    ws = Path(sys.argv[1]).resolve()
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[3]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    family = spec["family"]
    if family == "consolidate_small_files":
        res = verify_consolidate(ws, spec)
    elif family == "deduplicate_jsonl":
        res = verify_dedup(ws, spec)
    elif family == "detect_corrupted_shards":
        res = verify_detect_corrupted(ws, spec)
    else:
        res = {"correct": False, "preserved": False, "reward": 0.0}

    (out_dir / "reward.txt").write_text(f"{res['reward']:.6f}\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
