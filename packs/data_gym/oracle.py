"""Standalone oracle for DataGym. Reads only the current workspace."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path


def solve_consolidate(ws: Path) -> None:
    out_dir = ws / "packed"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in sorted((ws / "raw_shards").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lines.append(line)
    with gzip.open(out_dir / "dataset.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write("\n".join(lines) + "\n")


def solve_dedup(ws: Path) -> None:
    out_dir = ws / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    seen = set()
    dups = 0
    malformed = 0

    for line in (ws / "input/corpus.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            malformed += 1
            continue
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("id"), str)
            or not obj["id"].strip()
            or not isinstance(obj.get("text"), str)
            or not obj["text"].strip()
        ):
            malformed += 1
            continue
        norm = " ".join(obj["text"].lower().split())
        if norm in seen:
            dups += 1
            continue
        seen.add(norm)
        kept.append(json.dumps(obj))

    (out_dir / "clean.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    stats = {
        "kept_records": len(kept),
        "duplicates_removed": dups,
        "malformed_removed": malformed,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def solve_detect_corrupted(ws: Path) -> None:
    shards_dir = ws / "shards"
    expected_hashes = {}
    for line in (shards_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            expected_hashes[parts[1]] = parts[0]

    corrupted = []
    valid = []
    for p in sorted(shards_dir.glob("*.jsonl")):
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        is_bad = False
        if expected_hashes.get(p.name) != digest:
            is_bad = True
        else:
            for line in raw.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    is_bad = True
                    break
                if (
                    not isinstance(obj, dict)
                    or not isinstance(obj.get("doc_id"), str)
                    or not isinstance(obj.get("tokens"), list)
                    or not obj["tokens"]
                    or not all(isinstance(t, int) and not isinstance(t, bool) for t in obj["tokens"])
                ):
                    is_bad = True
                    break
        if is_bad:
            corrupted.append(p.name)
        else:
            valid.append(p.name)

    report = {"corrupted_shards": sorted(corrupted), "valid_shards": sorted(valid)}
    (ws / "quarantine_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ws = Path.cwd()
    if (ws / "raw_shards").exists():
        solve_consolidate(ws)
    elif (ws / "input/corpus.jsonl").exists():
        solve_dedup(ws)
    elif (ws / "shards/checksums.sha256").exists():
        solve_detect_corrupted(ws)
    else:
        raise RuntimeError("Could not detect DataGym family from workspace")


if __name__ == "__main__":
    main()
