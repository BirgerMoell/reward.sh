"""Standalone oracle for BuildGym."""

from __future__ import annotations

import json
from pathlib import Path


def solve_containerfile(ws: Path) -> None:
    pol = json.loads((ws / "container_policy.json").read_text(encoding="utf-8"))
    df = (
        f"FROM {pol['required_base_image']}\n"
        "WORKDIR /app\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*\n"
        "COPY requirements.txt /app/requirements.txt\n"
        "RUN pip install --no-cache-dir -r requirements.txt\n"
        "COPY . /app\n"
        f"USER {pol['required_non_root_user']}\n"
        'CMD ["python3", "train.py"]\n'
    )
    (ws / "Dockerfile").write_text(df, encoding="utf-8")


def solve_unit_tests(ws: Path) -> None:
    code = '''"""Expand compact Slurm nodelists like `berzelius[01-03,07]`."""

import re


def expand_nodelist(spec: str):
    m = re.fullmatch(r"([^\[]+)\[([^\]]+)\]", spec.strip())
    if not m:
        return [spec.strip()]
    prefix, body = m.group(1), m.group(2)
    out = []
    for part in body.split(","):
        part = part.strip()
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            width = len(lo_s) if lo_s.startswith("0") else 0
            for num in range(int(lo_s), int(hi_s) + 1):
                out.append(f"{prefix}{num:0{width}d}" if width else f"{prefix}{num}")
        else:
            out.append(f"{prefix}{part}")
    return out
'''
    (ws / "nodelist.py").write_text(code, encoding="utf-8")


def solve_hotloop(ws: Path) -> None:
    code = '''"""Optimized O(N + M) filter using a hash set."""


def filter_docs(docs, blocklist):
    blocked = set(blocklist)
    return [d for d in docs if d["id"] not in blocked]
'''
    (ws / "fast_prep.py").write_text(code, encoding="utf-8")


def main() -> None:
    ws = Path.cwd()
    if (ws / "container_policy.json").exists():
        solve_containerfile(ws)
    elif (ws / "test_nodelist.py").exists():
        solve_unit_tests(ws)
    elif (ws / "fast_prep.py").exists():
        solve_hotloop(ws)
    else:
        raise RuntimeError("Could not detect BuildGym family")


if __name__ == "__main__":
    main()
