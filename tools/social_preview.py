#!/usr/bin/env python3
"""Generate a minimalist 1200x630 Open Graph / Twitter social preview image."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import HF_DATASET_ID, PROJECT_NAME, PROJECT_TAGLINE


def _load_mono(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/Library/Fonts/Courier New Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/Library/Fonts/Courier New.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=1 if (bold and path.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def build_social_preview() -> None:
    packs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "packs").glob("*/pack.json"))]
    total_families = sum(len(pk["families"]) for pk in packs)
    total_tasks = total_families * 3 * 45

    W, H = 1200, 630
    img = Image.new("RGB", (W, H), "#ffffff")
    draw = ImageDraw.Draw(img)

    # Subtle outer frame
    draw.rectangle([36, 36, W - 36, H - 36], outline="#dddddd", width=2)

    f_title = _load_mono(64, bold=True)
    f_sub = _load_mono(24, bold=False)
    f_meta = _load_mono(20, bold=False)
    f_code = _load_mono(19, bold=False)
    f_small = _load_mono(18, bold=False)

    # Title
    draw.text((84, 86), f"$ {PROJECT_NAME}", fill="#111111", font=f_title)
    draw.line([(84, 174), (W - 84, 174)], fill="#111111", width=2)

    # Tagline (2 lines)
    draw.text((84, 198), "Open RL environments with natural physical rewards", fill="#222222", font=f_sub)
    draw.text((84, 232), "for cluster engineering and fast GPU kernels.", fill="#222222", font=f_sub)

    # Stats line
    stats = f"{len(packs)} packs  ·  {total_families} procedural families  ·  {total_tasks:,} tasks  ·  Harbor / SkyRL"
    draw.text((84, 286), stats, fill="#555555", font=f_meta)

    # Minimalist terminal output box
    box_top = 342
    box_bot = 516
    draw.rectangle([84, box_top, W - 84, box_bot], fill="#f6f6f6", outline="#e0e0e0", width=2)

    lines = [
        "[PASS] recovery-gym   | cpu_container  | noop=0.000 | oracle=1.000",
        "[PASS] slurm-gym      | simulator      | noop=0.000 | oracle=1.000",
        "[PASS] training-gym   | simulator      | noop=0.000 | oracle=1.000",
        "[PASS] kernel-gym     | gpu_exclusive  | tinygrad / triton / cuda",
    ]
    y = box_top + 22
    for ln in lines:
        draw.text((108, y), ln, fill="#111111", font=f_code)
        y += 35

    # Footer
    draw.text((84, 548), f"huggingface.co/datasets/{HF_DATASET_ID}", fill="#0000ee", font=f_small)
    draw.text((W - 84, 548), "birgermoell.github.io/reward.sh", fill="#555555", font=f_small, anchor="ra")

    out = ROOT / "docs" / "social-preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG", optimize=True)
    print(f"Wrote {out} ({W}x{H})")


if __name__ == "__main__":
    build_social_preview()
