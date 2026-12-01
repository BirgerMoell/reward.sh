#!/usr/bin/env python3
"""Build the static GitHub Pages site into `docs/index.html`."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import GITHUB_URL, HF_DATASET_ID, HF_ORG, PROJECT_NAME, PROJECT_TAGLINE


def build_site() -> None:
    packs = []
    total_families = 0
    for p in sorted((ROOT / "packs").glob("*/pack.json")):
        pk = json.loads(p.read_text(encoding="utf-8"))
        packs.append(pk)
        total_families += len(pk["families"])

    total_exported = total_families * 3 * 45

    cards_html = []
    for pk in packs:
        families = ", ".join(f"<code>{html.escape(f)}</code>" for f in pk["families"])
        tier = html.escape(pk["resource_tier"])
        cards_html.append(
            f'<article class="card" data-tier="{tier}">'
            f'<div class="card-head"><h3>{html.escape(pk["title"])}</h3>'
            f'<span class="badge tier-{tier}">{tier}</span></div>'
            f'<p>{html.escape(pk["summary"])}</p>'
            f'<div class="meta"><strong>Families ({len(pk["families"])}):</strong> {families}</div>'
            f'<div class="meta"><strong>Reward:</strong> <code>{html.escape(pk["reward_metric"])}</code></div>'
            f'<div class="meta"><strong>HF Config:</strong> <code>{html.escape(pk["name"])}</code></div>'
            f"</article>"
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(PROJECT_NAME)} — Natural-Reward Cluster &amp; Kernel RL Environments</title>
  <style>
    :root {{
      --bg: #0b0f17; --panel: #121826; --border: #232d42;
      --text: #e6edf7; --muted: #93a4c3; --accent: #5eead4; --accent2: #60a5fa; --pink: #f472b6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.6;
    }}
    .wrap {{ max-width: 1020px; margin: 0 auto; padding: 48px 24px 80px; }}
    header {{ margin-bottom: 36px; border-bottom: 1px solid var(--border); padding-bottom: 28px; }}
    .eyebrow {{ color: var(--accent); font-size: 13px; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600; }}
    h1 {{ font-size: 44px; margin: 8px 0 12px; letter-spacing: -0.02em; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .lead {{ font-size: 18px; color: var(--muted); max-width: 760px; margin: 0 0 20px; }}
    .stats {{ display: flex; gap: 24px; flex-wrap: wrap; margin: 20px 0 24px; }}
    .stat {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 18px; }}
    .stat strong {{ display: block; font-size: 22px; color: var(--text); }}
    .stat span {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .links a {{
      display: inline-block; margin-right: 12px; margin-bottom: 8px; padding: 9px 15px; border-radius: 8px;
      text-decoration: none; font-weight: 600; font-size: 14px;
      border: 1px solid var(--border); color: var(--text); background: var(--panel);
    }}
    .links a.primary {{ background: var(--accent); color: #06201b; border-color: var(--accent); }}
    h2 {{ margin-top: 44px; font-size: 24px; }}
    .callout {{
      background: linear-gradient(135deg, #161d31 0%, #1c1528 100%);
      border: 1px solid #3b2d56; border-radius: 14px; padding: 22px 24px; margin-top: 28px;
    }}
    .callout h2 {{ margin-top: 0; color: var(--pink); font-size: 20px; }}
    .filters {{ margin: 16px 0 20px; display: flex; gap: 8px; flex-wrap: wrap; }}
    .filters button {{
      background: var(--panel); color: var(--muted); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 13px;
    }}
    .filters button.active {{ color: var(--bg); background: var(--accent2); border-color: var(--accent2); font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }}
    .card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px;
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .card h3 {{ margin: 0; font-size: 18px; }}
    .card p {{ color: var(--muted); font-size: 14px; }}
    .meta {{ font-size: 13px; color: var(--muted); margin-top: 6px; }}
    code {{ background: #1a2335; padding: 2px 6px; border-radius: 5px; font-size: 12.5px; color: #dbeafe; }}
    pre {{
      background: #0f1522; border: 1px solid var(--border); border-radius: 10px;
      padding: 16px; overflow-x: auto; font-size: 13px; color: #dbeafe;
    }}
    .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 999px; font-weight: 600; }}
    .tier-cpu_container {{ background: #16302b; color: #5eead4; }}
    .tier-simulator {{ background: #1e293b; color: #93c5fd; }}
    .tier-gpu_exclusive {{ background: #3b1d2e; color: #f9a8d4; }}
    footer {{ margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--border); color: var(--muted); font-size: 13px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="eyebrow">NAISS &middot; Open Post-Training Infrastructure</div>
      <h1>{html.escape(PROJECT_NAME)}</h1>
      <p class="lead">{html.escape(PROJECT_TAGLINE)}</p>
      <div class="stats">
        <div class="stat"><strong>{len(packs)}</strong><span>Environment Packs</span></div>
        <div class="stat"><strong>{total_families}</strong><span>Procedural Families</span></div>
        <div class="stat"><strong>{total_exported:,}</strong><span>Exported HF Tasks</span></div>
        <div class="stat"><strong>Harbor + SkyRL</strong><span>Standard Format</span></div>
      </div>
      <div class="links">
        <a class="primary" href="https://huggingface.co/datasets/{html.escape(HF_DATASET_ID)}">Hugging Face Dataset ({html.escape(HF_ORG)})</a>
        <a href="{html.escape(GITHUB_URL)}">GitHub Repository</a>
        <a href="{html.escape(GITHUB_URL)}/blob/main/SPEC.md">Standard Spec (SPEC.md)</a>
        <a href="{html.escape(GITHUB_URL)}/blob/main/packs/kernel_gym/TINYGRAD_EXAMPLE.md">tinygrad / Kernel Guide</a>
      </div>
    </header>

    <section class="callout">
      <h2>Open RL for Fast Kernels (tinygrad, Triton, CUDA)</h2>
      <p>
        Want to contribute fast-kernel RL environments to open post-training runs (Marin, SkyRL, Harbor) without
        maintaining cluster infrastructure? <code>reward.sh</code> defines a <strong>standard 4-file pack contract</strong>
        backed by an isolated host-side GPU benchmark daemon (<code>runners/gpu_bench_daemon.py</code>):
      </p>
      <ul>
        <li><strong>Framework-agnostic:</strong> Supports <code>tinygrad</code> (<code>forward_tinygrad</code> + <code>Device.synchronize()</code>), PyTorch/Triton/CUDA (<code>torch.cuda.Event</code> + 64 MB L2 cache flush), and CPU CI fallback.</li>
        <li><strong>Same-device baseline normalization:</strong> Correctness is a hard gate (<code>0.0</code> on failure); passing kernels earn <code>0.2 &rarr; 1.0</code> based on log-speedup over the hidden baseline on the exact same GPU.</li>
        <li><strong>Zero reward hacking:</strong> Hidden shapes, overflow tests, and timers run outside the agent container under an exclusive per-GPU <code>flock</code>.</li>
      </ul>
    </section>

    <section>
      <h2>Environment Packs</h2>
      <div class="filters">
        <button class="active" onclick="filterTier('all', this)">All tiers ({len(packs)})</button>
        <button onclick="filterTier('cpu_container', this)">cpu_container</button>
        <button onclick="filterTier('simulator', this)">simulator</button>
        <button onclick="filterTier('gpu_exclusive', this)">gpu_exclusive</button>
      </div>
      <div class="grid" id="pack-grid">
        {"".join(cards_html)}
      </div>
    </section>

    <section>
      <h2>Contribute a Pack in 4 Files</h2>
      <pre>packs/tinygrad_kernels/
  pack.json    # metadata, resource_tier="gpu_exclusive", shared base_image
  gen.py       # generate(seed, difficulty, family) -> TaskSpec
  oracle.py    # standalone reference solver reading only the workspace
  verify.py    # out-of-sandbox grader -> reward.txt + metrics.json

# Validate determinism, oracle solvency, no-op=0.0, and zero leaks:
python3 tools/selftest.py tinygrad_kernels</pre>
    </section>

    <section>
      <h2>Load From Hugging Face ({html.escape(HF_ORG)})</h2>
      <pre>from datasets import load_dataset

kernels = load_dataset("{html.escape(HF_DATASET_ID)}", "kernel-gym", split="train")
recovery = load_dataset("{html.escape(HF_DATASET_ID)}", "recovery-gym", split="train")
print(kernels[0]["task_id"], kernels[0]["resource_tier"])</pre>
    </section>

    <footer>
      Open-source MIT &middot; Hosted by <a style="color:var(--accent)" href="https://huggingface.co/{html.escape(HF_ORG)}">NAISS (huggingface.co/{html.escape(HF_ORG)})</a>
    </footer>
  </div>
  <script>
    function filterTier(tier, btn) {{
      document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.querySelectorAll('#pack-grid .card').forEach(card => {{
        card.style.display = (tier === 'all' || card.dataset.tier === tier) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "index.html").write_text(page, encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built static GitHub Pages site at {docs / 'index.html'}")


if __name__ == "__main__":
    build_site()
