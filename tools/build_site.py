#!/usr/bin/env python3
"""Build the minimalist static GitHub Pages site into `docs/index.html`."""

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

    rows_html = []
    for pk in packs:
        tier = html.escape(pk["resource_tier"])
        fams = ", ".join(html.escape(f) for f in pk["families"])
        rows_html.append(
            f'<tr data-tier="{tier}">'
            f'<td><strong>{html.escape(pk["name"])}</strong></td>'
            f'<td><code>{tier}</code></td>'
            f'<td>{len(pk["families"])}</td>'
            f'<td>{html.escape(pk["summary"])}<br><span class="dim">{fams}</span></td>'
            f"</tr>"
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(PROJECT_NAME)} — natural-reward cluster &amp; kernel rl environments</title>
  <meta name="description" content="{html.escape(PROJECT_TAGLINE)} ({len(packs)} packs, {total_families} families, {total_exported:,} tasks on naiss-se)." />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="{html.escape(PROJECT_NAME)}" />
  <meta property="og:description" content="{html.escape(PROJECT_TAGLINE)}" />
  <meta property="og:url" content="https://birgermoell.github.io/reward.sh/" />
  <meta property="og:image" content="https://birgermoell.github.io/reward.sh/social-preview.png" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{html.escape(PROJECT_NAME)}" />
  <meta name="twitter:description" content="{html.escape(PROJECT_TAGLINE)}" />
  <meta name="twitter:image" content="https://birgermoell.github.io/reward.sh/social-preview.png" />
  <style>
    body {{
      max-width: 820px;
      margin: 40px auto;
      padding: 0 20px 64px;
      font: 14px/1.6 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      color: #111;
      background: #fff;
    }}
    h1 {{ font-size: 22px; margin: 0 0 6px; }}
    h2 {{ font-size: 15px; margin: 32px 0 10px; border-bottom: 1px solid #ddd; padding-bottom: 4px; }}
    p {{ margin: 0 0 12px; }}
    a {{ color: #00e; }}
    a:visited {{ color: #551a8b; }}
    .dim {{ color: #666; font-size: 12.5px; }}
    .nav {{ margin: 12px 0 24px; }}
    .nav a {{ margin-right: 14px; }}
    .filters {{ margin: 0 0 12px; font-size: 13px; }}
    .filters a {{ margin-right: 10px; cursor: pointer; text-decoration: underline; }}
    .filters a.active {{ font-weight: bold; text-decoration: none; color: #111; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0 16px; font-size: 13px; }}
    th, td {{ text-align: left; vertical-align: top; padding: 8px 10px 8px 0; border-bottom: 1px solid #eee; }}
    th {{ border-bottom: 1px solid #111; font-weight: bold; }}
    pre {{
      background: #f6f6f6;
      border: 1px solid #e2e2e2;
      padding: 12px 14px;
      overflow-x: auto;
      font-size: 13px;
      line-height: 1.5;
    }}
    code {{ background: #f3f3f3; padding: 1px 4px; }}
    pre code {{ background: none; padding: 0; }}
    ul {{ padding-left: 20px; margin: 8px 0 16px; }}
    li {{ margin-bottom: 6px; }}
    footer {{ margin-top: 40px; padding-top: 12px; border-top: 1px solid #ddd; color: #666; font-size: 12.5px; }}
  </style>
</head>
<body>
  <h1>{html.escape(PROJECT_NAME)}</h1>
  <p>{html.escape(PROJECT_TAGLINE)}</p>
  <p class="dim">{len(packs)} packs · {total_families} procedural families · {total_exported:,} exported tasks · Harbor / SkyRL / NAISS</p>

  <div class="nav">
    <a href="https://huggingface.co/datasets/{html.escape(HF_DATASET_ID)}">huggingface ({html.escape(HF_DATASET_ID)})</a>
    <a href="{html.escape(GITHUB_URL)}">github</a>
    <a href="{html.escape(GITHUB_URL)}/blob/main/SPEC.md">SPEC.md</a>
    <a href="{html.escape(GITHUB_URL)}/blob/main/packs/kernel_gym/TINYGRAD_EXAMPLE.md">tinygrad / kernels</a>
  </div>

  <h2>why</h2>
  <p>
    most rl benchmarks grade against an llm judge. a compute cluster has physical ground truth:
    whether an environment recovers without losing checkpoints, how tightly slurm jobs pack onto gpus,
    and how fast a kernel runs on real hardware.
  </p>
  <p>
    every task uses a gated natural reward: correctness and data preservation are binary gates (<code>0.0</code> on failure).
    passing solutions earn <code>0.2 -&gt; 1.0</code> based on same-device, baseline-normalized efficiency.
  </p>

  <h2>fast kernels (tinygrad / uir, triton, cuda)</h2>
  <ul>
    <li>9 kernel families: <code>tiled_matmul</code>, <code>quant_gemv_q8</code> (Q8_0), <code>causal_sdpa</code>, <code>gated_deltanet</code> (GDN), <code>fused_rmsnorm</code>, <code>fused_softmax</code>, <code>fused_swiglu</code>, <code>fused_cross_entropy</code>, <code>fused_rope</code>.</li>
    <li>pure-<code>UOp</code> / <code>.uir</code> AST purity boundary (matching <code>tinygrad/slopkernels</code>) + peak-scaled <code>atol</code> tolerance.</li>
    <li><code>runners/gpu_bench_daemon.py</code> grades outside the agent container with an exclusive per-GPU <code>flock</code> and hidden shapes.</li>
  </ul>

  <h2>packs</h2>
  <div class="filters">
    filter:
    <a class="active" onclick="filterTier('all', this)">all ({len(packs)})</a>
    <a onclick="filterTier('cpu_container', this)">cpu_container</a>
    <a onclick="filterTier('simulator', this)">simulator</a>
    <a onclick="filterTier('gpu_exclusive', this)">gpu_exclusive</a>
  </div>
  <table>
    <thead>
      <tr><th>pack</th><th>tier</th><th>fam</th><th>scope</th></tr>
    </thead>
    <tbody id="pack-rows">
      {"".join(rows_html)}
    </tbody>
  </table>

  <h2>4-file pack contract</h2>
  <pre><code>packs/&lt;your_pack&gt;/
  pack.json   # metadata, resource_tier, shared base_image
  gen.py      # generate(seed, difficulty, family) -&gt; TaskSpec
  oracle.py   # standalone solver reading only the workspace
  verify.py   # out-of-sandbox grader -&gt; reward.txt + metrics.json

python3 tools/selftest.py &lt;your_pack&gt;</code></pre>

  <h2>load</h2>
  <pre><code>from datasets import load_dataset

kernels = load_dataset("{html.escape(HF_DATASET_ID)}", "kernel-gym", split="train")
recovery = load_dataset("{html.escape(HF_DATASET_ID)}", "recovery-gym", split="train")</code></pre>

  <footer>
    mit license · hosted by <a href="https://huggingface.co/{html.escape(HF_ORG)}">naiss-se</a>
  </footer>

  <script>
    function filterTier(tier, el) {{
      document.querySelectorAll('.filters a').forEach(a => a.classList.remove('active'));
      el.classList.add('active');
      document.querySelectorAll('#pack-rows tr').forEach(tr => {{
        tr.style.display = (tier === 'all' || tr.dataset.tier === tier) ? '' : 'none';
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
    print(f"Built minimalist site at {docs / 'index.html'}")


if __name__ == "__main__":
    build_site()
