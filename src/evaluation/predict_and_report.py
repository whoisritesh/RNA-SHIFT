#!/usr/bin/env python3
"""Final Step (Publication Format): Predict RNA secondary structure + mutation shift
and generate print-ready academic HTML reports modelled after Nature/NAR figures."""
import argparse
import html
import json
import sys
from pathlib import Path
import pandas as pd
import torch
import RNA
from multimolecule import RnaTokenizer, RnaFmModel

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import dot_bracket_to_pairs, pair_metrics
from models.train_dl import one_hot_seq, probs_to_pairs_greedy
from models.train_hybrid_rnafm import RNAFMHybrid, extract_rnafm_emb, HF_MODEL_ID

OUT_DIR = ROOT / "results/reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pairs_to_dot_bracket(pairs: set, L: int) -> str:
    ss = ["."] * L
    occupied = set()
    kept = []
    for i, j in sorted(pairs, key=lambda p: (p[0], -p[1])):
        if i in occupied or j in occupied or i >= j:
            continue
        if any((i < a < j < b) or (a < i < b < j) for a, b in kept):
            continue
        ss[i], ss[j] = "(", ")"
        occupied.add(i)
        occupied.add(j)
        kept.append((i, j))
    return "".join(ss)


def classify_shift(wt_pairs: set, mut_pairs: set, mut_pos: int, window: int = 15) -> dict:
    retained = wt_pairs & mut_pairs
    disrupted = wt_pairs - mut_pairs
    new_pairs = mut_pairs - wt_pairs
    union = len(retained) + len(disrupted) + len(new_pairs)
    jd = 1.0 - (len(retained) / union) if union > 0 else 0.0
    changed = disrupted | new_pairs
    non_local = any(abs(i - mut_pos) > window and abs(j - mut_pos) > window for i, j in changed)
    if jd <= 0.05 and len(changed) <= 1:
        label = "No detected structural change"
    elif jd <= 0.25 and not non_local:
        label = "Local structural alteration"
    else:
        label = "Extensive structural rearrangement"
    return {
        "retained": len(retained),
        "disrupted": len(disrupted),
        "new_formed": len(new_pairs),
        "jaccard_dist": round(float(jd), 4),
        "label": label,
        "retained_pairs": sorted([list(p) for p in retained]),
        "disrupted_pairs": sorted([list(p) for p in disrupted]),
        "new_pairs": sorted([list(p) for p in new_pairs]),
    }


@torch.no_grad()
def predict_hybrid(rna_fm, tokenizer, model, seq: str, device, thresh: float = 0.5):
    seq = seq.upper().replace("T", "U")
    enc = tokenizer([seq], padding=True, truncation=True, max_length=514, return_tensors="pt")
    x_oh = torch.from_numpy(one_hot_seq(seq)).unsqueeze(0).to(device)
    emb = extract_rnafm_emb(rna_fm, enc, len(seq), device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(emb, x_oh)
    probs = torch.sigmoid(logits).float().cpu().numpy()[0]
    pairs = probs_to_pairs_greedy(probs, len(seq), thresh=thresh)
    return pairs, pairs_to_dot_bracket(pairs, len(seq))



def build_interpretation(rec: dict) -> str:
    """Generate a concise, publication-style interpretation of the mutation effect."""
    m = rec.get("mutation")
    if not m:
        return ""
    pos = m["pos"]
    wt_ss = rec["hybrid_ss"]
    rf_wt_ss = rec["rnafold_ss"]
    hs = m["hybrid_shift"]
    rs = m["rnafold_shift"]
    ddg = m["ddg"]

    hyb_ctx = "a paired stem position" if wt_ss[pos] in "()" else "an unpaired loop/bulge region"
    rf_ctx = "a paired stem position" if rf_wt_ss[pos] in "()" else "an unpaired loop/bulge region"

    # Energetic effect sentence
    if ddg > 0.5:
        energy_msg = f"destabilizes the thermodynamic fold (&Delta;&Delta;G = {ddg:+.3f} kcal/mol)"
    elif ddg < -0.5:
        energy_msg = f"slightly stabilizes the minimum free-energy fold (&Delta;&Delta;G = {ddg:+.3f} kcal/mol)"
    else:
        energy_msg = f"has a minimal thermodynamic free-energy effect (&Delta;&Delta;G = {ddg:+.3f} kcal/mol)"

    # Structural verdict sentence
    if hs["label"] == "No detected structural change" and rs["label"] == "No detected structural change":
        verdict = (
            f"Both <strong>RNAFM_Hybrid</strong> and <strong>RNAfold 2.8.0</strong> predict that {m['name']} "
            f"is structurally tolerated, retaining the wild-type base-pairing topology "
            f"(Jaccard distance {hs['jaccard_dist']:.4f} and {rs['jaccard_dist']:.4f}, respectively)."
        )
    elif hs["label"] == rs["label"]:
        verdict = (
            f"Both models agree that {m['name']} induces {'an' if hs['label'].lower().startswith(('a','e','i','o','u')) else 'a'} <strong>{hs['label'].lower()}</strong> "
            f"(RNAFM_Hybrid: {hs['disrupted']} disrupted / {hs['new_formed']} new pairs, JD = {hs['jaccard_dist']:.4f}; "
            f"RNAfold: {rs['disrupted']} disrupted / {rs['new_formed']} new pairs, JD = {rs['jaccard_dist']:.4f})."
        )
    else:
        verdict = (
            f"The two models diverge: <strong>RNAFM_Hybrid</strong> predicts <em>{hs['label'].lower()}</em> "
            f"({hs['disrupted']} disrupted, {hs['new_formed']} new pairs; JD = {hs['jaccard_dist']:.4f}), "
            f"whereas <strong>RNAfold 2.8.0</strong> predicts <em>{rs['label'].lower()}</em> "
            f"({rs['disrupted']} disrupted, {rs['new_formed']} new pairs; JD = {rs['jaccard_dist']:.4f}). "
            f"This reflects higher sensitivity of {'physics-based MFE refolding (RNAfold)' if rs['jaccard_dist'] >= hs['jaccard_dist'] else 'pretrained evolutionary embeddings (RNAFM_Hybrid)'} to this substitution."
        )

    return (
        f'<div class="interp-box">'
        f'<strong>Structural Interpretation:</strong> '
        f'The single-point substitution <strong>{html.escape(m["name"])}</strong> occurs at nucleotide position {pos + 1} '
        f'({hyb_ctx} in RNAFM_Hybrid; {rf_ctx} in RNAfold) and {energy_msg}. '
        f'{verdict}'
        f'</div>'
    )


def render_html_report(rec: dict, out_path: Path):
    payload = json.dumps(rec)

    known_rows = ""
    if rec.get("hybrid_metrics"):
        hm = rec["hybrid_metrics"]
        rm = rec["rnafold_metrics"]
        known_rows = f"""
        <tr>
          <td>RNAFM_Hybrid vs. Reference (GT)</td>
          <td class="num">{hm['f1']:.4f}</td>
          <td class="num">{hm['mcc']:.4f}</td>
          <td class="num">{hm['precision']:.4f}</td>
          <td class="num">{hm['recall']:.4f}</td>
        </tr>
        <tr>
          <td>RNAfold 2.8.0 vs. Reference (GT)</td>
          <td class="num">{rm['f1']:.4f}</td>
          <td class="num">{rm['mcc']:.4f}</td>
          <td class="num">{rm['precision']:.4f}</td>
          <td class="num">{rm['recall']:.4f}</td>
        </tr>"""

    mut_table_html = ""
    if rec.get("mutation"):
        m = rec["mutation"]
        hs = m["hybrid_shift"]
        rs = m["rnafold_shift"]
        mut_table_html = f"""
        <h2>3. In Silico Single-Point Mutation Analysis ({html.escape(m['name'])})</h2>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">Position</th>
              <th class="num">&Delta;&Delta;G (kcal/mol)</th>
              <th class="num">Jaccard Distance</th>
              <th class="num">Retained</th>
              <th class="num">Disrupted</th>
              <th class="num">New Pairs</th>
              <th>Classification</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>RNAFM_Hybrid</td>
              <td class="num">{m['pos'] + 1}</td>
              <td class="num">{m['ddg']:+.3f}</td>
              <td class="num">{hs['jaccard_dist']:.4f}</td>
              <td class="num">{hs['retained']}</td>
              <td class="num">{hs['disrupted']}</td>
              <td class="num">{hs['new_formed']}</td>
              <td>{html.escape(hs['label'])}</td>
            </tr>
            <tr>
              <td>RNAfold 2.8.0</td>
              <td class="num">{m['pos'] + 1}</td>
              <td class="num">{m['ddg']:+.3f}</td>
              <td class="num">{rs['jaccard_dist']:.4f}</td>
              <td class="num">{rs['retained']}</td>
              <td class="num">{rs['disrupted']}</td>
              <td class="num">{rs['new_formed']}</td>
              <td>{html.escape(rs['label'])}</td>
            </tr>
          </tbody>
        </table>
        <p class="table-note">Table 2. Comparative structural perturbation metrics for substitution {html.escape(m['name'])} (pos {m['pos'] + 1}). Free-energy change (&Delta;&Delta;G) is computed via ViennaRNA 2.8.0 (MFE<sub>mutant</sub> &minus; MFE<sub>wild-type</sub>).</p>
        {build_interpretation(rec)}
        """

    ref_tab_btn = '<button class="tab" data-view="ref">Reference (GT)</button>' if rec.get("ref_ss") else ""
    mut_tab_btn = f'<button class="tab" data-view="mut">Mutant ({html.escape(rec["mutation"]["name"])})</button>' if rec.get("mutation") else ""

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RNA-SHIFT Report — {html.escape(rec['id'])}</title>
<style>
  :root {{
    --bg: #ffffff;
    --ink: #1a1a1a;
    --muted: #555555;
    --rule: #d0d0d0;
    --rule-strong: #1a1a1a;
    --blue: #0072B2;
    --vermilion: #D55E00;
    --gold: #B8860B;
    --slate: #666666;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    background: var(--bg);
    color: var(--ink);
    margin: 0;
    padding: 36px 24px 64px;
    line-height: 1.55;
  }}
  .page {{ max-width: 980px; margin: 0 auto; }}
  .topbar {{
    display: flex; justify-content: space-between; align-items: center;
    font-family: Arial, Helvetica, sans-serif; font-size: 0.78rem;
    color: var(--muted); border-bottom: 1px solid var(--rule); padding-bottom: 8px; margin-bottom: 20px;
  }}
  .topbar a {{ color: var(--ink); text-decoration: none; }}
  .topbar a:hover {{ text-decoration: underline; }}
  .print-btn {{
    font-family: Arial, Helvetica, sans-serif; font-size: 0.75rem;
    background: #fff; color: #1a1a1a; border: 1px solid #999; padding: 4px 10px;
    cursor: pointer; border-radius: 2px;
  }}
  .print-btn:hover {{ background: #f5f5f5; }}
  h1 {{
    font-size: 1.65rem; font-weight: normal; margin: 0 0 6px; letter-spacing: -0.01em;
    word-break: break-word;
  }}
  .meta-line {{
    font-family: Arial, Helvetica, sans-serif; font-size: 0.84rem; color: var(--muted);
    margin: 0 0 22px; padding-bottom: 14px; border-bottom: 2px solid var(--rule-strong);
  }}
  h2 {{
    font-family: Arial, Helvetica, sans-serif; font-size: 0.92rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink);
    margin: 28px 0 10px;
  }}
  table {{
    width: 100%; border-collapse: collapse; margin: 6px 0 6px;
    font-family: Arial, Helvetica, sans-serif; font-size: 0.84rem;
    border-top: 2px solid var(--rule-strong); border-bottom: 1.5px solid var(--rule-strong);
  }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid #e6e6e6; }}
  th {{ font-weight: 700; border-bottom: 1px solid var(--rule-strong); font-size: 0.78rem; color: var(--ink); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .table-note {{ font-size: 0.78rem; color: var(--muted); margin: 4px 0 0; font-style: italic; }}

  .fig-controls {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin: 14px 0 10px; font-family: Arial, Helvetica, sans-serif;
  }}
  .tabs {{ display: flex; gap: 0; border: 1px solid #999; border-radius: 2px; overflow: hidden; }}
  .tab {{
    background: #ffffff; color: #333; border: none; border-right: 1px solid #ccc;
    padding: 6px 12px; font-size: 0.78rem; cursor: pointer; font-family: Arial, Helvetica, sans-serif;
  }}
  .tab:last-child {{ border-right: none; }}
  .tab:hover {{ background: #f2f2f2; }}
  .tab.active {{ background: #1a1a1a; color: #ffffff; font-weight: 600; }}

  .fig-grid {{
    display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 18px;
    border-top: 1px solid var(--rule); padding-top: 14px;
  }}
  @media (max-width: 820px) {{ .fig-grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ border: 1px solid #e0e0e0; background: #fff; padding: 10px; }}
  .panel-label {{
    font-family: Arial, Helvetica, sans-serif; font-size: 0.78rem; font-weight: 700;
    color: var(--ink); display: flex; justify-content: space-between; margin-bottom: 6px;
  }}
  .panel-label span.sub {{ font-weight: 400; color: var(--muted); }}
  svg#structSvg, svg#arcSvg {{ width: 100%; height: 340px; display: block; }}
  svg#arcSvg {{ height: 210px; }}
  canvas#rna3d {{ width: 100%; height: 340px; display: block; cursor: grab; }}
  canvas#rna3d:active {{ cursor: grabbing; }}
  .legend {{
    display: flex; gap: 16px; flex-wrap: wrap;
    font-family: Arial, Helvetica, sans-serif; font-size: 0.76rem; color: var(--muted);
    margin: 10px 0 4px;
  }}
  .swatch {{ display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 5px; }}
  .dot-swatch {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; vertical-align: middle; margin-right: 5px; }}
  .caption {{ font-size: 0.82rem; color: #333; margin: 6px 0 0; line-height: 1.45; }}

  .seq-label {{
    font-family: Arial, Helvetica, sans-serif; font-size: 0.74rem; font-weight: 700;
    color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; margin: 12px 0 3px;
  }}
  pre {{
    font-family: "Courier New", Courier, monospace; font-size: 0.8rem;
    background: #fafafa; border: 1px solid #e0e0e0; padding: 8px 10px;
    margin: 0; white-space: pre-wrap; word-break: break-all; color: #1a1a1a;
  }}
  footer {{
    margin-top: 36px; padding-top: 10px; border-top: 1px solid var(--rule);
    font-family: Arial, Helvetica, sans-serif; font-size: 0.74rem; color: var(--muted);
    display: flex; justify-content: space-between;
  }}
  @media print {{
    body {{ padding: 0; }}
    .topbar .print-btn, .tabs {{ display: none; }}
    .panel {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <div><a href="index.html">&larr; All Reports</a> &nbsp;/&nbsp; RNA-SHIFT Structural Analysis Report</div>
    <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
  </div>

  <h1>{html.escape(rec['id'])}</h1>
  <p class="meta-line">
    <strong>Classification:</strong> {html.escape(rec['category'])} &nbsp;&middot;&nbsp;
    <strong>Family:</strong> {html.escape(rec['family'])} &nbsp;&middot;&nbsp;
    <strong>Length:</strong> {rec['length']} nt &nbsp;&middot;&nbsp;
    <strong>WT MFE (RNAfold 2.8.0):</strong> {rec['wt_mfe']:.2f} kcal/mol
  </p>

  <h2>1. Structural Summary</h2>
  <table>
    <thead>
      <tr>
        <th>Prediction Method</th>
        <th class="num">{'F1' if rec.get('hybrid_metrics') else 'Base Pairs'}</th>
        <th class="num">{'MCC' if rec.get('hybrid_metrics') else 'Length (nt)'}</th>
        <th class="num">{'Precision' if rec.get('hybrid_metrics') else 'WT MFE (kcal/mol)'}</th>
        <th class="num">{'Recall' if rec.get('hybrid_metrics') else 'Note'}</th>
      </tr>
    </thead>
    <tbody>
      {known_rows if known_rows else f'''
      <tr>
        <td>RNAFM_Hybrid (proposed)</td>
        <td class="num">{rec['hybrid_pair_count']}</td>
        <td class="num">{rec['length']}</td>
        <td class="num">—</td>
        <td class="num">No reference structure</td>
      </tr>
      <tr>
        <td>RNAfold 2.8.0 (baseline)</td>
        <td class="num">{rec['rnafold_pair_count']}</td>
        <td class="num">{rec['length']}</td>
        <td class="num">{rec['wt_mfe']:.2f}</td>
        <td class="num">Thermodynamic MFE</td>
      </tr>'''}
    </tbody>
  </table>
  <p class="table-note">Table 1. Summary of predicted secondary structure metrics for {html.escape(rec['id'])}. Base pairs were extracted with a greedy non-crossing decoder (threshold 0.5).</p>

  <h2>2. Secondary Structure Visualization</h2>
  <div class="fig-controls">
    <div class="tabs" id="viewTabs">
      <button class="tab active" data-view="hybrid">WT: RNAFM_Hybrid</button>
      <button class="tab" data-view="rnafold">WT: RNAfold 2.8.0</button>
      {ref_tab_btn}
      {mut_tab_btn}
    </div>
    <div style="font-size:0.76rem; color:#555;" id="pairBadge"></div>
  </div>

  <div class="fig-grid">
    <div class="panel">
      <div class="panel-label"><span>A. Circular Base-Pairing Diagram</span><span class="sub">2D SVG</span></div>
      <svg id="structSvg" viewBox="0 0 520 390"></svg>
    </div>
    <div class="panel">
      <div class="panel-label"><span>B. Topological 3D Projection</span><span class="sub">Drag to rotate</span></div>
      <canvas id="rna3d" width="440" height="340"></canvas>
    </div>
  </div>

  <div class="panel" style="margin-top: 14px;">
    <div class="panel-label"><span>C. Linear Arc Diagram (5' &rarr; 3')</span><span class="sub">Stem &amp; long-range contacts</span></div>
    <svg id="arcSvg" viewBox="0 0 940 200"></svg>
  </div>

  <div class="legend">
    <span><i class="swatch" style="background:#0072B2"></i>G&ndash;C pair</span>
    <span><i class="swatch" style="background:#666666"></i>A&ndash;U / G&ndash;U pair</span>
    <span><i class="swatch" style="border-top:2px dashed #D55E00"></i>Disrupted pair (vs. WT)</span>
    <span><i class="dot-swatch" style="background:#B8860B"></i>Substituted nucleotide</span>
  </div>
  <p class="caption"><strong>Figure 1.</strong> Predicted secondary structure topology for <em>{html.escape(rec['id'])}</em>. <strong>(A)</strong> Circular chord representation of predicted canonical base pairs. <strong>(B)</strong> Interactive 3D topological projection derived from predicted base-pair connectivity (not atomic PDB coordinates). <strong>(C)</strong> Linear arc diagram highlighting nested stems and long-range interactions from 5' to 3'.</p>

  {mut_table_html}

  <h2>{'4' if rec.get('mutation') else '3'}. Sequence and Dot-Bracket Notation</h2>
  <div class="seq-label">Wild-Type Sequence (5' &rarr; 3')</div>
  <pre>{html.escape(rec['sequence'])}</pre>
  <div class="seq-label">RNAFM_Hybrid Predicted Structure</div>
  <pre>{html.escape(rec['hybrid_ss'])}</pre>
  <div class="seq-label">RNAfold 2.8.0 Predicted Structure</div>
  <pre>{html.escape(rec['rnafold_ss'])}</pre>
  {f"<div class='seq-label'>Reference Structure (Ground Truth)</div><pre>{html.escape(rec['ref_ss'])}</pre>" if rec.get('ref_ss') else ""}
  {f"<div class='seq-label'>Mutant Sequence ({html.escape(rec['mutation']['name'])})</div><pre>{html.escape(rec['mutation']['mut_seq'])}</pre><div class='seq-label'>Mutant Predicted Structure (RNAFM_Hybrid)</div><pre>{html.escape(rec['mutation']['mut_hybrid_ss'])}</pre>" if rec.get('mutation') else ""}

  <footer>
    <span>RNA-SHIFT Pipeline &middot; Pretrained RNA-FM + 2D Dilated ResNet</span>
    <span>Sample: {html.escape(rec['id'])}</span>
  </footer>
</div>

<script>
const REC = {payload};
const NT_FILL = {{ A: "#4d4d4d", U: "#7f7f7f", G: "#0072B2", C: "#262626" }};

function parsePairs(ss) {{
  const st = [], out = [];
  for (let i = 0; i < ss.length; i++) {{
    if (ss[i] === '(') st.push(i);
    else if (ss[i] === ')' && st.length) out.push([st.pop(), i]);
  }}
  return out;
}}

function getViewData(view) {{
  if (view === 'rnafold') return {{ seq: REC.sequence, ss: REC.rnafold_ss, pairs: parsePairs(REC.rnafold_ss), mutPos: -1, disrupted: [] }};
  if (view === 'ref' && REC.ref_ss) return {{ seq: REC.sequence, ss: REC.ref_ss, pairs: parsePairs(REC.ref_ss), mutPos: -1, disrupted: [] }};
  if (view === 'mut' && REC.mutation) return {{
    seq: REC.mutation.mut_seq,
    ss: REC.mutation.mut_hybrid_ss,
    pairs: parsePairs(REC.mutation.mut_hybrid_ss),
    mutPos: REC.mutation.pos,
    disrupted: REC.mutation.hybrid_shift.disrupted_pairs || []
  }};
  return {{ seq: REC.sequence, ss: REC.hybrid_ss, pairs: parsePairs(REC.hybrid_ss), mutPos: REC.mutation ? REC.mutation.pos : -1, disrupted: [] }};
}}

function draw2D(data) {{
  const svg = document.getElementById('structSvg');
  svg.innerHTML = '';
  const ns = 'http://www.w3.org/2000/svg';
  const L = data.seq.length;
  const cx = 260, cy = 195, R = Math.min(152, Math.max(108, 128 + L * 0.08));
  const pts = [];
  for (let i = 0; i < L; i++) {{
    const ang = -Math.PI / 2 + (2 * Math.PI * i) / L;
    pts.push([cx + R * Math.cos(ang), cy + R * Math.sin(ang)]);
  }}

  const ring = document.createElementNS(ns, 'polyline');
  ring.setAttribute('points', pts.map(p => p.join(',')).join(' '));
  ring.setAttribute('fill', 'none');
  ring.setAttribute('stroke', '#cccccc');
  ring.setAttribute('stroke-width', '1.1');
  svg.appendChild(ring);

  data.disrupted.forEach(([i, j]) => {{
    if (i >= L || j >= L) return;
    const p1 = pts[i], p2 = pts[j];
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', `M ${{p1[0]}} ${{p1[1]}} Q ${{cx}} ${{cy}} ${{p2[0]}} ${{p2[1]}}`);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', '#D55E00');
    path.setAttribute('stroke-width', '1.6');
    path.setAttribute('stroke-dasharray', '4 3');
    svg.appendChild(path);
  }});

  data.pairs.forEach(([i, j]) => {{
    const p1 = pts[i], p2 = pts[j];
    const isGC = (data.seq[i] === 'G' && data.seq[j] === 'C') || (data.seq[i] === 'C' && data.seq[j] === 'G');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute('d', `M ${{p1[0]}} ${{p1[1]}} Q ${{cx}} ${{cy}} ${{p2[0]}} ${{p2[1]}}`);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', isGC ? '#0072B2' : '#7a7a7a');
    path.setAttribute('stroke-opacity', isGC ? '0.82' : '0.55');
    path.setAttribute('stroke-width', isGC ? '1.6' : '1.1');
    svg.appendChild(path);
  }});

  const showLabels = L <= 90;
  const nodeR = L > 140 ? 2.0 : (L > 80 ? 3.0 : 5.2);
  for (let i = 0; i < L; i++) {{
    const [x, y] = pts[i];
    const isMut = i === data.mutPos;
    const c = document.createElementNS(ns, 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y);
    c.setAttribute('r', isMut ? nodeR + 2.8 : nodeR);
    c.setAttribute('fill', isMut ? '#B8860B' : (NT_FILL[data.seq[i]] || '#333'));
    c.setAttribute('stroke', '#ffffff');
    c.setAttribute('stroke-width', isMut ? '1.4' : '0.6');
    const title = document.createElementNS(ns, 'title');
    title.textContent = `${{data.seq[i]}}${{i + 1}} (${{data.ss[i]}})`;
    c.appendChild(title);
    svg.appendChild(c);

    if (showLabels) {{
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / L;
      const lx = cx + (R + 13) * Math.cos(ang);
      const ly = cy + (R + 13) * Math.sin(ang);
      const t = document.createElementNS(ns, 'text');
      t.setAttribute('x', lx); t.setAttribute('y', ly + 3);
      t.setAttribute('text-anchor', 'middle');
      t.setAttribute('font-family', 'Arial, Helvetica, sans-serif');
      t.setAttribute('font-size', L > 60 ? '7.2' : '9');
      t.setAttribute('fill', isMut ? '#B8860B' : '#333333');
      t.setAttribute('font-weight', isMut ? 'bold' : 'normal');
      t.textContent = data.seq[i];
      svg.appendChild(t);
    }}
  }}
  document.getElementById('pairBadge').textContent = `${{data.pairs.length}} predicted pairs`;
}}

function drawArc(data) {{
  const svg = document.getElementById('arcSvg');
  svg.innerHTML = '';
  const ns = 'http://www.w3.org/2000/svg';
  const L = data.seq.length;
  const W = 900, x0 = 20, baseY = 172;
  const step = L > 1 ? W / (L - 1) : 1;

  const line = document.createElementNS(ns, 'line');
  line.setAttribute('x1', x0); line.setAttribute('y1', baseY);
  line.setAttribute('x2', x0 + W); line.setAttribute('y2', baseY);
  line.setAttribute('stroke', '#333333'); line.setAttribute('stroke-width', '1.1');
  svg.appendChild(line);

  data.disrupted.forEach(([i, j]) => {{
    if (i >= L || j >= L) return;
    const x1 = x0 + i * step, x2 = x0 + j * step;
    const rx = (x2 - x1) / 2, ry = Math.min(150, Math.max(12, rx * 0.72));
    const p = document.createElementNS(ns, 'path');
    p.setAttribute('d', `M ${{x1}} ${{baseY}} A ${{rx}} ${{ry}} 0 0 1 ${{x2}} ${{baseY}}`);
    p.setAttribute('fill', 'none'); p.setAttribute('stroke', '#D55E00');
    p.setAttribute('stroke-width', '1.4'); p.setAttribute('stroke-dasharray', '4 3');
    svg.appendChild(p);
  }});

  data.pairs.forEach(([i, j]) => {{
    const x1 = x0 + i * step, x2 = x0 + j * step;
    const rx = (x2 - x1) / 2, ry = Math.min(150, Math.max(12, rx * 0.72));
    const isGC = (data.seq[i] === 'G' && data.seq[j] === 'C') || (data.seq[i] === 'C' && data.seq[j] === 'G');
    const p = document.createElementNS(ns, 'path');
    p.setAttribute('d', `M ${{x1}} ${{baseY}} A ${{rx}} ${{ry}} 0 0 1 ${{x2}} ${{baseY}}`);
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', isGC ? '#0072B2' : '#7a7a7a');
    p.setAttribute('stroke-opacity', isGC ? '0.85' : '0.55');
    p.setAttribute('stroke-width', isGC ? '1.5' : '1.0');
    svg.appendChild(p);
  }});

  if (data.mutPos >= 0 && data.mutPos < L) {{
    const mx = x0 + data.mutPos * step;
    const mc = document.createElementNS(ns, 'circle');
    mc.setAttribute('cx', mx); mc.setAttribute('cy', baseY); mc.setAttribute('r', '4.5');
    mc.setAttribute('fill', '#B8860B');
    svg.appendChild(mc);
    const mt = document.createElementNS(ns, 'text');
    mt.setAttribute('x', mx); mt.setAttribute('y', baseY + 17);
    mt.setAttribute('text-anchor', 'middle'); mt.setAttribute('font-family', 'Arial, Helvetica, sans-serif');
    mt.setAttribute('fill', '#B8860B'); mt.setAttribute('font-size', '9.5'); mt.setAttribute('font-weight', 'bold');
    mt.textContent = `pos ${{data.mutPos + 1}}`;
    svg.appendChild(mt);
  }}
}}

let rotX = 0.42, rotY = 0.58, isDrag = false, lastX = 0, lastY = 0, current3D = null;
const canvas = document.getElementById('rna3d');
const ctx = canvas.getContext('2d');

function build3DCoords(data) {{
  const L = data.seq.length;
  const pts = [];
  const radius = 92;
  const turns = Math.max(2.2, L / 18);
  for (let i = 0; i < L; i++) {{
    const t = i / Math.max(1, L - 1);
    const ang = t * Math.PI * 2 * turns;
    const zWave = Math.sin(t * Math.PI * 2) * 30;
    pts.push({{
      x: Math.cos(ang) * radius * (0.65 + 0.35 * Math.sin(t * Math.PI)),
      y: (t - 0.5) * 185,
      z: Math.sin(ang) * radius * (0.65 + 0.35 * Math.sin(t * Math.PI)) + zWave
    }});
  }}
  return pts;
}}

function project(p) {{
  const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
  const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
  let x = p.x * cosY - p.z * sinY;
  let z = p.x * sinY + p.z * cosY;
  let y = p.y * cosX - z * sinX;
  z = p.y * sinX + z * cosX;
  const scale = 320 / (380 + z);
  return {{ x: canvas.width / 2 + x * scale, y: canvas.height / 2 + y * scale, z, scale }};
}}

function render3D() {{
  if (!current3D) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const pts3 = current3D.pts.map(project);

  ctx.beginPath();
  ctx.strokeStyle = '#c8c8c8';
  ctx.lineWidth = 1.4;
  pts3.forEach((p, i) => i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y));
  ctx.stroke();

  current3D.data.pairs.forEach(([i, j]) => {{
    const p1 = pts3[i], p2 = pts3[j];
    const isGC = (current3D.data.seq[i] === 'G' && current3D.data.seq[j] === 'C') ||
                 (current3D.data.seq[i] === 'C' && current3D.data.seq[j] === 'G');
    ctx.beginPath();
    ctx.strokeStyle = isGC ? 'rgba(0,114,178,0.82)' : 'rgba(110,110,110,0.52)';
    ctx.lineWidth = isGC ? 1.8 : 1.1;
    ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }});

  const order = pts3.map((p, i) => ({{ p, i }})).sort((a, b) => b.p.z - a.p.z);
  order.forEach(({{ p, i }}) => {{
    const isMut = i === current3D.data.mutPos;
    ctx.beginPath();
    ctx.fillStyle = isMut ? '#B8860B' : (NT_FILL[current3D.data.seq[i]] || '#333');
    ctx.arc(p.x, p.y, (isMut ? 6.0 : 2.9) * p.scale, 0, Math.PI * 2);
    ctx.fill();
  }});
}}

canvas.addEventListener('mousedown', e => {{ isDrag = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => isDrag = false);
window.addEventListener('mousemove', e => {{
  if (!isDrag) return;
  rotY += (e.clientX - lastX) * 0.01;
  rotX += (e.clientY - lastY) * 0.01;
  lastX = e.clientX; lastY = e.clientY;
  render3D();
}});

function setView(view) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  const data = getViewData(view);
  draw2D(data);
  drawArc(data);
  current3D = {{ data, pts: build3DCoords(data) }};
  render3D();
}}

document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => setView(btn.dataset.view)));
setView('hybrid');
</script>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")


def render_index(records: list, out_path: Path):
    rows_html = []
    for r in records:
        f1_txt = f"{r['hybrid_metrics']['f1']:.4f}" if r.get("hybrid_metrics") else "—"
        shift_txt = r["mutation"]["hybrid_shift"]["label"] if r.get("mutation") else "—"
        rows_html.append(f"""
        <tr>
          <td><a href="{html.escape(r['report_file'])}">{html.escape(r['id'])}</a></td>
          <td>{html.escape(r['category'])}</td>
          <td>{html.escape(r['family'])}</td>
          <td class="num">{r['length']}</td>
          <td class="num">{f1_txt}</td>
          <td>{html.escape(shift_txt)}</td>
        </tr>""")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>RNA-SHIFT Supplementary Reports</title>
<style>
  body {{
    font-family: Georgia, "Times New Roman", serif;
    background: #ffffff; color: #1a1a1a; padding: 40px 24px; margin: 0; line-height: 1.5;
  }}
  .page {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-size: 1.65rem; font-weight: normal; margin: 0 0 6px; }}
  p {{ font-family: Arial, Helvetica, sans-serif; font-size: 0.86rem; color: #555; margin: 0 0 20px; border-bottom: 2px solid #1a1a1a; padding-bottom: 12px; }}
  table {{
    width: 100%; border-collapse: collapse; font-family: Arial, Helvetica, sans-serif; font-size: 0.85rem;
    border-top: 2px solid #1a1a1a; border-bottom: 1.5px solid #1a1a1a;
  }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e6e6e6; }}
  th {{ font-weight: 700; border-bottom: 1px solid #1a1a1a; font-size: 0.78rem; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  a {{ color: #0072B2; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<div class="page">
  <h1>RNA-SHIFT: Per-Sample Analysis Reports</h1>
  <p>Supplementary HTML reports comparing <strong>RNAFM_Hybrid</strong> and <strong>RNAfold 2.8.0</strong> predictions with circular chord diagrams, 3D topological projections, and mutation perturbation metrics.</p>
  <table>
    <thead><tr><th>Sample ID</th><th>Type</th><th>Family</th><th class="num">Length (nt)</th><th class="num">Hybrid F1</th><th>Mutation Verdict</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
</div>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")


def build_default_examples() -> list:
    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")
    examples = []
    for fam in ["tRNA", "5S_rRNA", "RNaseP"]:
        sub = ar[ar["family"] == fam]
        if len(sub) > 0:
            row = sub.iloc[0]
            examples.append({
                "id": f"known_{fam}_{row['id']}",
                "category": "Known",
                "family": fam,
                "sequence": row["sequence"],
                "ref_ss": row["secondary_structure"],
                "mut_pos": len(row["sequence"]) // 3,
            })

    unknowns = [
        ("unknown_hairpin_01", "Synthetic Stem-Loop", "GGGCCUUCGGGCCUUCGGCCCGAAGGC", 4),
        ("unknown_multiloop_02", "Uncharacterized Motif", "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA", 25),
        ("unknown_riboswitch_like_03", "Candidate Regulatory RNA", "GGGAACGUAGCGUAAUGCUGGACUCGGUUCGAUCCGAGUCUAGCAUUACGCUACGUUCCC", 12),
    ]
    for uid, fam, seq, mpos in unknowns:
        examples.append({
            "id": uid,
            "category": "Unknown",
            "family": fam,
            "sequence": seq,
            "ref_ss": None,
            "mut_pos": mpos,
        })
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_id", type=str, default=None, help="Optional single custom RNA ID")
    ap.add_argument("--sequence", type=str, default=None, help="Optional single custom RNA sequence")
    ap.add_argument("--mut_pos", type=int, default=None, help="Optional 0-based mutation index")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RNA-SHIFT] Loading RNAFM_Hybrid on {device}...")
    tokenizer = RnaTokenizer.from_pretrained(HF_MODEL_ID)
    rna_fm = RnaFmModel.from_pretrained(HF_MODEL_ID).to(device).eval()
    emb_dim = int(getattr(rna_fm.config, "hidden_size", 640))
    model = RNAFMHybrid(emb_dim=emb_dim).to(device)
    model.load_state_dict(torch.load(ROOT / "results/models/rnafm_hybrid/best_model.pt", map_location=device))
    model.eval()

    if args.sequence:
        examples = [{
            "id": args.input_id or "custom_rna",
            "category": "Unknown",
            "family": "Custom Input",
            "sequence": args.sequence.upper().replace("T", "U"),
            "ref_ss": None,
            "mut_pos": args.mut_pos,
        }]
    else:
        examples = build_default_examples()

    alt_base = {"A": "C", "U": "G", "G": "C", "C": "G"}
    summary_path = OUT_DIR / "reports_summary.json"
    existing = {}
    if summary_path.exists():
        for r in json.loads(summary_path.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    for ex in examples:
        seq = ex["sequence"]
        L = len(seq)
        wt_hyb_pairs, wt_hyb_ss = predict_hybrid(rna_fm, tokenizer, model, seq, device)
        wt_rf_ss, wt_mfe = RNA.fold(seq)
        wt_rf_pairs = dot_bracket_to_pairs(wt_rf_ss)

        rec = {
            "id": ex["id"],
            "category": ex["category"],
            "family": ex["family"],
            "length": L,
            "sequence": seq,
            "ref_ss": ex.get("ref_ss"),
            "hybrid_ss": wt_hyb_ss,
            "hybrid_pair_count": len(wt_hyb_pairs),
            "rnafold_ss": wt_rf_ss,
            "rnafold_pair_count": len(wt_rf_pairs),
            "wt_mfe": float(wt_mfe),
            "report_file": f"{ex['id']}.html",
        }

        if ex.get("ref_ss"):
            ref_pairs = dot_bracket_to_pairs(ex["ref_ss"])
            rec["hybrid_metrics"] = pair_metrics(ref_pairs, wt_hyb_pairs, L)
            rec["rnafold_metrics"] = pair_metrics(ref_pairs, wt_rf_pairs, L)

        mpos = ex.get("mut_pos")
        if mpos is not None and 0 <= mpos < L:
            mut_nt = alt_base.get(seq[mpos], "C")
            mut_seq = seq[:mpos] + mut_nt + seq[mpos + 1:]
            mut_hyb_pairs, mut_hyb_ss = predict_hybrid(rna_fm, tokenizer, model, mut_seq, device)
            mut_rf_ss, mut_mfe = RNA.fold(mut_seq)
            mut_rf_pairs = dot_bracket_to_pairs(mut_rf_ss)
            rec["mutation"] = {
                "name": f"{seq[mpos]}{mpos + 1}{mut_nt}",
                "pos": mpos,
                "mut_seq": mut_seq,
                "mut_hybrid_ss": mut_hyb_ss,
                "ddg": float(mut_mfe - wt_mfe),
                "hybrid_shift": classify_shift(wt_hyb_pairs, mut_hyb_pairs, mpos),
                "rnafold_shift": classify_shift(wt_rf_pairs, mut_rf_pairs, mpos),
            }

        render_html_report(rec, OUT_DIR / rec["report_file"])
        existing[rec["id"]] = rec
        print(f"  [HTML] Saved {OUT_DIR / rec['report_file']}")

    all_records = sorted(existing.values(), key=lambda r: (r["category"], r["id"]))
    render_index(all_records, OUT_DIR / "index.html")
    summary_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"\n[DONE] Updated {len(all_records)} publication-grade reports: {OUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
