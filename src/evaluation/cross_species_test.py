#!/usr/bin/env python3
"""Multi-Kingdom & All-Family Verification Suite for RNA-SHIFT.
Tests RNAFM_Hybrid vs RNAfold 2.8.0 across diverse ArchiveII species/strains
and all 9 RNA families, generating a publication-grade HTML report per sample."""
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
from evaluation.predict_and_report import (
    predict_hybrid,
    classify_shift,
    render_html_report,
    render_index,
)
from models.train_hybrid_rnafm import RNAFMHybrid, HF_MODEL_ID

OUT_DIR = ROOT / "results/reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pick_diverse_samples(ar: pd.DataFrame, max_len: int = 510) -> list:
    """Pick 1 representative organism/strain from every RNA family in ArchiveII (<=510 nt for RNA-FM)."""
    examples = []
    # Filter to RNA-FM context window so every sample runs cleanly
    ar_fit = ar[ar["sequence"].str.len() <= max_len].copy()
    for fam in sorted(ar_fit["family"].unique()):
        sub = ar_fit[ar_fit["family"] == fam].sort_values("id")
        # Pick the median-length entry as a fair representative
        row = sub.iloc[len(sub) // 2]
        seq = row["sequence"]
        examples.append({
            "id": f"species_{fam}_{row['id']}",
            "category": "Known",
            "family": fam,
            "sequence": seq,
            "ref_ss": row["secondary_structure"],
            "mut_pos": len(seq) // 3,
        })

    # Add cross-kingdom / viral / plant / fungal test inputs (unknown structures)
    extras = [
        (
            "viral_stemloop_SARS_like",
            "Virus (Coronaviridae motif)",
            "GGGUUUCUGGUGUAUACUCCUUUGAUUUGAAUGGGUUUUAACACCACAGAACUUCUCC",
            15,
        ),
        (
            "fungal_hairpin_Moryzae_like",
            "Fungus (Magnaporthe motif)",
            "GCGGCUCAGGCUAAGCCUCGUGGCUGAGCUUGCUUGGCCAUGGUUGAGCUG",
            11,
        ),
        (
            "plant_miRNA_precursor_like",
            "Plant (Oryza pre-miRNA motif)",
            "GGGCUGAGCUUGGUGAAUGUGUCUUGUCCGUAGGUACACAUUUCACCAAGCUCAGCCU",
            18,
        ),
    ]
    for eid, fam, seq, mpos in extras:
        examples.append({
            "id": eid,
            "category": "Unknown",
            "family": fam,
            "sequence": seq,
            "ref_ss": None,
            "mut_pos": mpos,
        })
    return examples


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RNA-SHIFT Cross-Species Suite] Loading RNAFM_Hybrid on {device}...")
    tokenizer = RnaTokenizer.from_pretrained(HF_MODEL_ID)
    rna_fm = RnaFmModel.from_pretrained(HF_MODEL_ID).to(device).eval()
    emb_dim = int(getattr(rna_fm.config, "hidden_size", 640))
    model = RNAFMHybrid(emb_dim=emb_dim).to(device)
    model.load_state_dict(torch.load(ROOT / "results/models/rnafm_hybrid/best_model.pt", map_location=device))
    model.eval()

    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")
    examples = pick_diverse_samples(ar)
    alt_base = {"A": "C", "U": "G", "G": "C", "C": "G"}

    summary_path = OUT_DIR / "reports_summary.json"
    existing = {}
    if summary_path.exists():
        for r in json.loads(summary_path.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    rows = []
    for ex in examples:
        seq = ex["sequence"].upper().replace("T", "U")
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

        hyb_f1 = rf_f1 = None
        if ex.get("ref_ss"):
            ref_pairs = dot_bracket_to_pairs(ex["ref_ss"])
            rec["hybrid_metrics"] = pair_metrics(ref_pairs, wt_hyb_pairs, L)
            rec["rnafold_metrics"] = pair_metrics(ref_pairs, wt_rf_pairs, L)
            hyb_f1 = round(rec["hybrid_metrics"]["f1"], 4)
            rf_f1 = round(rec["rnafold_metrics"]["f1"], 4)

        mpos = ex.get("mut_pos")
        verdict = "—"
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
            verdict = rec["mutation"]["hybrid_shift"]["label"]

        render_html_report(rec, OUT_DIR / rec["report_file"])
        existing[rec["id"]] = rec
        rows.append({
            "Sample": ex["id"],
            "Family": ex["family"],
            "Len": L,
            "Hybrid_F1": hyb_f1 if hyb_f1 is not None else "—",
            "RNAfold_F1": rf_f1 if rf_f1 is not None else "—",
            "Mutation": rec["mutation"]["name"] if "mutation" in rec else "—",
            "Hybrid_Verdict": verdict,
        })

    all_records = sorted(existing.values(), key=lambda r: (r["category"], r["id"]))
    render_index(all_records, OUT_DIR / "index.html")
    summary_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")

    print("\n=== CROSS-SPECIES & ALL-FAMILY VERIFICATION TABLE ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n[DONE] Generated {len(rows)} new reports. Open: {OUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
