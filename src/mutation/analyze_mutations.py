#!/usr/bin/env python3
"""Phase 7: Compare WT vs Mutant secondary structures using RNAfold (MFE/ddG) + trained 2D-CNN."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import RNA

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import dot_bracket_to_pairs
from models.architectures import build_model
from models.train_dl import one_hot_seq, probs_to_pairs_greedy

OUT = ROOT / "results/mutation"
OUT.mkdir(parents=True, exist_ok=True)

def classify_shift(wt_pairs: set, mut_pairs: set, mut_pos: int, window: int = 15) -> dict:
    retained = wt_pairs & mut_pairs
    disrupted = wt_pairs - mut_pairs
    new_pairs = mut_pairs - wt_pairs
    union = len(retained) + len(disrupted) + len(new_pairs)
    jaccard_dist = 1.0 - (len(retained) / union) if union > 0 else 0.0

    # Check if any disrupted/new pair lies outside local window around mut_pos
    changed = disrupted | new_pairs
    non_local = any(abs(i - mut_pos) > window and abs(j - mut_pos) > window for i, j in changed)

    if jaccard_dist <= 0.05 and len(changed) <= 1:
        label = "No detected structural change"
    elif jaccard_dist <= 0.25 and not non_local:
        label = "Local structural alteration"
    else:
        label = "Extensive structural rearrangement"

    return {
        "retained": len(retained),
        "disrupted": len(disrupted),
        "new_formed": len(new_pairs),
        "jaccard_dist": round(float(jaccard_dist), 4),
        "label": label,
    }

@torch.no_grad()
def predict_cnn_pairs(model, seq: str, device) -> set:
    x = torch.from_numpy(one_hot_seq(seq)).unsqueeze(0).to(device)
    probs = torch.sigmoid(model(x))[0].cpu().numpy()
    return probs_to_pairs_greedy(probs, len(seq), thresh=0.5)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("cnn").to(device)
    model.load_state_dict(torch.load(ROOT / "results/models/cnn/best_model.pt", map_location=device))
    model.eval()

    # Sample 100 diverse ArchiveII sequences for paired vs unpaired in-silico mutation stress test
    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")
    sample_df = ar.groupby("family", group_keys=False).head(15).reset_index(drop=True)
    alt_base = {"A": "C", "U": "G", "G": "C", "C": "G"}

    rows = []
    for r in sample_df.itertuples(index=False):
        seq = r.sequence
        ref_pairs = dot_bracket_to_pairs(r.secondary_structure)
        paired_positions = sorted({i for pair in ref_pairs for i in pair})
        unpaired_positions = [i for i in range(len(seq)) if i not in paired_positions]

        # Test 1 paired position + 1 unpaired position per RNA when available
        targets = []
        if paired_positions:
            targets.append(("paired", paired_positions[len(paired_positions) // 2]))
        if unpaired_positions:
            targets.append(("unpaired", unpaired_positions[len(unpaired_positions) // 2]))

        wt_ss, wt_mfe = RNA.fold(seq)
        wt_rf_pairs = dot_bracket_to_pairs(wt_ss)
        wt_cnn_pairs = predict_cnn_pairs(model, seq, device)

        for site_type, pos in targets:
            mut_nt = alt_base[seq[pos]]
            mut_seq = seq[:pos] + mut_nt + seq[pos + 1:]

            mut_ss, mut_mfe = RNA.fold(mut_seq)
            mut_rf_pairs = dot_bracket_to_pairs(mut_ss)
            mut_cnn_pairs = predict_cnn_pairs(model, mut_seq, device)

            rf_res = classify_shift(wt_rf_pairs, mut_rf_pairs, pos)
            cnn_res = classify_shift(wt_cnn_pairs, mut_cnn_pairs, pos)

            rows.append({
                "id": r.id,
                "family": r.family,
                "length": len(seq),
                "site_type": site_type,
                "pos": pos,
                "mutation": f"{seq[pos]}{pos + 1}{mut_nt}",
                "ddg_kcal_mol": round(float(mut_mfe - wt_mfe), 4),
                "rnafold_jd": rf_res["jaccard_dist"],
                "rnafold_label": rf_res["label"],
                "cnn_jd": cnn_res["jaccard_dist"],
                "cnn_label": cnn_res["label"],
                "cnn_disrupted": cnn_res["disrupted"],
                "cnn_new": cnn_res["new_formed"],
            })

    out_df = pd.DataFrame(rows)
    out_csv = OUT / "insilico_mutation_stress_test.csv"
    out_df.to_csv(out_csv, index=False)

    summary = {
        "n_mutations": int(len(out_df)),
        "by_site_type": out_df.groupby("site_type")[["ddg_kcal_mol", "rnafold_jd", "cnn_jd"]].mean().round(4).to_dict(),
        "cnn_label_counts": out_df["cnn_label"].value_counts().to_dict(),
        "rnafold_label_counts": out_df["rnafold_label"].value_counts().to_dict(),
    }
    with open(OUT / "mutation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PHASE 7 MUTATION STRESS TEST SUMMARY ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
