#!/usr/bin/env python3
"""Phase 4: Parallel RNAfold 2.8.0 thermodynamic baseline evaluation."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import RNA  # ViennaRNA Python bindings

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import dot_bracket_to_pairs, pair_metrics, bootstrap_ci

OUT = ROOT / "results/baselines"
OUT.mkdir(parents=True, exist_ok=True)

def fold_one(args: tuple) -> dict:
    seq_id, seq, true_ss, family = args
    pred_ss, mfe = RNA.fold(seq)
    true_pairs = dot_bracket_to_pairs(true_ss)
    pred_pairs = dot_bracket_to_pairs(pred_ss)
    m = pair_metrics(true_pairs, pred_pairs, len(seq))
    return {
        "id": seq_id,
        "family": family,
        "length": len(seq),
        "mfe_kcal_mol": float(mfe),
        "pred_ss": pred_ss,
        "true_pairs": len(true_pairs),
        "pred_pairs": len(pred_pairs),
        **m,
    }

def summarize(df: pd.DataFrame) -> dict:
    return {
        "n": int(len(df)),
        "f1_mean": float(df["f1"].mean()),
        "f1_ci95": bootstrap_ci(df["f1"].to_numpy()),
        "mcc_mean": float(df["mcc"].mean()),
        "mcc_ci95": bootstrap_ci(df["mcc"].to_numpy()),
        "precision_mean": float(df["precision"].mean()),
        "recall_mean": float(df["recall"].mean()),
        "specificity_mean": float(df["specificity"].mean()),
        "mfe_mean": float(df["mfe_kcal_mol"].mean()),
    }

def evaluate_dataset(df: pd.DataFrame, label: str, workers: int = 8) -> dict:
    print(f"\n[RUNNING RNAfold] {label} ({len(df)} sequences, workers={workers})...")
    tasks = [
        (r.id, r.sequence, r.secondary_structure, getattr(r, "family", "bpRNA_test_sim"))
        for r in df.itertuples(index=False)
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(fold_one, tasks, chunksize=64))
    res_df = pd.DataFrame(rows)
    out_csv = OUT / f"rnafold_{label}.csv"
    res_df.to_csv(out_csv, index=False)

    summary = {"overall": summarize(res_df)}
    if "family" in res_df.columns and res_df["family"].nunique() > 1:
        summary["per_family"] = {
            fam: summarize(g) for fam, g in res_df.groupby("family")
        }
    print(f"  -> Saved {out_csv}")
    print(f"  -> {label} overall F1 = {summary['overall']['f1_mean']:.4f} "
          f"(95% CI: {summary['overall']['f1_ci95'][0]:.4f} - {summary['overall']['f1_ci95'][1]:.4f}), "
          f"MCC = {summary['overall']['mcc_mean']:.4f}")
    return summary

def main():
    bp = pd.read_parquet(ROOT / "data/processed/bprna_clean.parquet")
    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")
    test_sim = bp[bp["split"] == "test_sim"].reset_index(drop=True)

    full_summary = {
        "tool": "ViennaRNA RNAfold 2.8.0 (MFE)",
        "test_sim": evaluate_dataset(test_sim, "test_sim", workers=8),
        "archiveii": evaluate_dataset(ar, "archiveii", workers=8),
    }
    with open(OUT / "rnafold_summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    print("\n=== PHASE 4 RNAfold BASELINE SUMMARY ===")
    print(json.dumps(full_summary, indent=2))

if __name__ == "__main__":
    main()
