#!/usr/bin/env python3
"""Phase 8: Compile all model results into one clean benchmark CSV + Markdown table."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
OUT = ROOT / "results/benchmarks"
OUT.mkdir(parents=True, exist_ok=True)

def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None

def main():
    sources = {
        "RNAfold_2.8.0": ROOT / "results/baselines/rnafold_summary.json",
        "2D_CNN": ROOT / "results/models/cnn/eval_summary.json",
        "BiLSTM": ROOT / "results/models/bilstm/eval_summary.json",
        "Transformer": ROOT / "results/models/transformer/eval_summary.json",
        "RNAFM_Hybrid": ROOT / "results/models/rnafm_hybrid/eval_summary.json",
    }
    rows = []
    for name, path in sources.items():
        d = load_json(path)
        if not d:
            continue
        ts = d["test_sim"]["overall"] if "overall" in d["test_sim"] else d["test_sim"]
        ar = d["archiveii"]["overall"] if "overall" in d["archiveii"] else d["archiveii"]
        rows.append({
            "Model": name,
            "test_sim_F1": round(ts["f1_mean"], 4),
            "test_sim_MCC": round(ts["mcc_mean"], 4),
            "archiveii_F1": round(ar["f1_mean"], 4),
            "archiveii_MCC": round(ar["mcc_mean"], 4),
            "archiveii_Prec": round(ar["precision_mean"], 4),
            "archiveii_Rec": round(ar["recall_mean"], 4),
        })
    df = pd.DataFrame(rows).sort_values("archiveii_F1", ascending=False)
    df.to_csv(OUT / "final_model_comparison.csv", index=False)
    print("\n=== PHASE 8 FINAL BENCHMARK TABLE ===")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
