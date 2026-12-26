#!/usr/bin/env python3
"""Phase 3: EDA, validation, CD-HIT-EST clustering, and leak-free splits for RNA-SHIFT."""
import json
import subprocess
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
RAW_BPRNA = ROOT / "data/raw/bprna/train.parquet"
RAW_ARCH = ROOT / "data/raw/archiveii/test.parquet"
PROC = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
PROC.mkdir(parents=True, exist_ok=True)
SPLITS.mkdir(parents=True, exist_ok=True)

BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}
OPEN_B = set(BRACKET_PAIRS.keys())
CLOSE_B = set(BRACKET_PAIRS.values())
VALID_NT = set("AUGC")

def parse_dot_bracket(ss: str) -> tuple[bool, int, bool]:
    """Validate dot-bracket string. Returns (is_valid, num_pairs, has_pseudoknot)."""
    stacks = {o: [] for o in OPEN_B}
    close_to_open = {v: k for k, v in BRACKET_PAIRS.items()}
    pairs = 0
    has_pk = False
    for i, ch in enumerate(ss):
        if ch in OPEN_B:
            stacks[ch].append(i)
            if ch != "(":
                has_pk = True
        elif ch in CLOSE_B:
            o = close_to_open[ch]
            if not stacks[o]:
                return False, 0, has_pk
            stacks[o].pop()
            pairs += 1
        elif ch != ".":
            return False, 0, has_pk
    if any(stacks[o] for o in OPEN_B):
        return False, 0, has_pk
    return True, pairs, has_pk

def clean_df(df: pd.DataFrame, name: str, max_len: int = 512) -> tuple[pd.DataFrame, dict]:
    n_raw = len(df)
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.upper().str.replace("T", "U")
    df["secondary_structure"] = df["secondary_structure"].astype(str)
    df["length"] = df["sequence"].str.len()

    # Check valid nucleotides, matching lengths, and length cap
    valid_seq = df["sequence"].apply(lambda s: len(s) >= 10 and set(s).issubset(VALID_NT))
    match_len = df["length"] == df["secondary_structure"].str.len()
    len_ok = df["length"] <= max_len

    # Deduplicate exact sequences within dataset
    df = df[valid_seq & match_len & len_ok].drop_duplicates(subset=["sequence"]).reset_index(drop=True)

    # Validate dot-bracket & extract stats
    parsed = df["secondary_structure"].apply(parse_dot_bracket)
    df["ss_valid"] = parsed.apply(lambda x: x[0])
    df["num_pairs"] = parsed.apply(lambda x: x[1])
    df["has_pseudoknot"] = parsed.apply(lambda x: x[2])
    df = df[df["ss_valid"]].reset_index(drop=True)

    # Class imbalance (fraction of LxL upper triangle that is paired)
    df["pair_density"] = df.apply(
        lambda r: (r["num_pairs"] / (r["length"] * (r["length"] - 1) / 2)) if r["length"] > 1 else 0.0,
        axis=1,
    )

    stats = {
        "dataset": name,
        "raw_count": int(n_raw),
        "clean_count": int(len(df)),
        "dropped_count": int(n_raw - len(df)),
        "length_min": int(df["length"].min()),
        "length_median": float(df["length"].median()),
        "length_max": int(df["length"].max()),
        "pseudoknot_fraction": float(df["has_pseudoknot"].mean()),
        "mean_pair_density": float(df["pair_density"].mean()),
    }
    if "family" in df.columns:
        stats["family_counts"] = dict(Counter(df["family"]))
    return df, stats

def run_cdhit(df: pd.DataFrame, fasta_path: Path, out_prefix: Path, identity: float = 0.80) -> pd.Series:
    """Cluster sequences with cd-hit-est at 80% identity and return cluster representative IDs."""
    with open(fasta_path, "w") as f:
        for i, row in df.iterrows():
            f.write(f">{row['id']}\n{row['sequence']}\n")

    cmd = [
        "cd-hit-est", "-i", str(fasta_path), "-o", str(out_prefix),
        "-c", str(identity), "-n", "5", "-M", "8000", "-T", "8", "-d", "0",
    ]
    print(f"\n[RUNNING] {' '.join(cmd)}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    # Parse .clstr file
    clstr_map = {}
    current_cluster = -1
    with open(str(out_prefix) + ".clstr") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">Cluster"):
                current_cluster = int(line.split()[1])
            else:
                seq_id = line.split(">")[1].split("...")[0]
                clstr_map[seq_id] = current_cluster
    return df["id"].map(clstr_map)

def main():
    print("[1/4] Loading raw Parquet datasets...")
    bp_raw = pd.read_parquet(RAW_BPRNA)
    ar_raw = pd.read_parquet(RAW_ARCH)

    print("[2/4] Cleaning, validating dot-bracket, and computing EDA stats (max_len=512)...")
    bp_clean, bp_stats = clean_df(bp_raw, "bpRNA-1m", max_len=512)
    ar_clean, ar_stats = clean_df(ar_raw, "ArchiveII", max_len=512)

    # Remove any exact sequence overlap between bpRNA and ArchiveII (keep ArchiveII as pure test)
    arch_seqs = set(ar_clean["sequence"])
    overlap = bp_clean["sequence"].isin(arch_seqs)
    n_overlap = int(overlap.sum())
    bp_clean = bp_clean[~overlap].reset_index(drop=True)
    bp_stats["removed_exact_overlap_with_archiveii"] = n_overlap

    print("[3/4] Running CD-HIT-EST (80% identity) on bpRNA-1m...")
    bp_clean["cluster_id"] = run_cdhit(
        bp_clean,
        PROC / "bprna_clean.fasta",
        PROC / "bprna_cdhit80",
        identity=0.80,
    )
    n_clusters = int(bp_clean["cluster_id"].nunique())
    bp_stats["cdhit80_clusters"] = n_clusters

    # Assign entire clusters to train (80%) / val (10%) / test_sim (10%) — ZERO cluster leakage
    import numpy as np
    rng = np.random.default_rng(42)
    clusters = bp_clean["cluster_id"].unique()
    rng.shuffle(clusters)
    n_tr = int(0.80 * len(clusters))
    n_va = int(0.10 * len(clusters))
    train_c = set(clusters[:n_tr])
    val_c = set(clusters[n_tr:n_tr + n_va])
    bp_clean["split"] = bp_clean["cluster_id"].apply(
        lambda c: "train" if c in train_c else ("val" if c in val_c else "test_sim")
    )
    bp_stats["split_counts"] = dict(Counter(bp_clean["split"]))

    print("[4/4] Saving processed Parquet tables, splits, and EDA summary...")
    bp_clean.to_parquet(PROC / "bprna_clean.parquet", index=False)
    ar_clean.to_parquet(PROC / "archiveii_clean.parquet", index=False)
    bp_clean[["id", "cluster_id", "split", "length", "num_pairs", "has_pseudoknot"]].to_csv(
        SPLITS / "bprna_sim_splits.csv", index=False
    )
    ar_clean[["id", "family", "length", "num_pairs", "has_pseudoknot"]].to_csv(
        SPLITS / "archiveii_eval.csv", index=False
    )

    summary = {"bpRNA": bp_stats, "ArchiveII": ar_stats}
    with open(PROC / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PHASE 3 EDA SUMMARY ===")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
