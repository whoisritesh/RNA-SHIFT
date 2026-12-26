#!/usr/bin/env python3
"""Download bpRNA-1m, ArchiveII, and inspect counts cleanly via Hugging Face."""
from pathlib import Path
from datasets import load_dataset

OUT = Path("/data/kanaka/ritesh/RNA-SHIFT/data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def save_hf_dataset(hf_id: str, subdir: str, config: str | None = None):
    target = OUT / subdir
    target.mkdir(parents=True, exist_ok=True)
    print(f"\n[DOWNLOADING] {hf_id}" + (f" ({config})" if config else ""))
    ds = load_dataset(hf_id, config) if config else load_dataset(hf_id)
    for split, d in ds.items():
        out_path = target / f"{split}.parquet"
        d.to_parquet(out_path)
        print(f"  -> {split}: {len(d)} sequences | columns={d.column_names} | saved to {out_path}")

if __name__ == "__main__":
    # 1. bpRNA-1m (all ~102k) + bpRNA-1m(90) if available
    save_hf_dataset("multimolecule/bprna", "bprna")
    # 2. ArchiveII (all 3,975 sequences across 10 RNA families)
    save_hf_dataset("multimolecule/archiveii", "archiveii")
    print("\n[DONE] Raw dataset acquisition complete.")
