#!/usr/bin/env python3
"""Phase 5: Unified PyTorch trainer & evaluator for RNA-SHIFT (cnn | bilstm | transformer)."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import dot_bracket_to_pairs, pair_metrics, bootstrap_ci
from models.architectures import build_model

NT_MAP = {"A": 0, "U": 1, "G": 2, "C": 3}

def one_hot_seq(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), 4), dtype=np.float32)
    for i, ch in enumerate(seq):
        if ch in NT_MAP:
            arr[i, NT_MAP[ch]] = 1.0
    return arr

def contact_matrix(ss: str, length: int) -> np.ndarray:
    mat = np.zeros((length, length), dtype=np.float32)
    for i, j in dot_bracket_to_pairs(ss):
        if i < length and j < length:
            mat[i, j] = 1.0
            mat[j, i] = 1.0
    return mat

class RNADataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.ids = df["id"].tolist()
        self.seqs = df["sequence"].tolist()
        self.sss = df["secondary_structure"].tolist()
        self.families = df["family"].tolist() if "family" in df.columns else ["bpRNA"] * len(df)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq = self.seqs[idx]
        L = len(seq)
        return self.ids[idx], self.families[idx], one_hot_seq(seq), contact_matrix(self.sss[idx], L), L

def collate_pad(batch):
    ids, fams, xs, ys, lengths = zip(*batch)
    max_len = max(lengths)
    B = len(batch)
    x_pad = torch.zeros(B, max_len, 4, dtype=torch.float32)
    y_pad = torch.zeros(B, max_len, max_len, dtype=torch.float32)
    mask = torch.zeros(B, max_len, max_len, dtype=torch.bool)
    pad_1d = torch.ones(B, max_len, dtype=torch.bool)
    for i, (x, y, L) in enumerate(zip(xs, ys, lengths)):
        x_pad[i, :L] = torch.from_numpy(x)
        y_pad[i, :L, :L] = torch.from_numpy(y)
        # Valid upper triangle with minimum hairpin loop |i-j| >= 4
        idx_i = torch.arange(L).unsqueeze(1)
        idx_j = torch.arange(L).unsqueeze(0)
        valid = (idx_j - idx_i) >= 4
        mask[i, :L, :L] = valid
        pad_1d[i, :L] = False
    return ids, fams, x_pad, y_pad, mask, pad_1d, lengths

def probs_to_pairs_greedy(prob_mat: np.ndarray, length: int, thresh: float = 0.5) -> set[tuple[int, int]]:
    """Convert symmetric probability matrix to valid non-overlapping pairs (max 1 partner per base)."""
    candidates = []
    for i in range(length):
        for j in range(i + 4, length):
            p = prob_mat[i, j]
            if p >= thresh:
                candidates.append((p, i, j))
    candidates.sort(reverse=True)
    used = set()
    pairs = set()
    for _, i, j in candidates:
        if i not in used and j not in used:
            used.add(i)
            used.add(j)
            pairs.add((i, j))
    return pairs

@torch.no_grad()
def evaluate(model, loader, device, arch: str, thresh: float = 0.5) -> tuple[dict, pd.DataFrame]:
    model.eval()
    rows = []
    for ids, fams, x, y, mask, pad_1d, lengths in loader:
        x = x.to(device)
        pad_1d = pad_1d.to(device)
        logits = model(x, key_padding_mask=pad_1d) if arch == "transformer" else model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        y_np = y.numpy()
        for b, L in enumerate(lengths):
            true_pairs = set(zip(*np.where(np.triu(y_np[b, :L, :L], k=1) > 0.5)))
            pred_pairs = probs_to_pairs_greedy(probs[b, :L, :L], L, thresh=thresh)
            m = pair_metrics(true_pairs, pred_pairs, L)
            rows.append({"id": ids[b], "family": fams[b], "length": L, **m})
    df = pd.DataFrame(rows)
    summary = {
        "n": int(len(df)),
        "f1_mean": float(df["f1"].mean()),
        "f1_ci95": bootstrap_ci(df["f1"].to_numpy()),
        "mcc_mean": float(df["mcc"].mean()),
        "mcc_ci95": bootstrap_ci(df["mcc"].to_numpy()),
        "precision_mean": float(df["precision"].mean()),
        "recall_mean": float(df["recall"].mean()),
    }
    if df["family"].nunique() > 1:
        summary["per_family"] = {
            fam: {
                "n": int(len(g)),
                "f1_mean": float(g["f1"].mean()),
                "mcc_mean": float(g["mcc"].mean()),
            }
            for fam, g in df.groupby("family")
        }
    return summary, df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["cnn", "bilstm", "transformer"], required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_weight", type=float, default=15.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "results/models" / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RNA-SHIFT Phase 5] Training {args.arch} on {device} | epochs={args.epochs} bs={args.batch_size} lr={args.lr}")

    bp = pd.read_parquet(ROOT / "data/processed/bprna_clean.parquet")
    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")

    train_loader = DataLoader(RNADataset(bp[bp["split"] == "train"]), batch_size=args.batch_size,
                              shuffle=True, num_workers=4, collate_fn=collate_pad, pin_memory=True)
    val_loader = DataLoader(RNADataset(bp[bp["split"] == "val"]), batch_size=args.batch_size,
                            shuffle=False, num_workers=4, collate_fn=collate_pad, pin_memory=True)
    test_sim_loader = DataLoader(RNADataset(bp[bp["split"] == "test_sim"]), batch_size=args.batch_size,
                                 shuffle=False, num_workers=4, collate_fn=collate_pad, pin_memory=True)
    arch_loader = DataLoader(RNADataset(ar), batch_size=args.batch_size,
                             shuffle=False, num_workers=4, collate_fn=collate_pad, pin_memory=True)

    model = build_model(args.arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device), reduction="none")
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, steps = 0.0, 0
        for _, _, x, y, mask, pad_1d, _ in train_loader:
            x, y, mask, pad_1d = x.to(device), y.to(device), mask.to(device), pad_1d.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, key_padding_mask=pad_1d) if args.arch == "transformer" else model(x)
                loss_mat = criterion(logits, y)
                loss = loss_mat[mask].mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
            steps += 1
        sched.step()
        avg_loss = total_loss / max(1, steps)

        val_sum, _ = evaluate(model, val_loader, device, args.arch, thresh=0.5)
        vf1 = val_sum["f1_mean"]
        dt = time.time() - t0
        print(f"  Epoch {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | val_F1={vf1:.4f} | val_MCC={val_sum['mcc_mean']:.4f} | {dt:.1f}s")
        history.append({"epoch": ep, "train_loss": avg_loss, "val_f1": vf1, "val_mcc": val_sum["mcc_mean"]})
        if vf1 > best_f1:
            best_f1 = vf1
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # Final evaluation on best checkpoint
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_sum, test_df = evaluate(model, test_sim_loader, device, args.arch)
    arch_sum, arch_df = evaluate(model, arch_loader, device, args.arch)
    test_df.to_csv(out_dir / "eval_test_sim.csv", index=False)
    arch_df.to_csv(out_dir / "eval_archiveii.csv", index=False)

    report = {
        "arch": args.arch,
        "best_val_f1": best_f1,
        "test_sim": test_sum,
        "archiveii": arch_sum,
    }
    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== [{args.arch.upper()}] FINAL RESULTS ===")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
