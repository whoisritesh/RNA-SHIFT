#!/usr/bin/env python3
"""Phase 6: Proposed RNA-SHIFT Hybrid (Frozen Hugging Face RNA-FM + 2D Dilated ResNet)."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from multimolecule import RnaTokenizer, RnaFmModel

ROOT = Path("/data/kanaka/ritesh/RNA-SHIFT")
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import dot_bracket_to_pairs, pair_metrics, bootstrap_ci
from models.architectures import PairwiseHead, seq_to_pair_features
from models.train_dl import one_hot_seq, contact_matrix, probs_to_pairs_greedy

HF_MODEL_ID = "multimolecule/rnafm"

class RNAFMDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.ids = df["id"].tolist()
        self.seqs = df["sequence"].tolist()
        self.sss = df["secondary_structure"].tolist()
        self.families = df["family"].tolist() if "family" in df.columns else ["bpRNA"] * len(df)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        L = len(seq)
        return self.ids[idx], self.families[idx], seq, one_hot_seq(seq), contact_matrix(self.sss[idx], L), L

def make_collate(tokenizer):
    def collate(batch):
        ids, fams, seqs, xs, ys, lengths = zip(*batch)
        enc = tokenizer(list(seqs), padding=True, truncation=True, max_length=514, return_tensors="pt")
        max_len = max(lengths)
        B = len(batch)
        x_pad = torch.zeros(B, max_len, 4, dtype=torch.float32)
        y_pad = torch.zeros(B, max_len, max_len, dtype=torch.float32)
        mask = torch.zeros(B, max_len, max_len, dtype=torch.bool)
        for i, (x, y, L) in enumerate(zip(xs, ys, lengths)):
            x_pad[i, :L] = torch.from_numpy(x)
            y_pad[i, :L, :L] = torch.from_numpy(y)
            idx_i = torch.arange(L).unsqueeze(1)
            idx_j = torch.arange(L).unsqueeze(0)
            mask[i, :L, :L] = (idx_j - idx_i) >= 4
        return ids, fams, enc, x_pad, y_pad, mask, lengths
    return collate

class RNAFMHybrid(nn.Module):
    """Model 6: Pretrained RNA-FM representations + pairwise outer-concat + 2D ResNet head."""
    def __init__(self, emb_dim: int = 640, proj_dim: int = 48, hidden_2d: int = 64, n_blocks: int = 8):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(emb_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        self.head = PairwiseHead(in_ch=proj_dim * 2 + 16, hidden=hidden_2d, n_blocks=n_blocks)

    def forward(self, emb: torch.Tensor, x_oh: torch.Tensor) -> torch.Tensor:
        h = self.proj(emb)
        B, L, C = h.shape
        hi = h.unsqueeze(2).expand(B, L, L, C)
        hj = h.unsqueeze(1).expand(B, L, L, C)
        z = torch.cat([hi, hj], dim=-1).permute(0, 3, 1, 2)
        z = torch.cat([z, seq_to_pair_features(x_oh)], dim=1)
        return self.head(z)

def extract_rnafm_emb(rna_fm, enc, target_len: int, device) -> torch.Tensor:
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = rna_fm(input_ids=input_ids, attention_mask=attention_mask)
        # Strip leading [CLS] token and align to exact batch max nucleotide length
        emb = out.last_hidden_state[:, 1:1 + target_len, :]
        if emb.size(1) < target_len:
            pad = torch.zeros(emb.size(0), target_len - emb.size(1), emb.size(2), device=device, dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=1)
    return emb.float()

@torch.no_grad()
def evaluate(rna_fm, model, loader, device, thresh: float = 0.5):
    model.eval()
    rows = []
    for ids, fams, enc, x_oh, y, mask, lengths in loader:
        x_oh = x_oh.to(device)
        emb = extract_rnafm_emb(rna_fm, enc, x_oh.size(1), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(emb, x_oh)
        probs = torch.sigmoid(logits).float().cpu().numpy()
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
            fam: {"n": int(len(g)), "f1_mean": float(g["f1"].mean()), "mcc_mean": float(g["mcc"].mean())}
            for fam, g in df.groupby("family")
        }
    return summary, df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_weight", type=float, default=15.0)
    ap.add_argument("--smoke_test", action="store_true", help="Run 1-batch sanity check and exit.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "results/models/rnafm_hybrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RNA-SHIFT Phase 6] Loading {HF_MODEL_ID} on {device}...")
    tokenizer = RnaTokenizer.from_pretrained(HF_MODEL_ID)
    rna_fm = RnaFmModel.from_pretrained(HF_MODEL_ID).to(device).eval()
    for p in rna_fm.parameters():
        p.requires_grad = False
    emb_dim = int(getattr(rna_fm.config, "hidden_size", 640))
    collate = make_collate(tokenizer)
    model = RNAFMHybrid(emb_dim=emb_dim).to(device)

    if args.smoke_test:
        test_seq = "AUGGCUACGUACCGUAAGCU"
        enc = tokenizer([test_seq], padding=True, return_tensors="pt")
        x_oh = torch.from_numpy(one_hot_seq(test_seq)).unsqueeze(0).to(device)
        emb = extract_rnafm_emb(rna_fm, enc, len(test_seq), device)
        logits = model(emb, x_oh)
        print(f"[SMOKE TEST OK] emb={tuple(emb.shape)} logits={tuple(logits.shape)} device={device}")
        return

    bp = pd.read_parquet(ROOT / "data/processed/bprna_clean.parquet")
    ar = pd.read_parquet(ROOT / "data/processed/archiveii_clean.parquet")

    train_loader = DataLoader(RNAFMDataset(bp[bp["split"] == "train"]), batch_size=args.batch_size,
                              shuffle=True, num_workers=4, collate_fn=collate, pin_memory=True)
    val_loader = DataLoader(RNAFMDataset(bp[bp["split"] == "val"]), batch_size=args.batch_size,
                            shuffle=False, num_workers=4, collate_fn=collate, pin_memory=True)
    test_sim_loader = DataLoader(RNAFMDataset(bp[bp["split"] == "test_sim"]), batch_size=args.batch_size,
                                 shuffle=False, num_workers=4, collate_fn=collate, pin_memory=True)
    arch_loader = DataLoader(RNAFMDataset(ar), batch_size=args.batch_size,
                             shuffle=False, num_workers=4, collate_fn=collate, pin_memory=True)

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
        pbar = tqdm(train_loader, desc=f'Epoch {ep:02d}/{args.epochs}', unit='batch', ncols=100)
        for _, _, enc, x_oh, y, mask, _ in pbar:
            x_oh, y, mask = x_oh.to(device), y.to(device), mask.to(device)
            emb = extract_rnafm_emb(rna_fm, enc, x_oh.size(1), device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(emb, x_oh)
                loss = criterion(logits, y)[mask].mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f'{total_loss/steps:.4f}')
        sched.step()
        avg_loss = total_loss / max(1, steps)
        val_sum, _ = evaluate(rna_fm, model, val_loader, device)
        vf1 = val_sum["f1_mean"]
        dt = time.time() - t0
        print(f"  Epoch {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | val_F1={vf1:.4f} | val_MCC={val_sum['mcc_mean']:.4f} | {dt:.1f}s")
        history.append({"epoch": ep, "train_loss": avg_loss, "val_f1": vf1, "val_mcc": val_sum["mcc_mean"]})
        if vf1 > best_f1:
            best_f1 = vf1
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_sum, test_df = evaluate(rna_fm, model, test_sim_loader, device)
    arch_sum, arch_df = evaluate(rna_fm, model, arch_loader, device)
    test_df.to_csv(out_dir / "eval_test_sim.csv", index=False)
    arch_df.to_csv(out_dir / "eval_archiveii.csv", index=False)

    report = {"arch": "rnafm_hybrid", "best_val_f1": best_f1, "test_sim": test_sum, "archiveii": arch_sum}
    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== [RNAFM_HYBRID] FINAL RESULTS ===")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
