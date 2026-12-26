#!/usr/bin/env python3
"""Shared exact base-pair metrics and bootstrap CI helpers for RNA-SHIFT."""
import numpy as np

BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}
CLOSE_TO_OPEN = {v: k for k, v in BRACKET_PAIRS.items()}

def dot_bracket_to_pairs(ss: str) -> set[tuple[int, int]]:
    """Convert dot-bracket string (including pseudoknot brackets) to upper-triangle (i, j) pairs."""
    stacks = {o: [] for o in BRACKET_PAIRS}
    pairs = set()
    for i, ch in enumerate(ss):
        if ch in BRACKET_PAIRS:
            stacks[ch].append(i)
        elif ch in CLOSE_TO_OPEN:
            o = CLOSE_TO_OPEN[ch]
            if stacks[o]:
                j = stacks[o].pop()
                pairs.add((min(i, j), max(i, j)))
    return pairs

def pair_metrics(true_pairs: set[tuple[int, int]], pred_pairs: set[tuple[int, int]], length: int) -> dict:
    """Compute base-pair TP, FP, FN, TN, Precision, Recall, F1, MCC, Sensitivity, Specificity."""
    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)
    total_upper = length * (length - 1) // 2
    tn = max(0, total_upper - tp - fp - fn)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec, "sensitivity": rec,
        "specificity": spec, "f1": f1, "mcc": mcc,
    }

def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
