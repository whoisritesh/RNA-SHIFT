# RNA-SHIFT

**Hybrid Pretrained RNA Secondary Structure Prediction & In Silico Mutation Structural Shift Pipeline**

RNA-SHIFT integrates a frozen **`multimolecule/rnafm`** (12-layer Transformer, 640-dim) foundation model with a trainable **2D Dilated ResNet** pairwise contact-map head to predict RNA secondary structures and quantify single-point mutation perturbations ($\Delta\Delta G$ vs. base-pair Jaccard distance) against **ViennaRNA (`RNAfold 2.8.0`)**.

---

## Benchmark Results

All 5 models evaluated on held-out **`bpRNA test_sim`** and cross-family **`ArchiveII`** datasets:

| Model | `test_sim` F1 | `test_sim` MCC | `ArchiveII` F1 | `ArchiveII` MCC | `ArchiveII` Prec | `ArchiveII` Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RNAFM_Hybrid`** | **0.7875** | **0.7907** | **0.7441** | **0.7476** | **0.7324** | **0.7732** |
| `2D_CNN` | 0.7546 | 0.7607 | 0.7164 | 0.7202 | 0.7137 | 0.7382 |
| `Transformer` | 0.7320 | 0.7380 | 0.6943 | 0.6962 | 0.6717 | 0.7284 |
| `BiLSTM` | 0.7313 | 0.7370 | 0.6941 | 0.6970 | 0.6961 | 0.7076 |
| `RNAfold_2.8.0` | 0.5697 | 0.5751 | 0.5793 | 0.5794 | 0.5527 | 0.6131 |

### Per-Family `ArchiveII` Breakdown

| Family | n | `RNAfold` F1 | `2D_CNN` F1 | **`RNAFM_Hybrid` F1** | Gain vs `2D_CNN` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tmRNA` | 404 | 0.4184 | 0.5193 | **0.5967** | **+0.0774** |
| `16S_rRNA` | 67 | 0.5341 | 0.5171 | **0.5936** | **+0.0766** |
| `23S_rRNA` | 15 | **0.6938** | 0.4086 | 0.4838 | **+0.0752** |
| `5S_rRNA` | 1,147 | 0.6083 | 0.7969 | **0.8347** | **+0.0378** |
| `group_I_intron` | 71 | **0.5401** | 0.4022 | 0.4355 | **+0.0333** |
| `tRNA` | 492 | 0.6811 | 0.9225 | **0.9425** | **+0.0200** |
| `RNaseP` | 429 | 0.5268 | 0.7350 | **0.7478** | **+0.0128** |
| `SRP` | 694 | 0.5970 | **0.6217** | 0.6155 | −0.0062 |
| `telomerase` | 35 | **0.4649** | 0.2542 | 0.2187 | −0.0355 |

---

## Quick Start

### 1. Environment
```bash
micromamba activate .venv
pip install --progress-bar on multimolecule tqdm
pip install --upgrade torchvision
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


# Run on a custom RNA sequence (<= 510 nt; mut_pos is 0-based)
python3 src/evaluation/predict_and_report.py \
  --input_id my_sample \
  --sequence "GGGCCUUCGGGCCUUCGGCCCGAAGGC" \
  --mut_pos 4

# Run default Known + Unknown suite
python3 src/evaluation/predict_and_report.py

# Run cross-species & all-family verification suite
python3 src/evaluation/cross_species_test.py




RNA-SHIFT/
├── README.md                                 # Project overview, benchmark tables, quick start
├── RNA_SHIFT_COMPLETE_GUIDE.txt              # Full step-by-step documentation with code & outputs
├── .gitignore                                # Excludes heavy *.pt checkpoints, raw data & logs
├── src/
│   ├── models/
│   │   ├── train_dl.py                       # One-hot encoding, greedy decoder & scratch DL models
│   │   └── train_hybrid_rnafm.py             # Phase 6: Frozen RNA-FM + 2D Dilated ResNet trainer
│   ├── mutation/
│   │   └── analyze_mutations.py              # Phase 7: 270-mutation ΔΔG vs. Jaccard stress test
│   └── evaluation/
│       ├── metrics.py                        # Dot-bracket parser, F1, MCC, Precision, Recall
│       ├── compile_benchmark.py              # Phase 8: Compiles 5-model comparison CSV/JSON
│       ├── predict_and_report.py             # Single/batch inference + publication HTML generator
│       └── cross_species_test.py             # Multi-kingdom & all-9-family verification suite
├── results/
│   ├── benchmarks/
│   │   ├── final_model_comparison.csv        # Overall 5-model test_sim & ArchiveII table
│   │   └── per_family_comparison.csv         # Per-family ArchiveII breakdown
│   ├── baselines/
│   │   └── rnafold_summary.json              # ViennaRNA 2.8.0 baseline metrics
│   ├── models/
│   │   ├── cnn/eval_summary.json             # 2D_CNN metrics
│   │   └── rnafm_hybrid/
│   │       ├── eval_summary.json             # RNAFM_Hybrid metrics
│   │       └── best_model.pt                 # (gitignored) Trained PyTorch checkpoint
│   └── reports/
│       ├── index.html                        # Master dashboard linking all 18 sample reports
│       ├── reports_summary.json              # Structured JSON metadata for all generated reports
│       ├── known_*.html                      # Known ArchiveII samples (tRNA, 5S_rRNA, RNaseP)
│       ├── species_*.html                    # Cross-species tests (all 9 ArchiveII families)
│       ├── viral_stemloop_SARS_like.html     # Unknown viral motif report
│       ├── fungal_hairpin_Moryzae_like.html  # Unknown fungal motif report
│       ├── plant_miRNA_precursor_like.html   # Unknown plant pre-miRNA motif report
│       └── unknown_*.html                    # Synthetic stem-loop, multiloop & riboswitch reports
├── data/                                     # (gitignored) Processed parquet datasets
└── logs/                                     # (gitignored) Training logs (phase6_rnafm_fixed.log)
