# Track-Level Ensembling of Spectro-Temporal and Tabular Classifiers for GTZAN Music Genre Recognition with ROAR Attribution Analysis

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.7 (CUDA)](https://img.shields.io/badge/PyTorch-2.7_(CUDA)-ee4c2c.svg)](https://pytorch.org/)
[![XGBoost 3.4](https://img.shields.io/badge/XGBoost-3.4-green.svg)](https://xgboost.readthedocs.io/)
[![XAI - SHAP](https://img.shields.io/badge/XAI-SHAP-orange.svg)](https://shap.readthedocs.io/)
[![Evaluation - ROAR](https://img.shields.io/badge/Evaluation-ROAR%20Faithfulness-purple.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible benchmarking and IEEE conference paper pipeline for single-label **GTZAN music genre classification**, combining segment-aggregated tabular trees (`XGBoost 3s`), 2D spectrogram neural networks (`CNN` and attention-equipped `CRNN`), **3-fold out-of-fold (OOF) stacking**, **unweighted probability averaging**, and **Remove-And-Retrain (ROAR)** attribution analysis scoped to the tabular `XGBoost 30s` model.

---

## Key Highlights

- **Deduplicated GTZAN Corpus & Unified Track-Level Split (`984` Tracks):** Starting from `999` audio files on disk and `1,000` 30s CSV metadata rows, removes `jazz.00054.wav` (missing from the audio folder), `13` within-genre exact MD5 duplicates, and both tracks of the cross-genre duplicate pair (`metal.00058.wav` / `rock.00016.wav`). All `13` models share one stratified `70/15/15` track-level split (`seed=42`: `688` train / `148` val / `148` test; `6,870` / `1,480` / `1,480` 3s segments) with `0` track-ID or MD5 overlap across splits.
- **3-Fold OOF Stacking vs. Unweighted Probability Averaging (`3` Seeds: `42, 43, 44`):**
  - `Base Stacking (3-fold OOF)` (fit strictly inside the `688` training tracks with `15%` inner-val holdouts for fold early stopping): **`91.67% ± 0.78%`** accuracy (macro-F1 **`91.56%`**, cluster 95% CI `[87.6, 95.5]%`).
  - `Prob. Averaging` (zero fitted meta-parameters averaging `XGBoost 3s`, `CNN`, and `CRNN`): **`90.54% ± 0.68%`** (macro-F1 **`90.64%`**), with **no statistically significant difference** against either OOF or validation-fit stacking after Holm--Bonferroni correction ($p_{\text{Holm}} = 1.0000$ in all seeds, $m=6$).
  - Appending `7` **hand-crafted acoustic ratio features** (`Augmented Stacking (3-fold OOF)`: **`91.67% ± 0.39%`**) yields no statistically significant difference ($p_{\text{Holm}} = 1.0000$).
- **Holm-Corrected McNemar Testing ($m = 6$ Pre-Specified Pairs):** `Base Stacking (3-fold OOF)` significantly outperforms `XGBoost 3s` in all `3` seeds ($p_{\text{Holm}} \le 0.0074$), `CRNN` in `2` of `3` seeds ($p_{\text{Holm}} = 0.0026$ and $0.0031$; raw $p = 0.0129$, $p_{\text{Holm}} = 0.0518$ in seed `43`), and `CNN` in `1` of `3` seeds (seed `43`: $p_{\text{Holm}} = 0.0360$).
- **Audited ROAR Attribution Analysis (Tabular `XGBoost 30s` Only):** Train-set SHAP ordering degrades test accuracy from `65.54%` (`0%`) to `54.05%` (`50%` deletion) vs. `67.84%` to `64.10%` for `15` random permutation runs (`5` permutations $\times$ `3` seeds). A `5`-seed fixed-order check at `0%` deletion yields exact zero variance (`66.89%`, SD `0.00%`), attributing the `0%` gap to column-order tie-breaking sensitivity in XGBoost `hist` tree construction.

---

## Verified Benchmark Results (GTZAN Cleaned, `n = 148` Test Tracks)

| Model | Acc (Mean ± SD) | Macro-F1 (Mean ± SD) | Cluster 95% CI | Seed 42 | Seed 43 | Seed 44 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 10.14 ± 0.00% | 1.84 ± 0.00% | [5.4, 15.5]% | 10.14% | 10.14% | 10.14% |
| Logistic Regression (57f) | 69.59 ± 0.00% | 68.44 ± 0.00% | [62.2, 77.0]% | 69.59% | 69.59% | 69.59% |
| Random Forest (57f) | 68.92 ± 1.79% | 69.03 ± 1.74% | [62.4, 75.5]% | 68.24% | 67.57% | 70.95% |
| XGBoost 30s (57f) | 66.89 ± 0.00% | 66.74 ± 0.00% | [59.5, 74.3]% | 66.89% | 66.89% | 66.89% |
| Acoustic-Ratio MLP (64f) | 75.00 ± 3.10% | 75.02 ± 2.96% | [69.1, 80.9]% | 77.70% | 71.62% | 75.68% |
| XGBoost 3s (seg. agg.) | 80.86 ± 0.39% | 81.29 ± 0.39% | [74.3, 87.2]% | 80.41% | 81.08% | 81.08% |
| CRNN + Attn (log-mel 3s) | 83.11 ± 1.35% | 83.18 ± 1.29% | [77.5, 88.3]% | 83.11% | 84.46% | 81.76% |
| CNN (log-mel 3s) | 85.59 ± 3.05% | 85.69 ± 3.05% | [80.4, 90.3]% | 85.81% | 82.43% | 88.51% |
| Prob. Averaging (0 meta) | 90.54 ± 0.68% | 90.64 ± 0.62% | [85.8, 94.8]% | 91.22% | 90.54% | 89.86% |
| Base Stacking (val-fit) | 90.99 ± 0.39% | 91.01 ± 0.35% | [86.5, 95.0]% | 91.22% | 91.22% | 90.54% |
| Augmented Stacking (val-fit) | 90.54 ± 1.79% | 90.60 ± 1.78% | [85.8, 94.4]% | 88.51% | 91.22% | 91.89% |
| **Base Stacking (3-fold OOF)** | **91.67 ± 0.78%** | **91.56 ± 0.80%** | **[87.6, 95.5]%** | **92.57%** | **91.22%** | **91.22%** |
| Augmented Stacking (3-fold OOF) | 91.67 ± 0.39% | 91.56 ± 0.45% | [87.2, 95.5]% | 91.89% | 91.22% | 91.89% |

*All numbers above are read directly from [`results/summary.json`](results/summary.json) and [`results/mcnemar_or_bootstrap.json`](results/mcnemar_or_bootstrap.json).*

---

## Repository Structure

```text
music classification/
├── scripts/
│   ├── run_all.py                     # Unified reproducible pipeline (--stage tabular / deep / oof)
│   ├── run_pre_phase4_checks.py       # ROAR 0% noise-floor, 5-perm random baseline & Holm McNemar (m=6)
│   └── make_tables.py                 # Generates numbers.tex, 5 IEEEtran tables, 3 vector PDFs, REPRODUCE.md
├── ieee_conference_paper_latex.txt    # IEEEtran LaTeX manuscript draft (macros & tables from results/)
├── audit.md                           # Line-by-line pre-submission data, claim, and source audit
├── results/                           # Verified outputs, figures, LaTeX tables, and logs
│   ├── summary.json                   # 3-seed mean/std and ROAR aggregates
│   ├── mcnemar_or_bootstrap.json      # Cluster + per-seed 95% CIs and all-pair McNemar tests
│   ├── mcnemar_holm.json              # Holm-corrected (m=6) pre-specified comparisons
│   ├── roar_noise_floor.json          # 0% same-order check & 15-run random ROAR baseline
│   ├── dataset_cleaning.json          # Deduplication manifest (999 -> 984 tracks)
│   ├── split.json                     # Unified stratified track-level split (688 / 148 / 148)
│   ├── config.json / hardware.json / params.json
│   ├── numbers.tex                    # 497 auto-generated LaTeX \newcommand macros
│   ├── table_*.tex                    # Auto-generated IEEEtran booktabs tables
│   ├── fig_*.pdf                      # Single-column vector PDF figures (Fig. 1-3)
│   ├── FIGURES.md / REPRODUCE.md      # Figure index and exact reproduction log
│   └── seed_{42,43,44}/               # Per-seed metrics, CSV logs, confusion matrices (binaries gitignored)
├── docs/                              # Reference IEEE Access 2025 PDF (Lyberatos et al.)
├── src/                               # Legacy ROAR SHAP patcher & feature helper utilities
├── tests/                             # Unit & pipeline artifact integrity tests
├── legacy/                            # Archived pre-audit notebook, draft, and early figures
│   ├── figures/                       # Legacy Jamendo, MagnaTagATune & 999-track figures
│   ├── music_classification_fixed.ipynb
│   ├── PROJECT_PROGRESS_AND_MILESTONES.md
│   ├── manuscript_draft.md
│   └── append_to_notebook.py
├── pyproject.toml                     # Project packaging metadata
└── requirements.txt                   # Python dependencies
```

---

## Reproducing Results

### 1. Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Audited Pipeline & Generate Paper Artifacts

```powershell
# 1. Stage 1: Cleaning, split, tabular baselines, MLP, XGBoost 3s, ROAR (seeds 42, 43, 44)
.\venv\Scripts\python.exe scripts/run_all.py --stage tabular

# 2. Stage 2 + OOF (Seed 42): Log-mel spectrograms, full CNN/CRNN, Prob_Averaging, 3-fold OOF stacking
.\venv\Scripts\python.exe scripts/run_all.py --stage oof --seeds 42

# 3. Stage 2 + OOF (Seeds 43, 44): Remaining deep, Prob_Averaging, and 3-fold OOF runs
.\venv\Scripts\python.exe scripts/run_all.py --stage oof --seeds 43 44

# 4. Verification checks: ROAR 0% noise floor, 5-perm/seed random baseline, Holm McNemar (m=6)
.\venv\Scripts\python.exe scripts/run_pre_phase4_checks.py

# 5. Generate LaTeX macros, booktabs tables, single-column vector PDF figures, and REPRODUCE.md
.\venv\Scripts\python.exe scripts/make_tables.py
```

---

## Verified Base References

The bibliography below reflects verified citations from [`docs/reference_paper.pdf`](docs/reference_paper.pdf):

```bibtex
@article{lyberatos2025challenges,
  title={Challenges and Perspectives in Interpretable Music Auto-Tagging Using Perceptual Features},
  author={Lyberatos, Vassilis and Kantarelis, Spyridon and Dervakos, Edmund and Stamou, Giorgos},
  journal={IEEE Access},
  volume={13},
  pages={60720--60732},
  year={2025},
  doi={10.1109/ACCESS.2025.3555741}
}

@article{tzanetakis2002musical,
  title={Musical genre classification of audio signals},
  author={Tzanetakis, George and Cook, Perry},
  journal={IEEE Transactions on Speech and Audio Processing},
  volume={10},
  number={5},
  pages={293--302},
  year={2002}
}

@inproceedings{chen2016xgboost,
  title={{XGBoost}: A scalable tree boosting system},
  author={Chen, Tianqi and Guestrin, Carlos},
  booktitle={Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining},
  pages={785--794},
  year={2016}
}

@inproceedings{lundberg2017unified,
  title={A unified approach to interpreting model predictions},
  author={Lundberg, Scott M. and Lee, Su-In},
  booktitle={Proc. Advances in Neural Information Processing Systems (NeurIPS)},
  volume={30},
  pages={1--11},
  year={2017}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
