# Reproduction Log

- **Current Git commit hash:** `fb5cc5fef7927496993c4daf8cb9e0fd54c71904`
- **Working tree clean:** `false`
- **Phase 3 run timestamp (UTC):** `2026-12-02T18:26:18.060584+00:00`
- **Scope:** `GTZAN single-label 10-genre classification only (Jamendo, MTAT, MidLevelVGGish excluded)`
- **Hardware:** `AMD Ryzen 5 5600H with Radeon Graphics` (12 logical cores, 23.35 GB RAM), `NVIDIA GeForce GTX 1650` (4.0 GB VRAM, CUDA `11.8`)
- **Environment:** python=3.12.3, torch=2.7.1+cu118, xgboost=3.4.1, shap=0.49.1, scikit_learn=1.9.0, librosa=0.11.0, numpy=2.5.2, pandas=3.0.5, scipy=1.17.1, matplotlib=3.11.1, seaborn=0.13.2

## Exact Commands

```powershell
# 1. Stage 1: Dataset cleaning, unified split, tabular baselines, MLP, XGBoost 3s, ROAR (seeds 42, 43, 44)
.\venv\Scripts\python.exe scripts/run_all.py --stage tabular

# 2. Stage 2 + OOF (Seed 42): Log-mel spectrogram extraction, full CNN/CRNN probs, Prob_Averaging, 3-fold OOF stacking
.\venv\Scripts\python.exe scripts/run_all.py --stage oof --seeds 42

# 3. Stage 2 + OOF (Seeds 43, 44): Remaining deep, Prob_Averaging, and OOF runs
.\venv\Scripts\python.exe scripts/run_all.py --stage oof --seeds 43 44

# 4. Pre-Phase 4 verification checks: ROAR 0% noise floor, 5-perm random ROAR baseline, Holm-corrected McNemar (m=6)
.\venv\Scripts\python.exe scripts/run_pre_phase4_checks.py

# 5. Phase 4 artifact generation (reads only from results/*.json and results/seed_*/*.csv)
.\venv\Scripts\python.exe scripts/make_tables.py
```
