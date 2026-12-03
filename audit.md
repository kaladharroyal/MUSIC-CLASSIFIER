# Phase 6 Pre-Submission Data & Claim Audit (`audit.md`)

Audited manuscript: [ieee_conference_paper_latex.txt](ieee_conference_paper_latex.txt)  
Generated tables & macros: [results/numbers.tex](results/numbers.tex), [results/table_dataset.tex](results/table_dataset.tex), [results/table_hyperparams.tex](results/table_hyperparams.tex), [results/table_results.tex](results/table_results.tex), [results/table_mcnemar.tex](results/table_mcnemar.tex), [results/table_per_class.tex](results/table_per_class.tex)  
Generated figures & logs: [results/fig_confusion_matrix_base_stacking.pdf](results/fig_confusion_matrix_base_stacking.pdf), [results/fig_curves_cnn_crnn.pdf](results/fig_curves_cnn_crnn.pdf), [results/fig_roar_curves.pdf](results/fig_roar_curves.pdf), [results/FIGURES.md](results/FIGURES.md), [results/REPRODUCE.md](results/REPRODUCE.md)

---

## 1. Structural & Rule Compliance Checks

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Title & keywords free of `"perceptual"`, `"auto-tagging"`, `"augmented"`, `"leakage-free"` | **YES** | Lines 35, 76 |
| `"perceptual"` absent throughout entire draft & `results/` | **YES** | Grep check (`'perceptual' in doc.lower() == False`) |
| 7 ratio features named `"hand-crafted acoustic ratio features"` | **YES** | Lines 63, 67, 138, 260, 293; [results/config.json](results/config.json) |
| Every quantitative number in prose uses `\input{results/numbers.tex}` or `\input{results/table_*.tex}` | **YES** | All 497 macros in `results/numbers.tex` verified unique & defined; `undef macros: []` |
| Every sentence containing a number has a `% SOURCE:` comment | **YES** | Verified on all numeric sentences across Abstract, Intro, Methodology, Experimental Setup, Results, Discussion, Limitations, Conclusion |
| ROAR scoped strictly to tabular `XGBoost-30s` and `0%` gap called `"consistent with column-order sensitivity"` | **YES** | Lines 69, 167, 243, 264, 295 |
| No ranking among `LR / RF / XGBoost-30s` or `CNN / CRNN` | **YES** | Reported neutrally without ranking or untested significance claims (Lines 203, 262) |
| Related Work & Introduction structured only with `[CITATION NEEDED]` | **YES** | Lines 82--121; zero unverified references cited |
| `Prob_Averaging` & `3-fold OOF` stacking computed across all 3 seeds without val/test OOF leakage | **YES** | [results/summary.json](results/summary.json), [results/mcnemar_holm.json](results/mcnemar_holm.json), [run_all.py](scripts/run_all.py#L1335-L1635) |
| Remaining methodological limitations disclosed transparently | **YES** | Lines 271--283 (6 scoped items) |

---

## 2. Audit of Every Number in the Draft

| Draft Macro / Location | Rendered Value | Source File & Key / Line | Verified |
| :--- | :--- | :--- | :--- |
| `\numRawAudioFiles`, `\numRawCsvRows`, `\numRemovedFromCsv`, `\numCleanTracks`, `\numGenres` | `999`, `1,000`, `16`, `984`, `10` | [results/dataset_cleaning.json](results/dataset_cleaning.json) | **YES** |
| `\numCorruptMissing`, `\numWithinGenreDup`, `\numCrossGenreDup` | `1` (`jazz.00054.wav`), `13`, `2` (`metal.00058.wav`, `rock.00016.wav`) | [results/dataset_cleaning.json](results/dataset_cleaning.json) (`removed_tracks`) | **YES** |
| `\splitTrainPct`, `\splitValPct`, `\splitTestPct`, `\splitSeed` | `70`, `15`, `15`, `42` | [results/split.json](results/split.json) (`ratios`, `split_seed`) | **YES** |
| `\numTrainTracks`, `\numValTracks`, `\numTestTracks` | `688`, `148`, `148` | [results/split.json](results/split.json) (`track_counts`) | **YES** |
| `\numTrainSegs`, `\numValSegs`, `\numTestSegs`, `\numTotalSegs` | `6,870`, `1,480`, `1,480`, `9,830` | [results/split.json](results/split.json) (`segment_3s_counts`) | **YES** |
| `\numSummedConfMatTracks` (L217, L227) | `444` (`3 * 148`) | [results/seed_42/confusion_matrix_Base_Stacking_OOF.csv](results/seed_42/confusion_matrix_Base_Stacking_OOF.csv) (+ `seed_43`, `seed_44`) | **YES** |
| `\numSeeds`, `\seedFirst`, `\seedSecond`, `\seedThird` | `3`; `42`, `43`, `44` | [results/config.json](results/config.json), [results/summary.json](results/summary.json) | **YES** |
| `\numBaseTabFeatures`, `\numRatioFeatures`, `\numMlpFeatures` | `57`, `7`, `64` | [results/config.json](results/config.json) (`features`) | **YES** |
| `\specSegSec`, `\segsPerTrack`, `\specSampleRate`, `\specNmels`, `\specNfft`, `\specHopLength` | `3`, `10`, `22,050`, `128`, `2048`, `512` | [results/config.json](results/config.json), [results/split.json](results/split.json) | **YES** |
| `\augPitchNeg`, `\augPitchPos`, `\augStretchLow`, `\augStretchHigh`, `\specFreqMaskMax`, `\specTimeMaskMax` | `-2`, `2`, `0.9`, `1.1`, `15`, `15` | [results/config.json](results/config.json) (`augmentation_train_only`) | **YES** |
| `\paramsMLP`, `\paramsCNN`, `\paramsCRNN` | `59,338`, `308,938`, `1,301,194` | [results/params.json](results/params.json) | **YES** |
| `\stackBaseInputs`, `\stackAugInputs`, `\oofFolds`, `\oofInnerValPct` | `30`, `37`, `3`, `15` | [results/config.json](results/config.json); [run_all.py](scripts/run_all.py#L1471-L1480) | **YES** |
| `\xgbThirtyTrees`, `\xgbThirtyDepth`, `\xgbThirtyLR`, `\xgbThreeSearchIter`, `\xgbThreeSearchCV`, `\xgbThreeEarlyStop` | `100`, `4`, `0.05`, `10`, `3`, `20` | [results/config.json](results/config.json); [run_all.py](scripts/run_all.py#L884-L898) | **YES** |
| `\maxEpochsDeep`, `\earlyStopPatienceDeep`, `\hwCpuCores`, `\hwRamGB`, `\hwVramGB`, `\hwCudaVer` | `50`, `15`; `12`, `23.35`, `4.0`, `11.8` | [results/config.json](results/config.json), [results/hardware.json](results/hardware.json) | **YES** |
| `\numBootstrapResamples`, `\ciLevel`, `\numHolmComparisons`, `\alphaSig`, `\numModels` | `2000`, `95`, `6`, `0.05`, `13` | [results/mcnemar_or_bootstrap.json](results/mcnemar_or_bootstrap.json), [results/mcnemar_holm.json](results/mcnemar_holm.json), [results/summary.json](results/summary.json) | **YES** |
| `\accBaseStackOOFMean`, `\accBaseStackOOFStd`, `\fOneBaseStackOOFMean`, `\ciBaseStackOOFLow`, `\ciBaseStackOOFHigh` | `91.67`, `0.78`, `91.56`, `87.61`, `95.50` | [results/summary.json](results/summary.json), [results/mcnemar_or_bootstrap.json](results/mcnemar_or_bootstrap.json) | **YES** |
| `\accAugStackOOFMean`, `\accAugStackOOFStd`, `\accProbAvgMean`, `\accProbAvgStd` | `91.67`/`0.39`, `90.54`/`0.68` | [results/summary.json](results/summary.json) (`models.Augmented_Stacking_OOF`, `models.Prob_Averaging`) | **YES** |
| `\accProbAvgFortyTwo`--`FortyFour` (L201) | `91.22`, `90.54`, `89.86` | [results/summary.json](results/summary.json) (`models.Prob_Averaging.per_seed`) | **YES** |
| `\accBaseStackMean`, `\accBaseStackStd`, `\accAugStackMean`, `\accAugStackStd` | `90.99`/`0.39`, `90.54`/`1.79` | [results/summary.json](results/summary.json) (`models.Base_Stacking`, `Augmented_Stacking`) | **YES** |
| `\accCNNMean`/`Std`, `\accCRNNMean`/`Std`, `\accXGBThreeMean`/`Std` | `85.59`/`3.05`, `83.11`/`1.35`, `80.86`/`0.39` | [results/summary.json](results/summary.json) | **YES** |
| `\accMLPMean`/`Std`, `\accLRMean`, `\accRFMean`/`Std`, `\accXGBThirtyMean`, `\accMajMean` | `75.00`/`3.10`, `69.59`, `68.92`/`1.79`, `66.89`, `10.14` | [results/summary.json](results/summary.json) | **YES** |
| `\pHolmOOFBaseVsXGBThreeFortyTwo`--`FortyFour` (L209) | `7.27e-4`, `0.0016`, `0.0074` | [results/mcnemar_holm.json](results/mcnemar_holm.json) (`check_4_prespecified_mcnemar_holm_oof`) | **YES** |
| `\pHolmOOFBaseVsCRNNFortyTwo`--`FortyFour`, `\pRawOOFBaseVsCRNNFortyThree` (L209) | `0.0026`, `0.0518` (raw `0.0129`), `0.0031` | [results/mcnemar_holm.json](results/mcnemar_holm.json) | **YES** |
| `\pHolmOOFBaseVsCNNFortyTwo`--`FortyFour`, `\pRawOOFBaseVsCNNFortyTwo` (L211) | `0.1656` (raw `0.0414`), `0.0360`, `1.0000` | [results/mcnemar_holm.json](results/mcnemar_holm.json) | **YES** |
| `\pHolmOOFBaseVsProbAvgFortyTwo`--`FortyFour`, `\pHolmBaseVsProbAvgFortyTwo`--`FortyFour`, `\pHolmOOFAugVsBaseFortyTwo`--`FortyFour` (L211, L258) | All `1.0000` | [results/mcnemar_holm.json](results/mcnemar_holm.json) | **YES** |
| `\bestValAccCNNFortyTwo`--`FortyFour`, `\bestValAccCRNNFortyTwo`--`FortyFour`, `\epochsMLPFortyTwo`--`FortyFour` (L219) | CNN: `82.50`/`82.09`/`84.39`; CRNN: `83.11`/`82.36`/`84.26`; MLP epochs: `50`/`47`/`49` | `results/seed_*/training_log_*.csv` | **YES** |
| `\roarZeroPct`, `\roarFiftyPct`, `\roarHundredPct`, `\roarShapZeroMean`, `\roarShapFiftyMean`, `\roarShapHundredMean` | `0`, `50`, `100`, `65.54`, `54.05`, `10.14` | [results/roar_noise_floor.json](results/roar_noise_floor.json) | **YES** |
| `\roarRandPermsPerSeed`, `\roarRandTotalRuns`, `\roarRandZeroMean`/`Min`/`Max`, `\roarRandFiftyMean`, `\roarNoiseSeeds`, `\roarNoiseMean`/`Min`/`Max`/`Std`, `\roarShapOrderZeroMean` | `5`, `15`, `67.84`/`66.89`/`68.92`, `64.10`, `5`, `66.89`/`66.89`/`66.89`/`0.00`, `65.54` | [results/roar_noise_floor.json](results/roar_noise_floor.json) | **YES** |

---

## 3. Audit of Dataset Facts, Methods, & Claims

| Draft Location | Statement / Claim | Direct Source | Verified |
| :--- | :--- | :--- | :--- |
| L130--132 | `jazz.00054.wav` missing from audio folder; `13` within-genre & `2` cross-genre MD5 duplicates removed (`984` tracks); unified `70/15/15` split (`seed=42`) with `0` track/MD5 overlap. | [results/dataset_cleaning.json](results/dataset_cleaning.json), [results/split.json](results/split.json) | **YES** |
| L156--163 | `Prob. Averaging` uses 0 fitted meta-parameters; `Base/Augmented Stacking (OOF)` trained strictly on `3`-fold OOF predictions over the `688` training tracks (inner `15%` holdouts for fold early stopping; 0 val/test exposure); validation-fit stacking shown separately for protocol comparison. | [run_all.py](scripts/run_all.py#L1335-L1635), [results/config.json](results/config.json) | **YES** |
| L65, L209--211, L291 | `Base Stacking (OOF)` significantly outperforms `XGBoost-3s` in all `3` seeds (`p_Holm <= 0.0074`), `CRNN` in `2` of `3` seeds (`p_Holm = 0.0026, 0.0518, 0.0031`; raw `p < 0.05` in all `3`), and `CNN` in `1` of `3` seeds (`p_Holm = 0.0360` in seed `43`). Validation-fit `Base Stacking` beats `CRNN` & `XGBoost-3s` in all `3` seeds and `CNN` in `1` of `3` seeds. | [results/mcnemar_holm.json](results/mcnemar_holm.json) | **YES** |
| L67, L211, L258--260, L291--293 | Neither OOF nor validation-fit stacking significantly differs from unweighted `Prob. Averaging` (`p_Holm = 1.0000` in all seeds), and appending the `7` acoustic ratio features provides no significant gain (`p_Holm = 1.0000` for OOF). | [results/mcnemar_holm.json](results/mcnemar_holm.json) | **YES** |
| L69, L243, L264, L295 | `0%` ROAR gap (`65.54%` vs `66.89%` vs `67.84%`) is consistent with column-order tie-breaking sensitivity in XGBoost `hist` tree construction (`std = 0.00%` across `5` `random_state`s when column order is fixed). | [results/roar_noise_floor.json](results/roar_noise_floor.json) | **YES** |
| L85--121, L283, L307 | Literature background outlines & GTZAN fault reference marked `[CITATION NEEDED]` for user verification. | Placeholder markers | **YES (Unpopulated placeholders)** |

---

## 4. REMOVE OR FIX List Before Final Overleaf Submission

1. **Replace `[CITATION NEEDED]` placeholders (4 locations in prose + Bibliography):**
   - Lines 85--88 (Section I, Introduction outline)
   - Lines 107--120 (Section II, Related Work outline)
   - Line 283 (Section VII, Limitation #6)
   - Line 307 (`\bibitem{b1}` and subsequent entries in `\begin{thebibliography}`)
   - *Action required:* Verify exact authors, venues, years, and DOIs on IEEE Xplore / Google Scholar and replace placeholders with real citations.
2. **Replace placeholder author block:**
   - Lines 40--52 in [ieee_conference_paper_latex.txt](ieee_conference_paper_latex.txt) contain template `1st Author Name` / `Department Name` placeholders.
3. **Commit working tree if a clean reproduction commit is desired:**
   - [results/REPRODUCE.md](results/REPRODUCE.md) accurately reports `Working tree clean: false` at commit `c787487d7e9ea7582c2c2e88ca76754116e4309b`. Commit scripts, `results/`, [ieee_conference_paper_latex.txt](ieee_conference_paper_latex.txt), and [audit.md](audit.md) and re-run `scripts/make_tables.py` if you want `Working tree clean: true`.
4. **Overleaf compile check:**
   - Upload [ieee_conference_paper_latex.txt](ieee_conference_paper_latex.txt) (as `main.tex`) alongside `results/` to Overleaf and compile with `pdflatex` to verify `table*` placement in two-column `IEEEtran`.
