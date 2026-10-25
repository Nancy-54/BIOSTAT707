# BIOSTAT 707 — PhysioNet/CinC Challenge 2012

This repository contains three checkpoints using the PhysioNet/Computing in Cardiology Challenge 2012 ICU dataset. The analyses explore patient characteristics and missingness, develop models to predict in-hospital mortality from the first 48 hours of an ICU stay, and evaluate the selected model on independent datasets.

- **Checkpoint 1:** Data preparation, descriptive statistics, and missingness analysis.
- **Checkpoint 2:** Model development, nested cross-validation, and final model selection.
- **Checkpoint 3:** External evaluation of the frozen final model on Sets B and C.

The raw data are not included in this repository. They are available from [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/).

## Reproducible Environment

The project uses [Pixi](https://pixi.sh/) to manage dependencies. The environment is specified in `pixi.toml` and locked in `pixi.lock`. Run all commands from the repository root.

```bash
pixi run --locked checkpoint1
pixi run python checkpoint2.py
pixi run python checkpoint3.py
```

Run Checkpoint 2 before Checkpoint 3, because Checkpoint 3 loads the saved final model from `output/cp2_final_model.joblib`. The commands assume the required raw files have been placed in `data/`.

## Checkpoint 1 — Data Preparation and Exploration

The analysis combines patient-level Set A files into a long-format dataset, constructs an admission-level wide dataset, summarizes cohort characteristics and outcomes, and explores patient-level and temporal patterns of missingness during the first 48 hours of the ICU stay.

### Data

```text
data/
├── Outcomes-a.txt
└── set-a/
    ├── 132539.txt
    ├── ...
    └── [4000 patient files]
```

The analysis does not download or modify the raw data.

### Run

```bash
pixi run --locked checkpoint1
```

No command-line arguments or additional commands are required.

### Outputs

```text
output/
├── set-a_long.csv
├── set-a_wide.csv
├── measurement_range_summary.csv
├── Temporal_missingness.csv
├── Temporal_missingness.png
├── Table1.csv
├── Outcome_summary.csv
├── Missingness_summary.csv
└── Missingness_map.png
```

`set-a_long.csv` preserves time-stamped measurements from the first 48 hours of each ICU stay. `set-a_wide.csv` contains one row per admission with per-variable summaries, including count, first, last, minimum, maximum, and mean values.

See `checkpoint1_writeup.md` for interpretation of the results and the declaration and assessment of AI use.

## Checkpoint 2 — Model Development and Selection

Checkpoint 2 predicts in-hospital mortality using the first 48 hours of Set A data. Patient-level predictors include admission characteristics, summary statistics of time-varying measurements, and indicators of measurement missingness.

Three models are compared: **Ridge logistic regression**, **spline logistic regression**, and **random forest**. Performance is evaluated using nested cross-validation (five outer folds and three inner folds), with inner-fold model selection based on log loss. AUROC is compared with SAPS-I and SOFA clinical scores. Preprocessing is fitted within training folds to limit leakage.

The final Ridge logistic regression pipeline is fitted on Set A and saved for use in Checkpoint 3.

### Data

Checkpoint 2 uses the Set A patient files and `Outcomes-a.txt` described above. Only measurements from the first 48 hours are used as predictors.

### Run

```bash
pixi run python checkpoint2.py
```

### Main Outputs

```text
output/
├── checkpoint2.pdf
├── cp2_fold_auroc.csv
├── cp2_oof_predictions.csv
└── cp2_final_model.joblib
```

- `checkpoint2.pdf`: Model development, cross-validation results, clinical-score comparisons, and interpretation.
- `cp2_fold_auroc.csv`: Fold-level AUROC results.
- `cp2_oof_predictions.csv`: Out-of-fold predictions.
- `cp2_final_model.joblib`: Saved final Ridge pipeline, including fitted preprocessing.

### Main Results

| Model | Mean AUROC | SD |
|---|---:|---:|
| Random forest | 0.839 | 0.024 |
| Ridge logistic regression | 0.835 | 0.017 |
| Spline logistic regression | 0.832 | 0.028 |
| SAPS-I | 0.649 | 0.038 |
| SOFA | 0.623 | 0.012 |

Ridge logistic regression was selected because its discrimination was comparable to random forest while providing a simpler, more interpretable model.

## Checkpoint 3 — External Model Evaluation

Checkpoint 3 evaluates the **frozen Checkpoint 2 Ridge pipeline** on independent Sets B and C. It applies the same predictor definitions and ordering and reuses Set A-fitted preprocessing. **The final model is not retrained or retuned on Set B or Set C.** Their outcome labels are used only for evaluation.

### Data

```text
data/
├── Outcomes-a.txt
├── Outcomes-b.txt
├── Outcomes-c.txt
├── set-a/
│   └── [4000 patient files]
├── set-b/
│   └── [4000 patient files]
└── set-c/
    └── [4000 patient files]
```

The saved model `output/cp2_final_model.joblib` is also required.

### Run

```bash
pixi run python checkpoint3.py
```

### Evaluation

- **Discrimination:** AUROC and bootstrap 95% confidence intervals for Sets B and C; comparison with SAPS-I, SOFA, and Set A cross-validation; Set B precision-recall curve; bootstrap comparison of B and C AUROCs.
- **Calibration:** LOWESS calibration curves with bootstrap confidence bands and risk histograms; calibration intercept and slope; Brier and scaled Brier scores.
- **Clinical usefulness:** Decision curve analysis comparing Ridge, Set A-mapped SOFA, treat-all, and treat-none; sensitivity, positive predictive value, number flagged per 100 stays, and Challenge Event 1 score at a 20% risk threshold.
- **Subgroups:** Set B AUROC and calibration-in-the-large by age, sex, and ICU type, with subgroup counts and deaths.
- **Interpretation and errors:** Ridge coefficients and the five highest-risk survivors and five lowest-risk deaths in Set B, including individual predictor contributions and missingness patterns.

### Main Outputs

```text
output/
├── checkpoint3.pdf
├── cp3_auc_difference_b_c.csv
└── cp3_confident_mistakes_b.csv
```

The script also generates supporting evaluation tables and figures in `output/`.

### Main Results

| Dataset | Stays | Deaths | Ridge AUROC | Bootstrap 95% CI |
|---|---:|---:|---:|---|
| Set B | 4,000 | 568 | 0.858 | 0.842–0.873 |
| Set C | 4,000 | 585 | 0.864 | 0.850–0.878 |

The Set C minus Set B AUROC difference was approximately 0.006 (bootstrap 95% CI: −0.015 to 0.025), consistent with sampling variability. Calibration slopes were close to 1, although negative calibration intercepts suggested overall overprediction of mortality risk. Decision curve analysis suggested potential value as a clinician-reviewed risk flag, but not as a standalone clinical decision tool.

## AI Use and Limitations

AI (ChatGPT) was used to assist with writing Python code and troubleshooting/debugging programming errors. The reports, including the presentation and interpretation of results, were written independently by the author.

The analyses are intended for educational and research purposes. The dataset comes from a single historical challenge source, uses a first-48-hour prediction window, and contains potentially informative missingness. The model has not been prospectively validated for clinical deployment. Predictive associations and model coefficients should not be interpreted causally.
