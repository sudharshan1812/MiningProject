# Random Forest Lithology Classification

A scikit-learn Random Forest multiclass baseline for lithology classification from
engineered LWD well-log features, designed as a fair comparison against the existing
XGBoost pipeline.

## 1. Dataset
- Source: engineered LWD features (CSV) derived from VOLVE well-log curves:
  GR, RHOB, NPHI, PEF, DTC, RDEP, RMED, RSHA, RXO, SP.
- `train.csv`: 117,832 rows. `test.csv`: 29,458 rows (from the existing XGBoost 80/20 split).
- Zero missing/NaN values; no rows were removed.

## 2. Input features
- 64 engineered features: raw curves, derived ratios (AI = 304800/DTC, VP, GR/RHOB,
  RHOB/NPHI, RDEP/RMED, RDEP/RXO) plus rolling mean (MA) / standard deviation (SD)
  / gradient (GRAD) variants per feature.
- Hardness knowledge-base columns, existing XGBoost predictions and labels were
  excluded as inputs (no leakage).

## 3. Target classes
- Numeric FORCE-2020 codes detected automatically from the data (9 classes):
  Sandstone (30000), Shale (65000), Sandstone/Shale (65030), Limestone (70000),
  Chalk (70032), Dolomite (74000), Marl (80000), Coal (90000), Tuff (99000).

## 4. Random Forest architecture
- Multiclass `RandomForestClassifier`, 500 decision trees, `max_features="sqrt"`.

## 5. Hyperparameters
- n_estimators=500, max_depth=None, min_samples_split=2, min_samples_leaf=1,
  max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1.
- No hyperparameter tuning (first implementation).

## 6. Train/test split
- Reproduces the XGBoost experiment: 80/20, random_state=42, using the existing
  `train.csv` / `test.csv` files directly (no re-split). Optional `--well-split`
  flag exists if a WELL_ID column is provided later.

## 7. Class balancing
- Dataset is heavily imbalanced (Shale 63%, Tuff <0.6%, Dolomite <0.1% of train).
  `class_weight="balanced_subsample"` reweights samples per tree bootstrap.
- Rare classes are kept, not removed. Dolomite (102 train samples) is flagged.

## 8. Evaluation metrics
- Accuracy, macro/weighted precision-recall-F1, balanced accuracy, log loss,
  per-class P/R/F1/support, confusion matrix (see `metrics_random_forest.json`,
  `classification_report_random_forest.csv`, `confusion_matrix_random_forest.csv`).

## 9. Feature importance
- `feature_importance.csv` (Feature, Importance, Rank) from tree impurity
  reduction; top-20 printed during training.

## 10. How to train
```
../.venv/bin/python random_forest_lithology.py
```

## 11. How to perform inference
```
../.venv/bin/python infer_random_forest.py --input <csv-with-64-features> [--output out.csv]
```
Validates that all 64 required features exist and errors listing missing columns.

## 12. How to compare against XGBoost
```
../.venv/bin/python compare_models.py
```
Same test set, same features, same seed. XGBoost probabilities are recovered from
the saved `multi:softmax` margins via softmax. LightGBM is included automatically
when `model_evaluation/probs_lightgbm.npz` (written by
`model_evaluation/import_lightgbm_probs.py`) exists.

## 13. Limitations from class imbalance
- Dolomite/Tuff/Chalk have small test support (25/174/182). Macro-F1 drops due to
  these classes; per-class numbers for them are noisy.

## 14. Row-wise splitting caveat
- Consecutive well-log samples are autocorrelated; an 80/20 row split leaks
  between train and test (near-duplicate rows from the same well/interval).

## 15. Why a well-level split should be used
- A proper evaluation should hold out whole wells, not random rows, to measure
  generalization to unseen wells. Requires a WELL_ID column (future work).

---

## Results (seed 42, same test set)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Balanced Acc | Log Loss |
|---|---|---|---|---|---|
| XGBoost | 0.9129 | 0.8247 | 0.9114 | 0.7899 | 0.2469 |
| Random Forest | 0.9332 | 0.8131 | 0.9311 | 0.7602 | 0.2243 |
| LightGBM | 0.9252 | 0.8226 | 0.9243 | 0.7931 | 0.2137 |

- RF better: accuracy, weighted-F1, and the majority classes
  (Sandstone 0.916 vs 0.884, Sandstone/Shale 0.858 vs 0.769).
- LightGBM better: log loss (0.2137) and balanced accuracy (0.7931); close
  second on accuracy and macro-F1.
- XGBoost better: macro-F1 (0.8247) and the rare classes
  (Dolomite 0.457 vs 0.375, Tuff 0.890 vs 0.780, Coal 0.858 vs 0.809, Chalk 0.984 vs 0.973).

No single model is claimed "better" overall; the choice for the fusion stage should
balance Macro-F1 (rare-class correctness, which drives hardness lookup correctness)
against probability quality (log loss) for the Expected_Hardness computation.
LightGBM figures come from the model_evaluation probability dump
(probs_lightgbm.npz), not from a locally saved artifact.