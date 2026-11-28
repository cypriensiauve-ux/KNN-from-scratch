# K-Nearest Neighbours from scratch

Kaggle competition: **KNN Classification Challenge 2026** (March 2026).

Team of 2: **Cyprien Siauve** and **Mathias Silvert–Lis**.

My role: I wrote most of the code.

## Goal

Code our own **k-nearest neighbours (KNN)** classifier and our own validation pipeline, without a ready-made library model. Only `pandas` is used, to load and handle the data.

Our main aim was not the best score on one split, but a model that stays stable on new data.

## Problem

- 7 numerical input features (`C1` to `C7`), 1 output (`Label`).
- Multi-class classification with 4 classes (0, 1, 2, 3).
- Training set: 1,012 rows, unbalanced (814 / 47 / 78 / 73 per class).
- Test set: 4,000 rows.
- Metric: accuracy.

## Method

All steps below are coded by hand in `knn_final_ensemble.py`.

1. **Feature ranking.** For each feature, we compute a score: the variance between classes divided by the variance inside classes.

   Score(X) = Σ n_c (μ_c − μ)² / (Σ n_c σ_c² + ε), with ε = 10⁻¹²

   We then keep the best 4, 5 or all 7 features.
2. **New features.** For each row: sum, mean, min, max, range and standard deviation of the kept features. Option: gap to the most frequent value (mode) of each feature, signed and absolute.
3. **Scaling.** Our own standard scaler (mean 0, std 1). It is fitted on the training part only.
4. **Feature weights (option).** Each feature is multiplied by √(score / best score), with a minimum weight of 0.35, so that one feature does not take over.
5. **KNN.** Manhattan or Euclidean distance. Each of the k neighbours votes with a weight of 1 / dᵖ (p = 1 or 2).
6. **Validation.** Stratified 5-fold cross-validation, repeated with 2 random seeds.
7. **Robust selection.** Grid search over 192 settings (number of features, k = 1/3/5/7, distance, p, mode gaps, feature weights). Each setting gets a robust score:

   robust score = mean accuracy − 0.25 × variance of the accuracies

8. **Final model.** The 3 best settings by robust score vote together. Each vote is weighted by its robust score.

### Settings chosen by the search

The 3 best settings all use the 7 features, the row features, **k = 1** and the **Manhattan** distance:

| # | Mode gaps | Feature weights | CV accuracy |
|---|---|---|---|
| 1 | yes | yes | 0.9881 |
| 2 | yes | yes | 0.9881 |
| 3 | no | no | 0.9881 |

Settings 1 and 2 differ only by p. With k = 1, p has no effect.

## Results

Final Kaggle accuracy (private leaderboard): **0.99361** (public leaderboard: 0.99024).
Ranking: **50th out of 730 participants** (top 7%).

Kaggle competition: <https://www.kaggle.com/competitions/knn-classification-challenge-2026>

## Repository

| File | Content |
|---|---|
| `knn_final_ensemble.py` | Final code |
| `submission_knn_ensemble.csv` | Submitted predictions (score above) |
| `report/Rapport_Siauve_Silvert-Lis.pdf` | Our report (in French) |
| `experiments/` | Earlier versions of the code, before the final one |

Earlier versions, in order:

| File | What changes |
|---|---|
| `knn_v1_baseline.py` | KNN with scaling and distance-weighted vote, k and distance chosen by 5-fold CV |
| `knn_v2_row_stats.py` | + row features (sum, mean, min, max, range, std) |
| `knn_v3_feature_selection.py` | + feature ranking and selection, ratio features tested |
| `knn_v4_robust_cv.py` | + stratified folds, several seeds, mode gaps, feature weights, power p |

## How to run

Put `train.csv` and `test.csv` (from the Kaggle competition) in the same folder, then:

```bash
python knn_final_ensemble.py
```

The script writes `submission_knn_ensemble.csv`. The data is not included in this repository. The full search is slow (several hours), because the code is written by hand, row by row.
