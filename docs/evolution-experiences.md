# Évolution des expérimentations (`v1` → finale)

Le dossier [`experiments/`](../experiments/) conserve les quatre étapes itératives ayant mené au script final [`knn_final_ensemble.py`](../knn_final_ensemble.py). Chaque version étend progressivement le pipeline tout en maintenant l'implémentation « from scratch » avec `pandas` uniquement.

---

## Vue comparative des versions

| Version | Fichier | Création | Validation croisée | Ingénierie & sélection | Pondération | Sélection finale & sortie |
|---|---|---|---|---|---|---|
| **v1** | [`knn_v1_baseline.py`](../experiments/knn_v1_baseline.py) | 15/03/2026 | 5 plis simples (`seed=42`) | 7 variables brutes `C1`–`C7`, scaler standard | Vote `1/d` (`weight_modes=["distance"]`) | Meilleur modèle CV → `submission_knn_1.csv` |
| **v2** | [`knn_v2_row_stats.py`](../experiments/knn_v2_row_stats.py) | 15/03/2026 | 5 plis simples (`seed=42`) | + 6 stats par ligne (`sum`, `mean`, `min`, `max`, `range`, `std`) | Vote `1/d` | Meilleur modèle CV → `submission_knn_2.csv` |
| **v3** | [`knn_v3_feature_selection.py`](../experiments/knn_v3_feature_selection.py) | 15/03/2026 | 5 plis simples (`seed=42`) | + Score discriminant, `top_n` (`[4, 7]`), `use_stats`, `use_ratios` (`_ratio_mean`) | Vote `1/d` | Meilleur modèle CV → `submission_knn_3.csv` |
| **v4** | [`knn_v4_robust_cv.py`](../experiments/knn_v4_robust_cv.py) | 15/03/2026 | 5 plis **stratifiés** × 3 seeds (`[11, 42, 123]`) | + Écarts au mode (`use_mode_gaps`), `top_n` (`[4, 5, 7]`) | + Poids sur les variables (`min_weight=0.35`) + `1/d^p` (`p ∈ {1, 2}`) | Meilleur modèle par `mean_score` → `submission_knn_optimized.csv` |
| **Finale** | [`knn_final_ensemble.py`](../knn_final_ensemble.py) | 16/03/2026 | 5 plis **stratifiés** × 2 seeds (`[11, 42]`) | Idem v4 (`use_stats=True`, `use_ratios=False`, `use_mode_gaps ∈ {False, True}`) | Idem v4 | **Score robuste** `mean - 0.25*var` + **ensemble top 3** → `submission_knn_ensemble.csv` |

---

## Détail des apports par itération

### 1. `knn_v1_baseline.py` — Baseline KNN
- Implémente les briques fondamentales : chargement CSV, `fit_standard_scaler` / `transform_standard_scaler`, distances Manhattan et euclidienne, `knn_predict_one`, découpage en 5 plis (`make_folds`) et calcul d'exactitude.
- La recherche teste `k ∈ [1, 3, 5, 7]` et `metric ∈ ["manhattan", "euclidean"]` (8 combinaisons) avec `weight_modes=["distance"]` (poids `1/d`, ou `10**12` si `d == 0`).

### 2. `knn_v2_row_stats.py` — Statistiques par observation
- Ajoute `add_features(df, feature_cols)` qui calcule pour chaque ligne `feat_sum`, `feat_mean`, `feat_min`, `feat_max`, `feat_range` et `feat_std`.
- Calcule ces variables à l'intérieur de chaque pli de validation croisée avant la standardisation.
- Conserve la même grille d'hyperparamètres que `v1` (`k ∈ [1, 3, 5, 7]`, Manhattan / euclidienne).

### 3. `knn_v3_feature_selection.py` — Sélection discriminante et ratios
- Introduit `feature_discriminative_score` et `rank_features` (ratio variance inter-classes / variance intra-classes).
- Remplace `add_features` par `add_derived_features(..., use_stats=True, use_ratios=False)` et ajoute `prepare_datasets_for_config`.
- Teste les variables de ratio `{col}_ratio_mean` (sur les 3 meilleures colonnes) et la réduction à `top_n ∈ [4, 7]` avec `k ∈ [1, 3, 5]` sur la distance de Manhattan (`use_stats_options=[False, True]`, `use_ratios_options=[False, True]`).

### 4. `knn_v4_robust_cv.py` — Stratification, multi-seeds et double pondération
Plusieurs évolutions majeures visent à stabiliser l'évaluation face au déséquilibre des classes (`814 / 47 / 78 / 73`) :
- **Stratification (`make_stratified_folds`)** : garantit la même distribution de classes dans chaque pli.
- **Évaluation multi-seeds** : chaque configuration est testée sur `seeds=[11, 42, 123]` (soit $3 \times 5 = 15$ évaluations par configuration).
- **Écarts au mode (`use_mode_gaps`)** : `get_mode_reference_values` est calculé sur le train du pli uniquement, puis génère `{col}_delta_mode` et `{col}_abs_delta_mode`.
- **Pondération des variables (`fit_feature_weights`)** : pondère chaque colonne après standardisation via $\max(0.35, \sqrt{\text{score}/\max})$.
- **Puissance de distance (`weight_power`)** : généralise le vote des voisins à $1/d^p$ avec `weight_powers=[1.0, 2.0]`.
- Grille de **240 configurations** (`top_n ∈ [4, 5, 7]`, `k ∈ [1, 3, 5, 7, 9]`, 2 métriques, 2 puissances, `use_mode_gaps ∈ [False, True]`, `use_feature_weights ∈ [False, True]`, `use_stats=True`, `use_ratios=False`), classée uniquement selon `mean_score`.

### 5. `knn_final_ensemble.py` — Score robuste et assemblage top 3
À partir de `v4`, la version finale apporte les ajustements suivants :
- **Pénalisation de la variance** : introduit `robust_score = mean_score - 0.25 * var_score` pour privilégier les configurations stables entre plis et seeds.
- **Grille recentrée (192 configurations)** : `k_values=[1, 3, 5, 7]` et `seeds=[11, 42]` dans `search_configs` (10 plis par configuration au lieu de 15).
- **Architecture modularisée** : sépare `evaluate_config`, `search_configs` et `predict_with_config`.
- **Assemblage final (`ensemble_predictions`)** : au lieu d'un modèle unique, combine les prédictions des **3 meilleures configurations** par vote pondéré selon leur `robust_score`.
