#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 15 21:32:22 2026

@author: cypriensiauve
"""

import pandas as pd


def load_data(data_dir="."):
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")
    return train_df, test_df


# =========================
# Outils stats
# =========================
def mean_of_series(values):
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)


def variance_of_series(values):
    if len(values) <= 1:
        return 0.0
    m = mean_of_series(values)
    s = 0.0
    for v in values:
        d = v - m
        s += d * d
    return s / len(values)


def get_unique_labels(train_df):
    labels = list(train_df["Label"].unique())
    labels.sort()
    return labels


# =========================
# Ranking des variables
# =========================
def feature_discriminative_score(train_df, col):
    labels = get_unique_labels(train_df)
    overall_values = list(train_df[col])
    overall_mean = mean_of_series(overall_values)

    between_var = 0.0
    within_var = 0.0

    for label in labels:
        sub = train_df[train_df["Label"] == label]
        vals = list(sub[col])
        n = len(vals)
        if n == 0:
            continue
        m = mean_of_series(vals)
        v = variance_of_series(vals)
        between_var += n * (m - overall_mean) * (m - overall_mean)
        within_var += n * v

    return between_var / (within_var + 1e-12)


def rank_features(train_df, feature_cols):
    scored = []
    for col in feature_cols:
        score = feature_discriminative_score(train_df, col)
        scored.append((col, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


# =========================
# Features dérivées
# =========================
def get_mode_reference_values(train_df, feature_cols):
    refs = {}
    for col in feature_cols:
        refs[col] = train_df[col].mode().iloc[0]
    return refs


def add_derived_features(df, feature_cols, mode_refs, use_stats=True, use_mode_gaps=True, use_ratios=False):
    df2 = df.copy()
    new_cols = feature_cols[:]

    if use_stats and len(feature_cols) > 0:
        df2["feat_sum"] = df2[feature_cols].sum(axis=1)
        df2["feat_mean"] = df2[feature_cols].mean(axis=1)
        df2["feat_min"] = df2[feature_cols].min(axis=1)
        df2["feat_max"] = df2[feature_cols].max(axis=1)
        df2["feat_range"] = df2["feat_max"] - df2["feat_min"]
        df2["feat_std"] = df2[feature_cols].std(axis=1).fillna(0.0)

        new_cols += [
            "feat_sum",
            "feat_mean",
            "feat_min",
            "feat_max",
            "feat_range",
            "feat_std",
        ]

    if use_mode_gaps:
        for col in feature_cols:
            ref = mode_refs[col]

            delta_name = f"{col}_delta_mode"
            abs_name = f"{col}_abs_delta_mode"

            df2[delta_name] = df2[col] - ref
            df2[abs_name] = df2[delta_name].abs()

            new_cols.append(delta_name)
            new_cols.append(abs_name)

    if use_ratios and len(feature_cols) > 0:
        row_mean = df2[feature_cols].mean(axis=1)
        eps = 1e-12

        for col in feature_cols[:3]:
            new_name = f"{col}_ratio_mean"
            df2[new_name] = df2[col] / (row_mean + eps)
            new_cols.append(new_name)

    return df2, new_cols


# =========================
# Scaling standard
# =========================
def fit_standard_scaler(train_df, feature_cols):
    stats = {}
    for col in feature_cols:
        mean_val = train_df[col].mean()
        std_val = train_df[col].std()
        if pd.isna(std_val) or std_val == 0:
            std_val = 1.0
        stats[col] = (mean_val, std_val)
    return stats


def transform_standard_scaler(df, feature_cols, stats):
    df_scaled = df.copy()
    for col in feature_cols:
        mean_val, std_val = stats[col]
        df_scaled[col] = (df_scaled[col] - mean_val) / std_val
    return df_scaled


# =========================
# Pondération des variables
# =========================
def fit_feature_weights(train_df, feature_cols, min_weight=0.35):
    scores = {}
    max_score = 0.0

    for col in feature_cols:
        score = feature_discriminative_score(train_df, col)
        scores[col] = score
        if score > max_score:
            max_score = score

    weights = {}
    for col in feature_cols:
        if max_score == 0:
            w = 1.0
        else:
            # racine carrée pour éviter qu'une seule feature écrase tout
            w = (scores[col] / max_score) ** 0.5
            if w < min_weight:
                w = min_weight
        weights[col] = w

    return weights


def apply_feature_weights(df, feature_cols, feature_weights):
    df2 = df.copy()
    for col in feature_cols:
        df2[col] = df2[col] * feature_weights[col]
    return df2


# =========================
# Distances
# =========================
def manhattan_distance(row1, row2, feature_cols):
    s = 0.0
    for col in feature_cols:
        diff = row1[col] - row2[col]
        if diff < 0:
            diff = -diff
        s += diff
    return s


def euclidean_distance(row1, row2, feature_cols):
    s = 0.0
    for col in feature_cols:
        diff = row1[col] - row2[col]
        s += diff * diff
    return s ** 0.5


def compute_distance(row1, row2, feature_cols, metric):
    if metric == "euclidean":
        return euclidean_distance(row1, row2, feature_cols)
    return manhattan_distance(row1, row2, feature_cols)


# =========================
# KNN
# =========================
def knn_predict_one(train_df, test_row, feature_cols, k, metric="manhattan", weight_power=2.0):
    distances = []

    for i in range(len(train_df)):
        train_row = train_df.iloc[i]
        dist = compute_distance(train_row, test_row, feature_cols, metric)
        label = train_row["Label"]
        distances.append((dist, label))

    distances.sort(key=lambda x: x[0])
    nearest = distances[:k]

    votes = {}
    for dist, label in nearest:
        if dist == 0:
            weight = 10**12
        else:
            weight = 1.0 / (dist ** weight_power)

        votes[label] = votes.get(label, 0.0) + weight

    best_label = None
    best_vote = -1.0

    for label in sorted(votes.keys()):
        if votes[label] > best_vote:
            best_vote = votes[label]
            best_label = label

    return best_label


def knn_predict(train_df, test_df, feature_cols, k, metric="manhattan", weight_power=2.0):
    preds = []
    for i in range(len(test_df)):
        preds.append(
            knn_predict_one(
                train_df=train_df,
                test_row=test_df.iloc[i],
                feature_cols=feature_cols,
                k=k,
                metric=metric,
                weight_power=weight_power,
            )
        )
    return preds


# =========================
# Score
# =========================
def accuracy_score(y_true, y_pred):
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1
    return correct / len(y_true)


# =========================
# Folds stratifiés
# =========================
def shuffled_dataframe(df, seed=42):
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_stratified_folds(df, n_folds=5, seed=42):
    labels = get_unique_labels(df)
    folds_parts = [[] for _ in range(n_folds)]

    for label in labels:
        sub = df[df["Label"] == label].copy()
        sub = shuffled_dataframe(sub, seed)

        for idx in range(len(sub)):
            fold_id = idx % n_folds
            folds_parts[fold_id].append(sub.iloc[idx])

    folds = []
    for i in range(n_folds):
        fold_df = pd.DataFrame(folds_parts[i]).reset_index(drop=True)
        folds.append(fold_df)

    return folds


def concat_folds_except(folds, excluded_idx):
    parts = []
    for i in range(len(folds)):
        if i != excluded_idx:
            parts.append(folds[i])
    return pd.concat(parts, ignore_index=True)


# =========================
# Préparation datasets
# =========================
def prepare_datasets_for_config(
    train_df,
    valid_df,
    selected_base_cols,
    use_stats,
    use_mode_gaps,
    use_ratios,
    use_feature_weights,
):
    mode_refs = get_mode_reference_values(train_df, selected_base_cols)

    tr_df, tr_cols = add_derived_features(
        train_df,
        selected_base_cols,
        mode_refs=mode_refs,
        use_stats=use_stats,
        use_mode_gaps=use_mode_gaps,
        use_ratios=use_ratios,
    )

    va_df, _ = add_derived_features(
        valid_df,
        selected_base_cols,
        mode_refs=mode_refs,
        use_stats=use_stats,
        use_mode_gaps=use_mode_gaps,
        use_ratios=use_ratios,
    )

    scaler_stats = fit_standard_scaler(tr_df, tr_cols)
    tr_scaled = transform_standard_scaler(tr_df, tr_cols, scaler_stats)
    va_scaled = transform_standard_scaler(va_df, tr_cols, scaler_stats)

    if use_feature_weights:
        feature_weights = fit_feature_weights(tr_scaled, tr_cols, min_weight=0.35)
        tr_scaled = apply_feature_weights(tr_scaled, tr_cols, feature_weights)
        va_scaled = apply_feature_weights(va_scaled, tr_cols, feature_weights)

    return tr_scaled, va_scaled, tr_cols


# =========================
# CV robuste
# =========================
def cross_validate_robust_knn(
    train_df,
    ranked_feature_cols,
    top_feature_options,
    k_values,
    metrics,
    weight_powers,
    use_stats_options,
    use_mode_gaps_options,
    use_ratios_options,
    use_feature_weights_options,
    n_folds=5,
    seeds=None,
):
    if seeds is None:
        seeds = [11, 42, 123]

    best_params = None
    best_score = -1.0

    for top_n in top_feature_options:
        selected_base_cols = [col for col, _ in ranked_feature_cols[:top_n]]

        for use_stats in use_stats_options:
            for use_mode_gaps in use_mode_gaps_options:
                for use_ratios in use_ratios_options:
                    for use_feature_weights in use_feature_weights_options:
                        for k in k_values:
                            for metric in metrics:
                                for weight_power in weight_powers:
                                    all_scores = []

                                    for seed in seeds:
                                        folds = make_stratified_folds(train_df, n_folds=n_folds, seed=seed)

                                        for fold_idx in range(n_folds):
                                            valid_df = folds[fold_idx].copy()
                                            train_part = concat_folds_except(folds, fold_idx).copy()

                                            tr_scaled, va_scaled, feature_cols = prepare_datasets_for_config(
                                                train_df=train_part,
                                                valid_df=valid_df,
                                                selected_base_cols=selected_base_cols,
                                                use_stats=use_stats,
                                                use_mode_gaps=use_mode_gaps,
                                                use_ratios=use_ratios,
                                                use_feature_weights=use_feature_weights,
                                            )

                                            y_val = list(va_scaled["Label"])
                                            preds = knn_predict(
                                                tr_scaled,
                                                va_scaled,
                                                feature_cols=feature_cols,
                                                k=k,
                                                metric=metric,
                                                weight_power=weight_power,
                                            )

                                            score = accuracy_score(y_val, preds)
                                            all_scores.append(score)

                                    mean_score = sum(all_scores) / len(all_scores)

                                    print(
                                        f"top_n={top_n} | stats={use_stats} | mode_gaps={use_mode_gaps} | "
                                        f"ratios={use_ratios} | feat_weights={use_feature_weights} | "
                                        f"k={k} | metric={metric} | weight_power={weight_power} "
                                        f"-> robust CV = {mean_score:.5f}"
                                    )

                                    if mean_score > best_score:
                                        best_score = mean_score
                                        best_params = {
                                            "top_n": top_n,
                                            "use_stats": use_stats,
                                            "use_mode_gaps": use_mode_gaps,
                                            "use_ratios": use_ratios,
                                            "use_feature_weights": use_feature_weights,
                                            "k": k,
                                            "metric": metric,
                                            "weight_power": weight_power,
                                        }

    return best_params, best_score


# =========================
# Submission
# =========================
def make_submission(preds, test_df, output_path="submission_knn_optimized.csv"):
    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "Label": preds
    })
    submission.to_csv(output_path, index=False)


# =========================
# Main
# =========================
def main():
    train_df, test_df = load_data(".")
    base_feature_cols = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

    ranked_feature_cols = rank_features(train_df, base_feature_cols)

    print("Classement des variables :")
    for col, score in ranked_feature_cols:
        print(f"{col}: {score:.6f}")

    best_params, best_score = cross_validate_robust_knn(
        train_df=train_df,
        ranked_feature_cols=ranked_feature_cols,
        top_feature_options=[4, 5, 7],
        k_values=[1, 3, 5, 7, 9],
        metrics=["manhattan", "euclidean"],
        weight_powers=[1.0, 2.0],
        use_stats_options=[True],
        use_mode_gaps_options=[False, True],
        use_ratios_options=[False],
        use_feature_weights_options=[False, True],
        n_folds=5,
        seeds=[11, 42, 123],
    )

    print("\nMeilleure configuration trouvée :")
    print(best_params)
    print(f"Meilleur robust CV : {best_score:.5f}")

    selected_base_cols = [col for col, _ in ranked_feature_cols[:best_params["top_n"]]]
    mode_refs = get_mode_reference_values(train_df, selected_base_cols)

    train_final, feature_cols = add_derived_features(
        train_df,
        selected_base_cols,
        mode_refs=mode_refs,
        use_stats=best_params["use_stats"],
        use_mode_gaps=best_params["use_mode_gaps"],
        use_ratios=best_params["use_ratios"],
    )

    test_final, _ = add_derived_features(
        test_df,
        selected_base_cols,
        mode_refs=mode_refs,
        use_stats=best_params["use_stats"],
        use_mode_gaps=best_params["use_mode_gaps"],
        use_ratios=best_params["use_ratios"],
    )

    scaler_stats = fit_standard_scaler(train_final, feature_cols)
    train_scaled = transform_standard_scaler(train_final, feature_cols, scaler_stats)
    test_scaled = transform_standard_scaler(test_final, feature_cols, scaler_stats)

    if best_params["use_feature_weights"]:
        feature_weights = fit_feature_weights(train_scaled, feature_cols, min_weight=0.35)
        train_scaled = apply_feature_weights(train_scaled, feature_cols, feature_weights)
        test_scaled = apply_feature_weights(test_scaled, feature_cols, feature_weights)

    preds = knn_predict(
        train_scaled,
        test_scaled,
        feature_cols=feature_cols,
        k=best_params["k"],
        metric=best_params["metric"],
        weight_power=best_params["weight_power"],
    )

    make_submission(preds, test_df, "submission_knn_optimized.csv")
    print("Fichier écrit : submission_knn_optimized.csv")


if __name__ == "__main__":
    main()