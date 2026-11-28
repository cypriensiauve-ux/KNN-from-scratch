#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 15 19:42:31 2026

@author: cypriensiauve
"""

import pandas as pd


def load_data(data_dir="."):
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")
    return train_df, test_df


def add_derived_features(df, feature_cols, use_stats=True, use_ratios=False):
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

    if use_ratios and len(feature_cols) > 0:
        row_mean = df2[feature_cols].mean(axis=1)
        eps = 1e-12

        for col in feature_cols[:3]:
            new_name = f"{col}_ratio_mean"
            df2[new_name] = df2[col] / (row_mean + eps)
            new_cols.append(new_name)

    return df2, new_cols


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
    if metric == "manhattan":
        return manhattan_distance(row1, row2, feature_cols)
    return euclidean_distance(row1, row2, feature_cols)


def knn_predict_one(train_df, test_row, feature_cols, k, metric="manhattan", weight_mode="distance"):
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
        if weight_mode == "distance":
            weight = 10**12 if dist == 0 else 1.0 / dist
        else:
            weight = 1.0
        votes[label] = votes.get(label, 0.0) + weight

    best_label = None
    best_vote = -1.0
    for label in sorted(votes.keys()):
        if votes[label] > best_vote:
            best_vote = votes[label]
            best_label = label

    return best_label


def knn_predict(train_df, test_df, feature_cols, k, metric="manhattan", weight_mode="distance"):
    preds = []
    for i in range(len(test_df)):
        preds.append(knn_predict_one(train_df, test_df.iloc[i], feature_cols, k, metric, weight_mode))
    return preds


def accuracy_score(y_true, y_pred):
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1
    return correct / len(y_true)


def shuffled_dataframe(df, seed=42):
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_folds(df, n_folds=5, seed=42):
    df_shuffled = shuffled_dataframe(df, seed)
    folds = []
    n = len(df_shuffled)
    fold_size = n // n_folds
    start = 0

    for i in range(n_folds):
        end = start + fold_size
        if i == n_folds - 1:
            end = n
        folds.append(df_shuffled.iloc[start:end].reset_index(drop=True))
        start = end

    return folds


def concat_folds_except(folds, excluded_idx):
    parts = []
    for i in range(len(folds)):
        if i != excluded_idx:
            parts.append(folds[i])
    return pd.concat(parts, ignore_index=True)


def prepare_datasets_for_config(train_df, valid_df, selected_base_cols, use_stats, use_ratios):
    tr_df, tr_cols = add_derived_features(train_df, selected_base_cols, use_stats, use_ratios)
    va_df, _ = add_derived_features(valid_df, selected_base_cols, use_stats, use_ratios)

    scaler_stats = fit_standard_scaler(tr_df, tr_cols)
    tr_scaled = transform_standard_scaler(tr_df, tr_cols, scaler_stats)
    va_scaled = transform_standard_scaler(va_df, tr_cols, scaler_stats)

    return tr_scaled, va_scaled, tr_cols


def cross_validate_aggressive_knn(
    train_df,
    ranked_feature_cols,
    top_feature_options,
    k_values,
    metrics,
    weight_modes,
    use_stats_options,
    use_ratios_options,
    n_folds=5,
    seed=42,
):
    folds = make_folds(train_df, n_folds=n_folds, seed=seed)

    best_params = None
    best_score = -1.0

    for top_n in top_feature_options:
        selected_base_cols = [col for col, _ in ranked_feature_cols[:top_n]]

        for use_stats in use_stats_options:
            for use_ratios in use_ratios_options:
                for k in k_values:
                    for metric in metrics:
                        for weight_mode in weight_modes:
                            fold_scores = []

                            for fold_idx in range(n_folds):
                                valid_df = folds[fold_idx].copy()
                                train_part = concat_folds_except(folds, fold_idx).copy()

                                tr_scaled, va_scaled, feature_cols = prepare_datasets_for_config(
                                    train_part,
                                    valid_df,
                                    selected_base_cols,
                                    use_stats,
                                    use_ratios,
                                )

                                y_val = list(va_scaled["Label"])
                                preds = knn_predict(
                                    tr_scaled,
                                    va_scaled,
                                    feature_cols,
                                    k,
                                    metric,
                                    weight_mode,
                                )

                                score = accuracy_score(y_val, preds)
                                fold_scores.append(score)

                            mean_score = sum(fold_scores) / len(fold_scores)
                            print(
                                f"top_n={top_n} | stats={use_stats} | ratios={use_ratios} | "
                                f"k={k} | metric={metric} | weights={weight_mode} "
                                f"-> CV accuracy = {mean_score:.5f}"
                            )

                            if mean_score > best_score:
                                best_score = mean_score
                                best_params = {
                                    "top_n": top_n,
                                    "use_stats": use_stats,
                                    "use_ratios": use_ratios,
                                    "k": k,
                                    "metric": metric,
                                    "weight_mode": weight_mode,
                                }

    return best_params, best_score


def make_submission(preds, test_df, output_path="submission_knn_3.csv"):
    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "Label": preds
    })
    submission.to_csv(output_path, index=False)


def main():
    train_df, test_df = load_data(".")
    base_feature_cols = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

    ranked_feature_cols = rank_features(train_df, base_feature_cols)

    print("Classement des variables :")
    for col, score in ranked_feature_cols:
        print(f"{col}: {score:.6f}")

    best_params, best_score = cross_validate_aggressive_knn(
        train_df=train_df,
        ranked_feature_cols=ranked_feature_cols,
        top_feature_options=[4, 7],
        k_values=[1, 3, 5],
        metrics=["manhattan"],
        weight_modes=["distance"],
        use_stats_options=[False, True],
        use_ratios_options=[False, True],
        n_folds=5,
        seed=42,
    )

    print("\nMeilleure configuration :", best_params)
    print(f"Meilleur score CV : {best_score:.5f}")

    selected_base_cols = [col for col, _ in ranked_feature_cols[:best_params["top_n"]]]

    train_final, feature_cols = add_derived_features(
        train_df,
        selected_base_cols,
        use_stats=best_params["use_stats"],
        use_ratios=best_params["use_ratios"],
    )
    test_final, _ = add_derived_features(
        test_df,
        selected_base_cols,
        use_stats=best_params["use_stats"],
        use_ratios=best_params["use_ratios"],
    )

    scaler_stats = fit_standard_scaler(train_final, feature_cols)
    train_scaled = transform_standard_scaler(train_final, feature_cols, scaler_stats)
    test_scaled = transform_standard_scaler(test_final, feature_cols, scaler_stats)

    preds = knn_predict(
        train_scaled,
        test_scaled,
        feature_cols,
        k=best_params["k"],
        metric=best_params["metric"],
        weight_mode=best_params["weight_mode"],
    )

    make_submission(preds, test_df, "submission_knn_3.csv")
    print("Fichier écrit : submission_knn_3.csv")


if __name__ == "__main__":
    main()