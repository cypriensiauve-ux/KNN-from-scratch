#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 15 19:42:18 2026

@author: cypriensiauve
"""

import pandas as pd


def load_data(data_dir="."):
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")
    return train_df, test_df


def get_feature_columns(df):
    return [col for col in df.columns if col not in ["Id", "Label"]]


def add_features(df, feature_cols):
    df2 = df.copy()

    df2["feat_sum"] = df2[feature_cols].sum(axis=1)
    df2["feat_mean"] = df2[feature_cols].mean(axis=1)
    df2["feat_min"] = df2[feature_cols].min(axis=1)
    df2["feat_max"] = df2[feature_cols].max(axis=1)
    df2["feat_range"] = df2["feat_max"] - df2["feat_min"]
    df2["feat_std"] = df2[feature_cols].std(axis=1).fillna(0.0)

    new_feature_cols = feature_cols + [
        "feat_sum",
        "feat_mean",
        "feat_min",
        "feat_max",
        "feat_range",
        "feat_std",
    ]

    return df2, new_feature_cols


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


def cross_validate_knn(train_df, base_feature_cols, k_values, metrics, weight_modes, n_folds=5, seed=42):
    folds = make_folds(train_df, n_folds=n_folds, seed=seed)

    best_params = None
    best_score = -1.0

    for k in k_values:
        for metric in metrics:
            for weight_mode in weight_modes:
                fold_scores = []

                for fold_idx in range(n_folds):
                    val_df = folds[fold_idx].copy()
                    tr_df = concat_folds_except(folds, fold_idx).copy()

                    tr_df, feature_cols = add_features(tr_df, base_feature_cols)
                    val_df, _ = add_features(val_df, base_feature_cols)

                    scaler_stats = fit_standard_scaler(tr_df, feature_cols)
                    tr_scaled = transform_standard_scaler(tr_df, feature_cols, scaler_stats)
                    val_scaled = transform_standard_scaler(val_df, feature_cols, scaler_stats)

                    y_val = list(val_scaled["Label"])
                    preds = knn_predict(tr_scaled, val_scaled, feature_cols, k, metric, weight_mode)
                    score = accuracy_score(y_val, preds)
                    fold_scores.append(score)

                mean_score = sum(fold_scores) / len(fold_scores)
                print(f"k={k} | metric={metric} | weights={weight_mode} -> CV accuracy = {mean_score:.5f}")

                if mean_score > best_score:
                    best_score = mean_score
                    best_params = {
                        "k": k,
                        "metric": metric,
                        "weight_mode": weight_mode,
                    }

    return best_params, best_score


def make_submission(preds, test_df, output_path="submission_knn_2.csv"):
    submission = pd.DataFrame({
        "Id": test_df["Id"],
        "Label": preds
    })
    submission.to_csv(output_path, index=False)


def main():
    train_df, test_df = load_data(".")
    base_feature_cols = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

    best_params, best_score = cross_validate_knn(
        train_df=train_df,
        base_feature_cols=base_feature_cols,
        k_values=[1, 3, 5, 7],
        metrics=["manhattan", "euclidean"],
        weight_modes=["distance"],
        n_folds=5,
        seed=42,
    )

    print("\nMeilleurs paramètres :", best_params)
    print(f"Meilleur score CV : {best_score:.5f}")

    train_df2, feature_cols = add_features(train_df, base_feature_cols)
    test_df2, _ = add_features(test_df, base_feature_cols)

    scaler_stats = fit_standard_scaler(train_df2, feature_cols)
    train_scaled = transform_standard_scaler(train_df2, feature_cols, scaler_stats)
    test_scaled = transform_standard_scaler(test_df2, feature_cols, scaler_stats)

    preds = knn_predict(
        train_scaled,
        test_scaled,
        feature_cols,
        k=best_params["k"],
        metric=best_params["metric"],
        weight_mode=best_params["weight_mode"],
    )

    make_submission(preds, test_df, "submission_knn_2.csv")
    print("Fichier écrit : submission_knn_2.csv")


if __name__ == "__main__":
    main()