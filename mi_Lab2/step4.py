# step4.py
# Step 4: Evaluate clustering result
#   Internal metrics (no ground-truth label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/cluster_summary_k5.csv
#         results/cluster_summary_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

OUT_DIR = "results"


def evaluate(X, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
    }


def build_cluster_summary(result_df, cluster_col):
    id_col = "channel" if "channel" in result_df.columns else result_df.columns[0]
    rows = []
    for cl, grp in result_df.groupby(cluster_col):
        rows.append({
            cluster_col: cl,
            "count": len(grp),
            "channels": ", ".join(grp[id_col].astype(str).tolist()),
        })
    return pd.DataFrame(rows).sort_values(cluster_col).reset_index(drop=True)


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # use the same features as step3.py
    exclude_cols = [c for c in ["file", "label", "channel", "mean"] if c in features.columns]
    feature_cols = [c for c in features.columns if c not in exclude_cols]
    X = StandardScaler().fit_transform(features[feature_cols])

    scores = []
    if "cluster_k5" in result.columns:
        scores.append(evaluate(X, result["cluster_k5"], "KMeans k=5"))
    if "cluster_k2" in result.columns:
        scores.append(evaluate(X, result["cluster_k2"], "KMeans k=2"))

    scores_df = pd.DataFrame(scores).round(4)
    eval_path = os.path.join(OUT_DIR, "evaluation.csv")
    scores_df.to_csv(eval_path, index=False)

    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    if "cluster_k5" in result.columns:
        sum5 = build_cluster_summary(result, "cluster_k5")
        sum5_path = os.path.join(OUT_DIR, "cluster_summary_k5.csv")
        sum5.to_csv(sum5_path, index=False)
        print("\n=== Cluster Summary (k=5) ===")
        print(sum5.to_string(index=False))

    if "cluster_k2" in result.columns:
        sum2 = build_cluster_summary(result, "cluster_k2")
        sum2_path = os.path.join(OUT_DIR, "cluster_summary_k2.csv")
        sum2.to_csv(sum2_path, index=False)
        print("\n=== Cluster Summary (k=2) ===")
        print(sum2.to_string(index=False))

    print("\nSaved -> results/evaluation.csv, results/cluster_summary_k5.csv, results/cluster_summary_k2.csv")
