# step5.py
# Step 5: Fine-tune K-Means by changing its parameters
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#   to see how much init and n_init change the result
#
# The best setting is chosen by silhouette score (no label needed),
# because clustering is unsupervised.
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/cluster_summary_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

OUT_DIR = "results"
RANDOM_STATE = 42

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(
        n_clusters=k,
        init=init,
        n_init=n_init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=seed,
    )
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    sil = silhouette_score(X, cluster) if len(set(cluster)) > 1 else -1.0
    db = davies_bouldin_score(X, cluster) if len(set(cluster)) > 1 else float("inf")

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": sil,
        "davies_bouldin": db,
    }, cluster


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    exclude_cols = [c for c in ["file", "label", "channel", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # scale data once for each scaler
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (
        len(SCALER_LIST)
        * len(K_LIST)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST)
    )
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(
                                X_scaled[scaler], k, init, n_init, max_iter, algorithm, RANDOM_STATE
                            )
                            row = {
                                "scaler": scaler,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algorithm,
                            }
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # best setting for each (scaler, k) by highest silhouette, then higher n_init and max_iter
    sorted_tuning = tuning.sort_values(
        ["silhouette", "n_init", "max_iter"], ascending=[False, False, False]
    )
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = [
        "scaler", "k", "init", "n_init", "max_iter", "algorithm",
        "inertia", "silhouette", "davies_bouldin",
    ]
    print(best_per_k[show_cols].to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=5) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"], 5, init, n_init, 300, "lloyd", seed
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)

    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"),
        inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
        db_mean=("davies_bouldin", "mean"),
        db_std=("davies_bouldin", "std"),
    ).round(4)
    print(summary)

    # ---------- Train the tuned model (standard scaler, k=5) ----------
    tuned = best_per_k[
        (best_per_k["scaler"] == "standard") & (best_per_k["k"] == 5)
    ].iloc[0]
    print(
        "\nTuned model (standard, k=5): init =", tuned["init"],
        ", n_init =", tuned["n_init"],
        ", max_iter =", tuned["max_iter"],
        ", algorithm =", tuned["algorithm"],
    )

    _, cluster = run_one(
        X_scaled["standard"],
        5,
        tuned["init"],
        int(tuned["n_init"]),
        int(tuned["max_iter"]),
        tuned["algorithm"],
        RANDOM_STATE,
    )

    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    keep_cols = [c for c in ["file", "label", "channel", "pc1", "pc2"] if c in base.columns]
    result = base[keep_cols].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    id_col = "channel" if "channel" in result.columns else result.columns[0]
    summary_rows = []
    for cl, grp in result.groupby("cluster_tuned"):
        summary_rows.append({
            "cluster_tuned": cl,
            "count": len(grp),
            "channels": ", ".join(grp[id_col].astype(str).tolist()),
        })
    summary_df = pd.DataFrame(summary_rows).sort_values("cluster_tuned").reset_index(drop=True)
    summary_df.to_csv(os.path.join(OUT_DIR, "cluster_summary_tuned.csv"), index=False)

    print("\nCluster size (tuned, k=5):")
    print(result["cluster_tuned"].value_counts().sort_index())
    print(
        "\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_stability.csv,"
        " cluster_result_tuned.csv, cluster_summary_tuned.csv"
    )
