# step6.py
# Step 6: Read .csv results from step2-step5 and plot figures
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"

COLORS = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:gray",
]


def plot_feature_boxplot():
    feat_path = os.path.join(OUT_DIR, "eeg_features.csv")
    if not os.path.exists(feat_path):
        return

    feat = pd.read_csv(feat_path)
    show = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    available = [c for c in show if c in feat.columns]
    if not available:
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(available):
        axes[i].boxplot(feat[col].dropna(), tick_labels=[col])
        axes[i].set_title(col)
    for j in range(len(available), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature distribution across 32 EEG channels")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow_path = os.path.join(OUT_DIR, "elbow_result.csv")
    if not os.path.exists(elbow_path):
        return

    elbow = pd.read_csv(elbow_path)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res_path = os.path.join(OUT_DIR, "cluster_result.csv")
    if not os.path.exists(res_path):
        return

    res = pd.read_csv(res_path)
    id_col = "channel" if "channel" in res.columns else None

    # k = 5
    if "cluster_k5" in res.columns:
        fig, ax = plt.subplots(figsize=(9, 6.5))
        for idx, c in enumerate(sorted(res["cluster_k5"].unique())):
            sub = res[res["cluster_k5"] == c]
            ax.scatter(
                sub["pc1"], sub["pc2"], s=45,
                color=COLORS[idx % len(COLORS)], label="Cluster " + str(c)
            )
        if id_col:
            for _, row in res.iterrows():
                ax.annotate(
                    str(row[id_col]), (row["pc1"], row["pc2"]),
                    fontsize=8, xytext=(3, 3), textcoords="offset points"
                )
        ax.set_title("K-Means result (k=5) - PCA 2D")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "3_cluster_pca_k5.png"), dpi=150)
        plt.close()

    # k = 2
    if "cluster_k2" in res.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        for idx, c in enumerate(sorted(res["cluster_k2"].unique())):
            sub = res[res["cluster_k2"] == c]
            ax.scatter(
                sub["pc1"], sub["pc2"], s=45,
                color=COLORS[idx % len(COLORS)], label="Cluster " + str(c)
            )
        if id_col:
            for _, row in res.iterrows():
                ax.annotate(
                    str(row[id_col]), (row["pc1"], row["pc2"]),
                    fontsize=8, xytext=(3, 3), textcoords="offset points"
                )
        ax.set_title("K-Means result (k=2) - PCA 2D")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k2.png"), dpi=150)
        plt.close()


def plot_cluster_counts():
    sum5_path = os.path.join(OUT_DIR, "cluster_summary_k5.csv")
    if not os.path.exists(sum5_path):
        return

    s5 = pd.read_csv(sum5_path)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(s5["cluster_k5"].astype(str), s5["count"], color="tab:blue")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.2, str(int(h)), ha="center", fontsize=9)
    ax.set_xlabel("Cluster (k=5)")
    ax.set_ylabel("Number of channels")
    ax.set_title("Channel count per cluster (k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_counts_k5.png"), dpi=150)
    plt.close()


def plot_evaluation():
    ev_path = os.path.join(OUT_DIR, "evaluation.csv")
    if not os.path.exists(ev_path):
        return

    ev = pd.read_csv(ev_path)
    metrics = [c for c in ["silhouette", "davies_bouldin"] if c in ev.columns]
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 0.01,
                str(round(v, 3)), ha="center", fontsize=8
            )
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_title("Clustering internal evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "6_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    best_path = os.path.join(OUT_DIR, "tuning_best_per_k.csv")
    if not os.path.exists(best_path):
        return

    best = pd.read_csv(best_path)
    metrics = [c for c in ["silhouette", "davies_bouldin"] if c in best.columns]
    if not metrics:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]

    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j % len(COLORS)], label=scaler)
        axes[i].set_title(m + " by scaler and k")
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()

    plt.suptitle("Tuning: effect of scaler and k")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    tune_path = os.path.join(OUT_DIR, "tuning_result.csv")
    if not os.path.exists(tune_path):
        return

    t = pd.read_csv(tune_path)
    t = t[(t["scaler"] == "standard") & (t["k"] == 5)]
    if t.empty:
        return

    params = ["init", "n_init", "max_iter", "algorithm"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_title(p + " -> silhouette (higher better)")

    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st_path = os.path.join(OUT_DIR, "tuning_stability.csv")
    if not os.path.exists(st_path):
        return

    st = pd.read_csv(st_path)
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            if not sub.empty:
                groups.append(sub)
                names.append(init + "\nn_init=" + str(n_init))

    if not groups:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["silhouette"] for g in groups], tick_labels=names)
    axes[1].set_title("Silhouette over 10 random seeds (higher better)")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_cluster_counts()
    plot_evaluation()
    plot_tuning_scaler_k()
    plot_tuning_params()
    plot_tuning_stability()

    print("Saved all figures in folder:", FIG_DIR)
