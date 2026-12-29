from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_class_distribution(y: pd.Series, out_path: str):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    pd.Series(y).value_counts().sort_index().plot(kind="bar")
    plt.title("ECG Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()


def plot_sample_waveforms(X: pd.DataFrame, y: pd.Series, out_path: str, n_samples: int = 3):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    X_arr = X.to_numpy()
    y_arr = pd.Series(y).reset_index(drop=True).to_numpy()
    classes = sorted(set(y_arr))

    plt.figure(figsize=(10, 4))
    for c in classes[:5]:
        idx = np.flatnonzero(y_arr == c)
        if len(idx) == 0:
            continue
        for k in range(min(n_samples, len(idx))):
            row = X_arr[idx[k]]
            label = f"Class {c}" if k == 0 else None
            plt.plot(row[: min(len(row), 187)], label=label, alpha=0.85)
    plt.title("Sample ECG Waveforms by Class")
    plt.xlabel("Time Step")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, out_path: str):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Decision Tree Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, out_path: str, top_n: int = 15):
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    imp = (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(top_n)
    )
    plt.figure(figsize=(10, 5))
    imp.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_n} Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()