from pathlib import Path
from decision_tree import save_model_bundle
from dt_test import evaluate_model
from fine_tune import tune_decision_tree
from load_data import load_ecg_data
from plot_data import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_sample_waveforms,
)
from preprocess import preprocess_datasets


def main():
    base_dir = Path(__file__).resolve().parent
    train_path = str(base_dir / "data" / "mitbih_train.csv")
    test_path = str(base_dir / "data" / "mitbih_test.csv")

    print("[1/5] Loading ECG dataset...", flush=True)
    train_df, test_df = load_ecg_data(train_path, test_path)
    print(
        f"Loaded train={train_df.shape}, "
        f"test={None if test_df is None else test_df.shape}",
        flush=True,
    )

    print("[2/5] Preprocessing & splitting...", flush=True)
    X_train, y_train, X_val, y_val, X_test, y_test, imputer = preprocess_datasets(
        train_df, test_df
    )

    plot_dir = base_dir / "result_plot"
    csv_dir = base_dir / "result_csv"
    model_dir = base_dir / "model"

    print("[3/5] Plotting EDA charts...", flush=True)
    plot_class_distribution(y_train, str(plot_dir / "class_distribution.png"))
    plot_sample_waveforms(X_train, y_train, str(plot_dir / "sample_waveforms.png"))

    print("[4/5] Tuning Decision Tree...", flush=True)
    best_model, best_params, best_f1 = tune_decision_tree(
        X_train,
        y_train,
        X_val,
        y_val,
        csv_out=str(csv_dir / "tuning_results.csv"),
    )
    print(f"Best params: {best_params} | Val Macro F1: {best_f1:.4f}", flush=True)

    model_path = model_dir / "ecg_decision_tree.joblib"
    save_model_bundle(best_model, imputer, X_train.columns, str(model_path))

    print("[5/5] Evaluating on test set...", flush=True)
    acc, cm, _ = evaluate_model(
        best_model, X_test, y_test, report_csv=str(csv_dir / "test_report.csv")
    )
    plot_confusion_matrix(cm, str(plot_dir / "confusion_matrix.png"))
    plot_feature_importance(
        best_model, X_train.columns, str(plot_dir / "feature_importance.png")
    )

    print(f"Done! Test Accuracy: {acc:.4f}", flush=True)
    print(f"Saved model -> {model_path}", flush=True)
    print(f"Saved CSVs  -> {csv_dir}", flush=True)
    print(f"Saved plots -> {plot_dir}", flush=True)


if __name__ == "__main__":
    main()