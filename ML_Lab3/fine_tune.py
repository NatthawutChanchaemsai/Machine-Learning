from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score
from decision_tree import build_decision_tree


def tune_decision_tree(
    X_train,
    y_train,
    X_val,
    y_val,
    csv_out: str = "result_csv/tuning_results.csv",
    random_state: int = 42,
):
    criteria = ["gini", "entropy"]
    depths = [6, 10, 14]
    leaves = [2, 5, 10]
    total = len(criteria) * len(depths) * len(leaves)

    records = []
    best_model = None
    best_params = {}
    best_score = -1.0
    step = 0

    for criterion in criteria:
        for max_depth in depths:
            for min_samples_leaf in leaves:
                step += 1
                model = build_decision_tree(
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    random_state=random_state,
                )
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                macro_f1 = f1_score(y_val, preds, average="macro", zero_division=0)

                records.append(
                    {
                        "criterion": criterion,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                        "val_macro_f1": macro_f1,
                    }
                )
                print(
                    f"[{step}/{total}] criterion={criterion}, depth={max_depth}, "
                    f"leaf={min_samples_leaf} -> val_macro_f1={macro_f1:.4f}",
                    flush=True,
                )

                if macro_f1 > best_score:
                    best_score = macro_f1
                    best_model = model
                    best_params = {
                        "criterion": criterion,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                    }

    out_file = Path(csv_out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).sort_values("val_macro_f1", ascending=False).to_csv(
        out_file, index=False
    )
    return best_model, best_params, best_score