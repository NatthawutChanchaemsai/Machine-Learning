import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def prepare_features_target(df: pd.DataFrame, target_col=None):
    work = df.copy()
    work.columns = [str(c) for c in work.columns]
    col = str(target_col) if target_col is not None else work.columns[-1]

    feature_df = work.drop(columns=[col]).select_dtypes(include=[np.number]).copy()
    feature_df.columns = [f"f_{i}" for i in range(feature_df.shape[1])]
    y = pd.to_numeric(work[col], errors="coerce").round().astype(int).reset_index(drop=True)
    return feature_df.reset_index(drop=True), y


def preprocess_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    val_size: float = 0.2,
):
    X_full, y_full = prepare_features_target(train_df)
    imputer = SimpleImputer(strategy="median")

    if test_df is not None:
        X_test_raw, y_test = prepare_features_target(test_df)
        common_cols = [c for c in X_full.columns if c in X_test_raw.columns]
        X_full = X_full[common_cols]
        X_test_raw = X_test_raw[common_cols]

        X_train, X_val, y_train, y_val = train_test_split(
            X_full,
            y_full,
            test_size=val_size,
            stratify=y_full,
            random_state=RANDOM_STATE,
        )
        X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=common_cols)
        X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=common_cols)
        X_test_imp = pd.DataFrame(imputer.transform(X_test_raw), columns=common_cols)
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_full,
            y_full,
            test_size=0.3,
            stratify=y_full,
            random_state=RANDOM_STATE,
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=RANDOM_STATE,
        )
        X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_full.columns)
        X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=X_full.columns)
        X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_full.columns)

    return (
        X_train_imp,
        y_train.reset_index(drop=True),
        X_val_imp,
        y_val.reset_index(drop=True),
        X_test_imp,
        y_test.reset_index(drop=True),
        imputer,
    )