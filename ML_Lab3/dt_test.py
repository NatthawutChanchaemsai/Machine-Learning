from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(model, X_test, y_test, report_csv: str = "result_csv/test_report.csv"):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    report_dict = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report_dict).transpose()

    out_file = Path(report_csv)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(out_file)

    return acc, cm, report_df