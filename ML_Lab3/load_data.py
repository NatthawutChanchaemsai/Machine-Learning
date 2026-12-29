from pathlib import Path
import pandas as pd


def _detect_header(csv_path: Path) -> int | None:
    first_line = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    first_token = first_line.split(",")[0].strip().strip('"')
    try:
        float(first_token)
        return None
    except ValueError:
        return 0


def load_ecg_data(train_path: str, test_path: str | None = None):
    train_file = Path(train_path)
    if not train_file.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ {train_file}")

    header_arg = _detect_header(train_file)
    train_df = pd.read_csv(train_file, header=header_arg)

    test_df = None
    if test_path:
        test_file = Path(test_path)
        if test_file.exists():
            test_df = pd.read_csv(test_file, header=_detect_header(test_file))

    return train_df, test_df