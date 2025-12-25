from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils import RAW_DIR, SPLITS_DIR, ensure_dir, assert_exists

SEED = 42


def main():
    # --- Paths
    raw_path = RAW_DIR / "hotel_bookings.csv"
    assert_exists(
        raw_path,
        hint="Pastikan file ada di: data/raw/hotel_bookings.csv (sesuai struktur foldermu).",
    )

    ensure_dir(SPLITS_DIR)

    # --- Load
    df = pd.read_csv(raw_path)

    # --- Target
    if "is_canceled" not in df.columns:
        raise ValueError("Kolom target 'is_canceled' tidak ada di dataset.")

    # --- Hindari leakage (kolom yang berisi info setelah outcome terjadi)
    leak_cols = [c for c in ["reservation_status", "reservation_status_date"] if c in df.columns]
    df = df.drop(columns=leak_cols, errors="ignore")

    # Rapikan target
    df["is_canceled"] = df["is_canceled"].astype(int)

    # Buang duplikat bila ada
    df = df.drop_duplicates().reset_index(drop=True)

    # --- Split 70/15/15 (stratify)
    y = df["is_canceled"]
    X = df.drop(columns=["is_canceled"])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    # dari 30% sisa -> val 15% dan test 15% (jadi split 50:50 dari temp)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    train_df = X_train.copy()
    train_df["is_canceled"] = y_train.values

    val_df = X_val.copy()
    val_df["is_canceled"] = y_val.values

    test_df = X_test.copy()
    test_df["is_canceled"] = y_test.values

    # --- Save
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    test_path = SPLITS_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # --- Print summary
    def rate(s):  # cancellation rate
        return float(np.mean(s))

    print("✅ Selesai split dataset")
    print(f"Train: {train_df.shape} | cancel_rate={rate(train_df['is_canceled']):.3f}")
    print(f"Val  : {val_df.shape}   | cancel_rate={rate(val_df['is_canceled']):.3f}")
    print(f"Test : {test_df.shape}  | cancel_rate={rate(test_df['is_canceled']):.3f}")
    print("\nOutput tersimpan di:")
    print(f"- {train_path}")
    print(f"- {val_path}")
    print(f"- {test_path}")


if __name__ == "__main__":
    main()
