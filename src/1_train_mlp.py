# src/1_train_mlp.py
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf


# =========================
# Path setup
# =========================
ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models" / "mlp_ohe"
FIG_DIR = ROOT / "reports" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Helpers
# =========================
def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    test_path = SPLITS_DIR / "test.csv"

    for p in [train_path, val_path, test_path]:
        if not p.exists():
            raise FileNotFoundError(f"Tidak ketemu: {p} (pastikan sudah run src/prepare_data.py)")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    return df_train, df_val, df_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # kompatibel untuk sklearn versi lama/baru
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_mlp(input_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(input_dim,), name="input")

    x = tf.keras.layers.Dense(256)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.30)(x)

    x = tf.keras.layers.Dense(128)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prob")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mlp_ohe")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def compute_best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    # pilih threshold yang memaksimalkan F1 pada validation
    precision, recall, thr = precision_recall_curve(y_true, proba)
    f1 = (2 * precision * recall) / (precision + recall + 1e-9)

    # thr panjangnya = len(precision)-1, jadi sesuaikan
    if len(thr) == 0:
        return 0.5

    best_idx = int(np.argmax(f1[1:]))  # skip f1[0] (tidak punya threshold)
    best_thr = float(thr[best_idx])
    return best_thr


def plot_loss_acc(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history.get("loss", []), label="train_loss")
    plt.plot(epochs, history.get("val_loss", []), label="val_loss")
    plt.plot(epochs, history.get("accuracy", []), label="train_acc")
    plt.plot(epochs, history.get("val_accuracy", []), label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Loss & Accuracy - MLP (Train vs Val)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_cm(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_true, y_pred))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, values_format="d", colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


# =========================
# Main
# =========================
def main():
    TARGET = "is_canceled"  # kolom target di hotel_bookings

    df_train, df_val, df_test = load_splits()

    if TARGET not in df_train.columns:
        raise ValueError(
            f"Kolom target '{TARGET}' tidak ada. Kolom yang ada: {df_train.columns.tolist()}"
        )

    # split X/y
    X_train = df_train.drop(columns=[TARGET])
    y_train = df_train[TARGET].astype(int).to_numpy()

    X_val = df_val.drop(columns=[TARGET])
    y_val = df_val[TARGET].astype(int).to_numpy()

    X_test = df_test.drop(columns=[TARGET])
    y_test = df_test[TARGET].astype(int).to_numpy()

    print("Dataset:")
    print(f"Train: {X_train.shape} | cancel_rate={y_train.mean():.3f}")
    print(f"Val  : {X_val.shape} | cancel_rate={y_val.mean():.3f}")
    print(f"Test : {X_test.shape} | cancel_rate={y_test.mean():.3f}")

    # preprocessing
    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    # pastikan float32 biar TF lebih ringan
    X_train_p = np.asarray(X_train_p, dtype=np.float32)
    X_val_p = np.asarray(X_val_p, dtype=np.float32)
    X_test_p = np.asarray(X_test_p, dtype=np.float32)

    print(f"After preprocessing: X_train={X_train_p.shape} | X_val={X_val_p.shape}")

    # class_weight (biar tidak selalu prediksi 0)
    classes = np.array([0, 1])
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {0: float(cw[0]), 1: float(cw[1])}
    print("class_weight:", class_weight)

    # model
    model = build_mlp(input_dim=X_train_p.shape[1])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    history = model.fit(
        X_train_p,
        y_train,
        validation_data=(X_val_p, y_val),
        epochs=50,
        batch_size=256,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # simpan history
    hist_df = pd.DataFrame(history.history)
    hist_path = MODEL_DIR / "history_mlp.csv"
    hist_df.to_csv(hist_path, index=False)

    # cari threshold terbaik dari validation
    proba_val = model.predict(X_val_p, verbose=0).ravel()
    best_thr = compute_best_threshold(y_val, proba_val)
    (MODEL_DIR / "best_threshold.txt").write_text(str(best_thr), encoding="utf-8")
    print(f"Best threshold (from Val, F1): {best_thr:.4f}")

    # evaluasi val
    y_pred_val = (proba_val >= best_thr).astype(int)
    report_val = classification_report(y_val, y_pred_val, output_dict=True)
    print("\n=== Classification Report (VAL) ===")
    print(classification_report(y_val, y_pred_val))

    # evaluasi test
    proba_test = model.predict(X_test_p, verbose=0).ravel()
    y_pred_test = (proba_test >= best_thr).astype(int)
    report_test = classification_report(y_test, y_pred_test, output_dict=True)
    print("\n=== Classification Report (TEST) ===")
    print(classification_report(y_test, y_pred_test))

    # simpan report json
    metrics = {
        "best_threshold": best_thr,
        "val": report_val,
        "test": report_test,
    }
    (MODEL_DIR / "metrics_mlp.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # plot loss & acc
    plot_loss_acc(history.history, FIG_DIR / "mlp_loss_acc.png")

    # plot confusion matrix
    plot_cm(y_val, y_pred_val, "Confusion Matrix (MLP) - Validation", FIG_DIR / "cm_mlp_val.png")
    plot_cm(y_test, y_pred_test, "Confusion Matrix (MLP) - Test", FIG_DIR / "cm_mlp_test.png")

    # simpan model + preprocessor
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor_ohe.pkl")
    model.save(MODEL_DIR / "mlp_model.keras")

    print("\n✅ Selesai. Output tersimpan:")
    print(f"- {MODEL_DIR / 'preprocessor_ohe.pkl'}")
    print(f"- {MODEL_DIR / 'mlp_model.keras'}")
    print(f"- {MODEL_DIR / 'history_mlp.csv'}")
    print(f"- {MODEL_DIR / 'metrics_mlp.json'}")
    print(f"- {FIG_DIR / 'mlp_loss_acc.png'}")
    print(f"- {FIG_DIR / 'cm_mlp_val.png'}")
    print(f"- {FIG_DIR / 'cm_mlp_test.png'}")


if __name__ == "__main__":
    main()
