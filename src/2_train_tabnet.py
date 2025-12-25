from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

import torch
from pytorch_tabnet.pretraining import TabNetPretrainer
from pytorch_tabnet.tab_model import TabNetClassifier

from utils import (
    ROOT, SPLITS_DIR, MODELS_DIR, FIGURES_DIR,
    ensure_dir, save_pickle, save_json, plot_confusion_matrix
)


TARGET_COL = "is_canceled"
SEED = 42


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits():
    train_path = SPLITS_DIR / "train.csv"
    val_path = SPLITS_DIR / "val.csv"
    test_path = SPLITS_DIR / "test.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    return train_df, val_df, test_df


def split_xy(df: pd.DataFrame):
    y = df[TARGET_COL].astype(int).values
    X = df.drop(columns=[TARGET_COL])
    return X, y


def get_col_types(X: pd.DataFrame):
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def fit_preprocessors(X_train: pd.DataFrame, num_cols, cat_cols):
    # numeric
    num_imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    # categorical
    cat_imputer = SimpleImputer(strategy="most_frequent")
    # unknown_value=-1 nanti kita shift +1 supaya unknown jadi 0
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    # fit numeric
    Xn = num_imputer.fit_transform(X_train[num_cols])
    Xn = scaler.fit_transform(Xn)

    # fit categorical
    Xc = cat_imputer.fit_transform(X_train[cat_cols]) if len(cat_cols) > 0 else np.empty((len(X_train), 0))
    if len(cat_cols) > 0:
        Xc = ord_enc.fit_transform(Xc)
        Xc = Xc + 1  # unknown:-1 -> 0, category 0->1 dst.
    else:
        Xc = np.empty((len(X_train), 0))

    return num_imputer, scaler, cat_imputer, ord_enc


def transform_features(X: pd.DataFrame, num_cols, cat_cols, num_imputer, scaler, cat_imputer, ord_enc):
    # numeric
    Xn = num_imputer.transform(X[num_cols])
    Xn = scaler.transform(Xn)

    # categorical
    if len(cat_cols) > 0:
        Xc = cat_imputer.transform(X[cat_cols])
        Xc = ord_enc.transform(Xc)
        Xc = Xc + 1
    else:
        Xc = np.empty((len(X), 0))

    X_all = np.concatenate([Xn, Xc], axis=1).astype(np.float32)
    return X_all


def choose_best_threshold(y_true, y_prob):
    # cari threshold terbaik berdasar F1 di validation
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def history_to_dict(h):
    """
    pytorch-tabnet kadang:
    - dict langsung
    - object History yang punya .history (dict)
    """
    if h is None:
        return None
    if isinstance(h, dict):
        return h
    if hasattr(h, "history") and isinstance(h.history, dict):
        return h.history
    try:
        d = dict(h)
        if isinstance(d, dict) and len(d) > 0:
            return d
    except Exception:
        pass
    return None


def plot_tabnet_loss_acc(history: dict, out_path: Path):
    """
    Buat plot Loss dan Accuracy (kalau ada).
    Kalau accuracy tidak ada, plot loss + metric val_0_*
    """
    if not isinstance(history, dict) or len(history) == 0:
        print("[WARN] History kosong, plot tidak dibuat.")
        return

    # loss biasanya ada
    loss = history.get("loss")

    # cari metric valid accuracy
    possible_metrics = [
        "valid_accuracy", "val_0_accuracy",
        "valid_auc", "val_0_auc",
        "valid_logloss", "val_0_logloss"
    ]
    metric_key = None
    for k in possible_metrics:
        if k in history:
            metric_key = k
            break

    # fallback: cari key yang diawali val_0_
    if metric_key is None:
        for k in history.keys():
            if isinstance(k, str) and k.startswith("val_0_"):
                metric_key = k
                break

    ensure_dir(out_path.parent)
    import matplotlib.pyplot as plt

    plt.figure()
    if loss is not None:
        plt.plot(loss, label="train_loss")

    if metric_key is not None:
        plt.plot(history[metric_key], label=metric_key)

    plt.title("Loss / Metric - TabNet (Train vs Val)")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    set_seed(SEED)

    # folders
    tabnet_dir = ensure_dir(MODELS_DIR / "tabnet")
    figs_dir = ensure_dir(FIGURES_DIR)

    train_df, val_df, test_df = load_splits()
    X_train_df, y_train = split_xy(train_df)
    X_val_df, y_val = split_xy(val_df)
    X_test_df, y_test = split_xy(test_df)

    num_cols, cat_cols = get_col_types(X_train_df)

    # preprocess fit/transform
    num_imputer, scaler, cat_imputer, ord_enc = fit_preprocessors(X_train_df, num_cols, cat_cols)

    X_train = transform_features(X_train_df, num_cols, cat_cols, num_imputer, scaler, cat_imputer, ord_enc)
    X_val = transform_features(X_val_df, num_cols, cat_cols, num_imputer, scaler, cat_imputer, ord_enc)
    X_test = transform_features(X_test_df, num_cols, cat_cols, num_imputer, scaler, cat_imputer, ord_enc)

    # cat indices & dims
    n_num = len(num_cols)
    n_cat = len(cat_cols)
    cat_idxs = list(range(n_num, n_num + n_cat))

    cat_dims = []
    if n_cat > 0:
        # ord_enc.categories_ list per kolom, +1 untuk unknown(0)
        for cats in ord_enc.categories_:
            cat_dims.append(int(len(cats) + 1))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device = {device}")
    print(f"[INFO] Num cols={len(num_cols)} | Cat cols={len(cat_cols)}")

    # ======================
    # 1) UNSUPERVISED PRETRAIN
    # ======================
    pretrainer = TabNetPretrainer(
        cat_idxs=cat_idxs if n_cat > 0 else [],
        cat_dims=cat_dims if n_cat > 0 else [],
        cat_emb_dim=8,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=1e-2),
        mask_type="entmax",
        seed=SEED,
        device_name=device,
    )

    pretrainer.fit(
        X_train=X_train,
        eval_set=[X_val],
        max_epochs=30,
        patience=10,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
    )

    pretrainer_path = tabnet_dir / "tabnet_pretrainer"
    pretrainer.save_model(str(pretrainer_path))

    # ======================
    # 2) SUPERVISED TRAIN
    # ======================
    clf = TabNetClassifier(
        cat_idxs=cat_idxs if n_cat > 0 else [],
        cat_dims=cat_dims if n_cat > 0 else [],
        cat_emb_dim=8,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        seed=SEED,
        device_name=device,
    )

    clf.fit(
        X_train=X_train,
        y_train=y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_name=["train", "valid"],
        eval_metric=["accuracy"],
        max_epochs=200,
        patience=30,
        batch_size=1024,
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
        from_unsupervised=pretrainer,
    )

    clf_path = tabnet_dir / "tabnet_classifier"
    clf.save_model(str(clf_path))

    # ======================
    # SAVE PREPROCESSORS + META + HISTORY
    # ======================
    preprocessors = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_imputer": num_imputer,
        "scaler": scaler,
        "cat_imputer": cat_imputer,
        "ord_enc": ord_enc,
        "cat_idxs": cat_idxs,
        "cat_dims": cat_dims,
    }
    save_pickle(preprocessors, tabnet_dir / "preprocessors.pkl")

    hist_dict = history_to_dict(getattr(clf, "history", None))
    if hist_dict is not None:
        save_json(hist_dict, tabnet_dir / "history_tabnet.json")

    # ======================
    # EVALUATION (VAL/TEST) + THRESHOLD
    # ======================
    val_prob = clf.predict_proba(X_val)[:, 1]
    test_prob = clf.predict_proba(X_test)[:, 1]

    best_t, best_f1 = choose_best_threshold(y_val, val_prob)
    print(f"[INFO] Best threshold (VAL) = {best_t:.2f} | best_f1={best_f1:.4f}")

    val_pred = (val_prob >= best_t).astype(int)
    test_pred = (test_prob >= best_t).astype(int)

    report_val = classification_report(y_val, val_pred, digits=4, output_dict=False)
    report_test = classification_report(y_test, test_pred, digits=4, output_dict=False)

    print("\n=== Classification Report (VAL) ===")
    print(report_val)
    print("\n=== Classification Report (TEST) ===")
    print(report_test)

    cm_val = confusion_matrix(y_val, val_pred)
    cm_test = confusion_matrix(y_test, test_pred)

    plot_confusion_matrix(cm_val, "Confusion Matrix (TabNet) - Validation", figs_dir / "cm_tabnet_val.png")
    plot_confusion_matrix(cm_test, "Confusion Matrix (TabNet) - Test", figs_dir / "cm_tabnet_test.png")

    # save metrics json ringkas
    metrics = {
        "best_threshold": best_t,
        "val_cm": cm_val.tolist(),
        "test_cm": cm_test.tolist(),
        "val_report_text": report_val,
        "test_report_text": report_test,
    }
    save_json(metrics, tabnet_dir / "metrics_tabnet.json")

    meta = {
        "target": TARGET_COL,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_idxs": cat_idxs,
        "cat_dims": cat_dims,
        "best_threshold": best_t,
        "history_available": hist_dict is not None,
    }
    save_pickle(meta, tabnet_dir / "meta.pkl")

    # ======================
    # PLOT LOSS/ACC (if history exists)
    # ======================
    if hist_dict is not None:
        plot_tabnet_loss_acc(hist_dict, figs_dir / "tabnet_loss_acc.png")
        print(f"[OK] tabnet_loss_acc.png dibuat di: {figs_dir / 'tabnet_loss_acc.png'}")
    else:
        print("[WARN] History tidak ada, tabnet_loss_acc.png tidak dibuat.")

    print("[DONE] Training & evaluasi TabNet selesai.")


if __name__ == "__main__":
    main()
