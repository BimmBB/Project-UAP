# src/4_evaluate_all.py
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_first(paths: list[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _report_to_row(prefix: str, report: dict) -> dict:
    # report = output_dict dari sklearn classification_report
    return {
        f"{prefix}_accuracy": report.get("accuracy"),
        f"{prefix}_macro_f1": (report.get("macro avg", {}) or {}).get("f1-score"),
        f"{prefix}_weighted_f1": (report.get("weighted avg", {}) or {}).get("f1-score"),
        f"{prefix}_precision_1": (report.get("1", {}) or {}).get("precision"),
        f"{prefix}_recall_1": (report.get("1", {}) or {}).get("recall"),
        f"{prefix}_f1_1": (report.get("1", {}) or {}).get("f1-score"),
        f"{prefix}_precision_0": (report.get("0", {}) or {}).get("precision"),
        f"{prefix}_recall_0": (report.get("0", {}) or {}).get("recall"),
        f"{prefix}_f1_0": (report.get("0", {}) or {}).get("f1-score"),
    }


def _find_best_threshold(y_true: np.ndarray, proba_1: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (proba_1 >= t).astype(int)
        rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        f1 = rep["1"]["f1-score"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _load_any_pickle(path: Path):
    # joblib kadang, pickle kadang. Kita coba pickle dulu.
    with path.open("rb") as f:
        return pickle.load(f)


def _tabnet_transform(pre, X_df: pd.DataFrame) -> np.ndarray:
    """
    Handle 2 jenis:
    1) pre punya method .transform (sklearn)
    2) pre adalah dict: {num_cols, cat_cols, num_imputer, scaler, cat_imputer, ord_enc}
    """
    # sklearn-style
    if hasattr(pre, "transform"):
        X = pre.transform(X_df)
        return np.asarray(X, dtype=np.float32)

    # dict-style (punya kamu)
    if isinstance(pre, dict):
        num_cols = list(pre.get("num_cols", []))
        cat_cols = list(pre.get("cat_cols", []))

        num_imputer = pre.get("num_imputer")
        scaler = pre.get("scaler")
        cat_imputer = pre.get("cat_imputer")
        ord_enc = pre.get("ord_enc")

        if num_imputer is None or scaler is None:
            raise ValueError("Preprocessor dict TabNet tidak lengkap (num_imputer/scaler missing).")

        # numeric
        Xn = num_imputer.transform(X_df[num_cols])
        Xn = scaler.transform(Xn)

        # categorical (optional)
        if len(cat_cols) > 0:
            if cat_imputer is None or ord_enc is None:
                raise ValueError("Preprocessor dict TabNet tidak lengkap (cat_imputer/ord_enc missing).")
            Xc = cat_imputer.transform(X_df[cat_cols])
            Xc = ord_enc.transform(Xc)
            Xc = Xc + 1  # unknown -1 -> 0
        else:
            Xc = np.empty((len(X_df), 0), dtype=np.float32)

        X_all = np.concatenate([Xn, Xc], axis=1).astype(np.float32)
        return X_all

    raise TypeError("Format preprocessor TabNet tidak dikenali (bukan sklearn transformer & bukan dict).")


def _eval_tabnet(root: Path, tabnet_metrics_existing: Optional[dict]) -> Tuple[dict, float]:
    """
    Re-evaluate TabNet dari saved model + preprocessors.pkl + val/test.csv
    Return: format metrics standar (val/test punya report & cm)
    """
    from pytorch_tabnet.tab_model import TabNetClassifier

    splits_dir = root / "data" / "splits"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    target = "is_canceled"
    X_val = df_val.drop(columns=[target])
    y_val = df_val[target].astype(int).values
    X_test = df_test.drop(columns=[target])
    y_test = df_test[target].astype(int).values

    tabnet_dir = root / "models" / "tabnet"
    model_zip = tabnet_dir / "tabnet_classifier.zip"
    if not model_zip.exists():
        raise FileNotFoundError("models/tabnet/tabnet_classifier.zip tidak ditemukan.")

    pre_path = _find_first([
        tabnet_dir / "preprocessors.pkl",
        tabnet_dir / "preprocessor.pkl",
        tabnet_dir / "ord_encoder.pkl",
    ])
    if pre_path is None:
        raise FileNotFoundError("Preprocessor TabNet tidak ditemukan (preprocessors.pkl / preprocessor.pkl).")

    pre = _load_any_pickle(pre_path)

    clf = TabNetClassifier()
    clf.load_model(str(model_zip))

    Xv = _tabnet_transform(pre, X_val)
    Xt = _tabnet_transform(pre, X_test)

    pv = clf.predict_proba(Xv)[:, 1]
    pt = clf.predict_proba(Xt)[:, 1]

    # pakai threshold existing kalau ada, biar konsisten sama hasil training kamu
    if tabnet_metrics_existing and isinstance(tabnet_metrics_existing, dict) and "best_threshold" in tabnet_metrics_existing:
        best_t = float(tabnet_metrics_existing["best_threshold"])
    else:
        best_t = _find_best_threshold(y_val, pv)

    yv_pred = (pv >= best_t).astype(int)
    yt_pred = (pt >= best_t).astype(int)

    rep_val = classification_report(y_val, yv_pred, output_dict=True, zero_division=0)
    rep_test = classification_report(y_test, yt_pred, output_dict=True, zero_division=0)
    cm_val = confusion_matrix(y_val, yv_pred).tolist()
    cm_test = confusion_matrix(y_test, yt_pred).tolist()

    out = {
        "best_threshold": best_t,
        "val": {"accuracy": rep_val["accuracy"], "report": rep_val, "confusion_matrix": cm_val},
        "test": {"accuracy": rep_test["accuracy"], "report": rep_test, "confusion_matrix": cm_test},
    }
    return out, best_t


def main():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    mlp_path = models_dir / "mlp_ohe" / "metrics_mlp.json"
    tabnet_path = models_dir / "tabnet" / "metrics_tabnet.json"
    ft_path = models_dir / "fttransformer" / "metrics_fttransformer.json"

    rows = []

    # ---- MLP ----
    if mlp_path.exists():
        m = _read_json(mlp_path)
        row = {"model": "MLP_OHE", "best_threshold": m.get("best_threshold")}
        # format MLP: val/test langsung report dict
        row.update(_report_to_row("val", m["val"]))
        row.update(_report_to_row("test", m["test"]))
        rows.append(row)
    else:
        print("[WARN] metrics_mlp.json tidak ditemukan:", mlp_path)

    # ---- TabNet ----
    tabnet_existing = None
    if tabnet_path.exists():
        tabnet_existing = _read_json(tabnet_path)
        # kalau sudah punya report dict lengkap, pakai langsung
        if isinstance(tabnet_existing.get("val"), dict) and "report" in tabnet_existing["val"]:
            row = {"model": "TabNet", "best_threshold": tabnet_existing.get("best_threshold")}
            row.update(_report_to_row("val", tabnet_existing["val"]["report"]))
            row.update(_report_to_row("test", tabnet_existing["test"]["report"]))
            rows.append(row)
        else:
            # re-evaluate dari saved zip + preprocessor
            try:
                m2, best_t = _eval_tabnet(root, tabnet_existing)
                row = {"model": "TabNet", "best_threshold": best_t}
                row.update(_report_to_row("val", m2["val"]["report"]))
                row.update(_report_to_row("test", m2["test"]["report"]))
                rows.append(row)

                # simpan metrics full biar next run gak evaluasi ulang
                (models_dir / "tabnet").mkdir(parents=True, exist_ok=True)
                (models_dir / "tabnet" / "metrics_tabnet_full.json").write_text(
                    json.dumps(m2, indent=2), encoding="utf-8"
                )
                print("[INFO] metrics_tabnet_full.json dibuat di models/tabnet/")
            except Exception as e:
                print("[WARN] Gagal re-evaluate TabNet otomatis:", repr(e))
                # fallback minimal
                row = {
                    "model": "TabNet",
                    "best_threshold": tabnet_existing.get("best_threshold"),
                    "val_accuracy": (tabnet_existing.get("val", {}) or {}).get("accuracy"),
                    "val_precision_1": (tabnet_existing.get("val", {}) or {}).get("precision"),
                    "val_recall_1": (tabnet_existing.get("val", {}) or {}).get("recall"),
                    "val_f1_1": (tabnet_existing.get("val", {}) or {}).get("f1"),
                    "test_accuracy": (tabnet_existing.get("test", {}) or {}).get("accuracy"),
                    "test_precision_1": (tabnet_existing.get("test", {}) or {}).get("precision"),
                    "test_recall_1": (tabnet_existing.get("test", {}) or {}).get("recall"),
                    "test_f1_1": (tabnet_existing.get("test", {}) or {}).get("f1"),
                }
                rows.append(row)
    else:
        print("[WARN] metrics_tabnet.json tidak ditemukan:", tabnet_path)

    # ---- FTTransformer ----
    if ft_path.exists():
        m = _read_json(ft_path)
        row = {"model": "FTTransformer", "best_threshold": m.get("best_threshold")}
        row.update(_report_to_row("val", m["val"]["report"]))
        row.update(_report_to_row("test", m["test"]["report"]))
        rows.append(row)
    else:
        print("[WARN] metrics_fttransformer.json tidak ditemukan:", ft_path)

    if not rows:
        raise SystemExit("[ERROR] Tidak ada metrics yang bisa dibaca.")

    df = pd.DataFrame(rows)

    preferred = [
        "model", "best_threshold",
        "val_accuracy", "val_macro_f1", "val_weighted_f1",
        "val_precision_1", "val_recall_1", "val_f1_1",
        "test_accuracy", "test_macro_f1", "test_weighted_f1",
        "test_precision_1", "test_recall_1", "test_f1_1",
        "val_precision_0", "val_recall_0", "val_f1_0",
        "test_precision_0", "test_recall_0", "test_f1_0",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols]

    out_csv = figures_dir / "metrics_summary.csv"
    df.to_csv(out_csv, index=False)

    out_md = reports_dir / "metrics_summary.md"
    try:
        out_md.write_text(df.round(4).to_markdown(index=False), encoding="utf-8")
    except Exception:
        out_md.write_text(df.round(4).to_string(index=False), encoding="utf-8")

    print("\n✅ Selesai. Ringkasan metrik tersimpan:")
    print(" -", out_csv)
    print(" -", out_md)
    print("\nPreview:")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
