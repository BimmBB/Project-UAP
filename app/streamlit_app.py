from __future__ import annotations

import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# --- Optional deps (biar app tetap bisa jalan meski salah satu belum kepasang)
try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None  # type: ignore

try:
    import tensorflow as tf
except Exception:  # pragma: no cover
    tf = None  # type: ignore

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
except Exception:  # pragma: no cover
    TabNetClassifier = None  # type: ignore


# =========================
# Paths
# =========================
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports" / "figures"

MLP_DIR = MODELS_DIR / "mlp_ohe"
TABNET_DIR = MODELS_DIR / "tabnet"
FTT_DIR = MODELS_DIR / "fttransformer"


# =========================
# Utils
# =========================
def read_text_float(p: Path, default: float = 0.5) -> float:
    try:
        return float(p.read_text(encoding="utf-8").strip())
    except Exception:
        return default


def safe_load_pickle(path: Path) -> Any:
    """
    Load pkl robustly. Tries joblib first (if available), then pickle.
    """
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return pickle.load(f, fix_imports=True, encoding="latin1")


def align_columns_exact(df: pd.DataFrame, expected_cols: List[str]) -> pd.DataFrame:
    """
    df dengan kolom persis expected_cols:
    - drop extra
    - add missing as NaN
    - order sesuai training
    """
    return df.reindex(columns=expected_cols)


def read_csv_limited(uploaded_file, nrows: int) -> pd.DataFrame:
    """
    Aman untuk CSV besar: baca cuma nrows baris.
    """
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    return pd.read_csv(uploaded_file, nrows=nrows, low_memory=False)


def drop_target_if_exists(df: pd.DataFrame, target_col: str = "is_canceled") -> pd.DataFrame:
    if target_col in df.columns:
        return df.drop(columns=[target_col])
    return df


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# =========================
# MLP Bundle
# =========================
@dataclass
class MLPBundle:
    preprocessor: Any
    model: Any
    threshold: float
    expected_cols: List[str]


@st.cache_resource(show_spinner=False)
def load_mlp_bundle() -> MLPBundle:
    if tf is None:
        raise RuntimeError("TensorFlow tidak terpasang. Install tensorflow untuk pakai MLP.")

    pre_p = MLP_DIR / "preprocessor_ohe.pkl"
    model_p = MLP_DIR / "mlp_model.keras"
    thr_p = MLP_DIR / "best_threshold.txt"

    pre = safe_load_pickle(pre_p)
    model = tf.keras.models.load_model(model_p)

    expected_cols: List[str] = []
    if hasattr(pre, "feature_names_in_"):
        expected_cols = list(pre.feature_names_in_)

    threshold = read_text_float(thr_p, default=0.5)
    return MLPBundle(preprocessor=pre, model=model, threshold=threshold, expected_cols=expected_cols)


def predict_mlp_proba(bundle: MLPBundle, df_raw: pd.DataFrame, batch_size: int = 2048) -> np.ndarray:
    df = drop_target_if_exists(df_raw)

    if bundle.expected_cols:
        df = align_columns_exact(df, bundle.expected_cols)

    X = bundle.preprocessor.transform(df)
    if hasattr(X, "toarray"):
        X = X.toarray()

    X = np.asarray(X, dtype=np.float32)
    proba = bundle.model.predict(X, batch_size=batch_size, verbose=0).reshape(-1)
    return np.asarray(proba, dtype=np.float32)


# =========================
# TabNet Bundle
# =========================
@dataclass
class TabNetBundle:
    model: Any
    threshold: float
    preprocessor: Optional[Any]
    meta: Optional[Dict[str, Any]]
    expected_cols: List[str]


@st.cache_resource(show_spinner=False)
def load_tabnet_bundle() -> TabNetBundle:
    if TabNetClassifier is None:
        raise RuntimeError("pytorch-tabnet tidak terpasang. Install pytorch-tabnet untuk pakai TabNet.")

    zip_p = TABNET_DIR / "tabnet_classifier.zip"
    pre_p = TABNET_DIR / "preprocessors.pkl"
    meta_p = TABNET_DIR / "meta.pkl"

    model = TabNetClassifier()
    model.load_model(str(zip_p))

    pre = None
    if pre_p.exists():
        pre = safe_load_pickle(pre_p)

    meta: Optional[Dict[str, Any]] = None
    if meta_p.exists():
        meta_obj = safe_load_pickle(meta_p)
        if isinstance(meta_obj, dict):
            meta = meta_obj

    thr = 0.5
    thr_txt = TABNET_DIR / "best_threshold.txt"
    if thr_txt.exists():
        thr = read_text_float(thr_txt, 0.5)
    else:
        for cand in [TABNET_DIR / "metrics_tabnet_full.json", TABNET_DIR / "metrics_tabnet.json"]:
            if cand.exists():
                try:
                    d = json.loads(cand.read_text(encoding="utf-8"))
                    if "best_threshold" in d and d["best_threshold"] is not None:
                        thr = float(d["best_threshold"])
                        break
                except Exception:
                    pass

    expected_cols: List[str] = []
    if meta and "num_cols" in meta and "cat_cols" in meta:
        expected_cols = list(meta["num_cols"]) + list(meta["cat_cols"])
    elif pre is not None and hasattr(pre, "feature_names_in_"):
        expected_cols = list(pre.feature_names_in_)

    return TabNetBundle(
        model=model,
        threshold=thr,
        preprocessor=pre if hasattr(pre, "transform") else None,
        meta=meta,
        expected_cols=expected_cols,
    )


def _encode_tabnet_from_meta(df: pd.DataFrame, meta: Dict[str, Any]) -> np.ndarray:
    num_cols = list(meta.get("num_cols", []))
    cat_cols = list(meta.get("cat_cols", []))

    df = align_columns_exact(df, num_cols + cat_cols)

    X_num = df[num_cols].copy() if num_cols else pd.DataFrame(index=df.index)
    for c in X_num.columns:
        X_num[c] = pd.to_numeric(X_num[c], errors="coerce")
    X_num = X_num.fillna(0.0).to_numpy(dtype=np.float32) if num_cols else np.zeros((len(df), 0), dtype=np.float32)

    X_cat_list: List[np.ndarray] = []
    cat_maps = meta.get("cat_maps") or meta.get("category_maps") or None
    if isinstance(cat_maps, dict):
        for c in cat_cols:
            mp = cat_maps.get(c, {})
            arr = df[c].astype(str).map(mp).fillna(0).astype(int).to_numpy()
            X_cat_list.append(arr.reshape(-1, 1))
    else:
        for c in cat_cols:
            codes = df[c].astype("category").cat.codes.astype(int) + 1
            codes = codes.clip(lower=0).to_numpy()
            X_cat_list.append(codes.reshape(-1, 1))

    X_cat = np.concatenate(X_cat_list, axis=1).astype(np.int64) if cat_cols else np.zeros((len(df), 0), dtype=np.int64)
    X = np.concatenate([X_num, X_cat.astype(np.float32)], axis=1)
    return X


def predict_tabnet_proba(bundle: TabNetBundle, df_raw: pd.DataFrame) -> np.ndarray:
    df = drop_target_if_exists(df_raw)

    if bundle.expected_cols:
        df = align_columns_exact(df, bundle.expected_cols)

    if bundle.preprocessor is not None:
        X = bundle.preprocessor.transform(df)
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
    else:
        if bundle.meta is None:
            raise RuntimeError("TabNet: preprocessors.pkl tidak bisa dipakai dan meta.pkl tidak ada/invalid.")
        X = _encode_tabnet_from_meta(df, bundle.meta)

    proba = bundle.model.predict_proba(X)[:, 1].astype(np.float32)
    return proba


# =========================
# FTTransformer Model
# =========================
class FTTokenizer(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: List[int], d: int):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.num_weight = nn.Parameter(torch.randn(n_num, d) * 0.01) if n_num > 0 else nn.Parameter(torch.zeros(0, d))
        self.num_bias = nn.Parameter(torch.zeros(n_num, d)) if n_num > 0 else nn.Parameter(torch.zeros(0, d))
        self.cat_embeds = nn.ModuleList([nn.Embedding(int(card), d) for card in cat_cardinalities])

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        B = x_num.shape[0] if x_num is not None and x_num.ndim == 2 else x_cat.shape[0]
        tokens = [self.cls.expand(B, -1, -1)]

        if x_num is not None and x_num.numel() > 0:
            xn = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            tokens.append(xn)

        if x_cat is not None and x_cat.numel() > 0:
            embs = []
            for i, emb in enumerate(self.cat_embeds):
                embs.append(emb(x_cat[:, i]))
            xc = torch.stack(embs, dim=1)
            tokens.append(xc)

        return torch.cat(tokens, dim=1)


class FTTransformerModel(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: List[int], d: int, n_heads: int, n_layers: int,
                 ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.tokenizer = FTTokenizer(n_num=n_num, cat_cardinalities=cat_cardinalities, d=d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=d * ffn_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.head = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.tokenizer(x_num, x_cat)
        x = self.encoder(x)
        cls = x[:, 0, :]
        logits = self.head(cls).squeeze(-1)
        return logits


def _rebuild_head_from_state_dict(sd: Dict[str, torch.Tensor], d_token: int) -> nn.Sequential:
    head_idxs = set()
    for k in sd.keys():
        if k.startswith("head."):
            parts = k.split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                head_idxs.add(int(parts[1]))
    if not head_idxs:
        return nn.Sequential(nn.Linear(d_token, 1))

    max_i = max(head_idxs)
    modules: List[nn.Module] = []
    for i in range(0, max_i + 1):
        w_key = f"head.{i}.weight"
        b_key = f"head.{i}.bias"
        if w_key in sd:
            w = sd[w_key]
            if w.ndim == 2:
                out_f, in_f = w.shape
                modules.append(nn.Linear(in_f, out_f, bias=(b_key in sd)))
            elif w.ndim == 1:
                modules.append(nn.LayerNorm(w.shape[0], elementwise_affine=True))
            else:
                modules.append(nn.Linear(d_token, d_token))
        else:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


@dataclass
class FTTBundle:
    model: Any
    threshold: float
    meta: Dict[str, Any]
    preprocessor: Optional[Any]


@st.cache_resource(show_spinner=False)
def load_ftt_bundle() -> FTTBundle:
    if torch is None:
        raise RuntimeError("PyTorch tidak terpasang. Install torch untuk pakai FTTransformer.")

    meta_p = FTT_DIR / "meta.pkl"
    pre_p = FTT_DIR / "preprocessor.pkl"
    pt_p = FTT_DIR / "fttransformer_model.pt"
    thr_p = FTT_DIR / "best_threshold.txt"

    meta = safe_load_pickle(meta_p)
    if not isinstance(meta, dict):
        raise RuntimeError("meta.pkl FTTransformer harus berupa dict.")

    threshold = read_text_float(thr_p, default=0.5)

    pre = None
    if pre_p.exists():
        pre = safe_load_pickle(pre_p)

    ckpt = torch.load(pt_p, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and any(k.startswith("tokenizer.") for k in ckpt.keys()):
        sd = ckpt
    else:
        if hasattr(ckpt, "state_dict"):
            model_obj = ckpt
            model_obj.eval()
            return FTTBundle(model=model_obj, threshold=threshold, meta=meta, preprocessor=pre)
        raise RuntimeError("Format fttransformer_model.pt tidak dikenali.")

    num_cols = list(meta.get("num_cols", []))
    cat_cols = list(meta.get("cat_cols", []))
    cat_card = list(meta.get("cat_cardinalities", []))
    cfg = meta.get("config", {})
    d_token = int(cfg.get("d_token", 64))
    n_heads = int(cfg.get("n_heads", 8))
    n_layers = int(cfg.get("n_layers", 3))
    ffn_mult = int(cfg.get("ffn_mult", 4))
    dropout = float(cfg.get("dropout", 0.1))

    model = FTTransformerModel(
        n_num=len(num_cols),
        cat_cardinalities=cat_card,
        d=d_token,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_mult=ffn_mult,
        dropout=dropout,
    )
    model.head = _rebuild_head_from_state_dict(sd, d_token)

    model.load_state_dict(sd, strict=True)
    model.eval()
    return FTTBundle(model=model, threshold=threshold, meta=meta, preprocessor=pre)


def _encode_ftt_from_meta(df: pd.DataFrame, meta: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    num_cols = list(meta.get("num_cols", []))
    cat_cols = list(meta.get("cat_cols", []))
    df = align_columns_exact(df, num_cols + cat_cols)

    X_num = df[num_cols].copy() if num_cols else pd.DataFrame(index=df.index)
    for c in X_num.columns:
        X_num[c] = pd.to_numeric(X_num[c], errors="coerce")
    X_num = X_num.fillna(0.0).to_numpy(dtype=np.float32) if num_cols else np.zeros((len(df), 0), dtype=np.float32)

    X_cat_list: List[np.ndarray] = []
    cat_maps = meta.get("cat_maps") or meta.get("category_maps") or None
    if isinstance(cat_maps, dict):
        for c in cat_cols:
            mp = cat_maps.get(c, {})
            arr = df[c].astype(str).map(mp).fillna(0).astype(int).to_numpy()
            X_cat_list.append(arr.reshape(-1, 1))
    else:
        for c in cat_cols:
            codes = df[c].astype("category").cat.codes.astype(int) + 1
            codes = codes.clip(lower=0).to_numpy()
            X_cat_list.append(codes.reshape(-1, 1))

    X_cat = np.concatenate(X_cat_list, axis=1).astype(np.int64) if cat_cols else np.zeros((len(df), 0), dtype=np.int64)
    return X_num, X_cat


def predict_ftt_proba(bundle: FTTBundle, df_raw: pd.DataFrame, batch_size: int = 4096) -> np.ndarray:
    df = drop_target_if_exists(df_raw)

    if bundle.preprocessor is not None and hasattr(bundle.preprocessor, "transform"):
        X = bundle.preprocessor.transform(df)
        if isinstance(X, tuple) and len(X) == 2:
            X_num, X_cat = X
        elif isinstance(X, dict) and "X_num" in X and "X_cat" in X:
            X_num, X_cat = X["X_num"], X["X_cat"]
        else:
            X_num, X_cat = _encode_ftt_from_meta(df, bundle.meta)
    else:
        X_num, X_cat = _encode_ftt_from_meta(df, bundle.meta)

    X_num_t = torch.from_numpy(np.asarray(X_num, dtype=np.float32))
    X_cat_t = torch.from_numpy(np.asarray(X_cat, dtype=np.int64))

    probs: List[np.ndarray] = []
    n = X_num_t.shape[0] if X_num_t.ndim == 2 else X_cat_t.shape[0]
    for i in range(0, n, batch_size):
        xb_num = X_num_t[i:i + batch_size]
        xb_cat = X_cat_t[i:i + batch_size]
        with torch.no_grad():
            logits = bundle.model(xb_num, xb_cat).detach().cpu().numpy()
        probs.append(sigmoid_np(logits).astype(np.float32))

    return np.concatenate(probs, axis=0)


# =========================
# UI Pages
# =========================
def page_tentang():
    st.title("🏨 Sistem Klasifikasi Pembatalan Booking Hotel")

    st.markdown(
        """
Aplikasi ini digunakan untuk **memprediksi apakah sebuah booking hotel akan dibatalkan** (`is_canceled = 1`)
atau **tidak dibatalkan** (`is_canceled = 0`) berdasarkan data historis booking.

Model yang tersedia:
- **MLP_OHE**: Neural Network (MLP) dengan encoding one-hot untuk fitur kategorikal.
- **TabNet**: Model deep learning khusus data tabular yang mampu menangkap hubungan fitur dengan baik.
- **FTTransformer**: Transformer untuk data tabular (gabungan fitur numerik + kategorikal).
"""
    )

    st.markdown("### 🎯 Tujuan Sistem")
    st.write(
        "Membantu pihak hotel memprediksi potensi pembatalan lebih awal agar bisa melakukan tindakan preventif "
        "(misal: strategi overbooking, konfirmasi ulang, penyesuaian kebijakan deposit, dll)."
    )

    st.markdown("### 🔄 Alur Kerja Sistem")
    st.markdown(
        """
1. **Pilih model** (MLP_OHE / TabNet / FTTransformer)  
2. **Upload data CSV** atau ambil **1 baris** dari CSV untuk prediksi cepat  
3. Sistem melakukan **preprocessing** sesuai model yang dipilih  
4. Model menghasilkan **probabilitas pembatalan** (`proba_canceled_1`)  
5. Sistem mengubah probabilitas menjadi **label prediksi** (`pred_is_canceled`) dengan threshold terbaik  
6. Hasil dapat **diunduh dalam bentuk CSV**
"""
    )

    st.info("Catatan: Kolom target `is_canceled` boleh ada di CSV, sistem akan otomatis mengabaikannya saat prediksi.")


def read_metrics_summary() -> Optional[pd.DataFrame]:
    p = REPORTS_DIR / "metrics_summary.csv"
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def page_ringkasan():
    st.title("📊 Ringkasan Evaluasi")

    df = read_metrics_summary()
    if df is None:
        st.warning("Belum ada metrics_summary.csv di reports/figures/. Jalankan src/4_evaluate_all.py dulu.")
    else:
        st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.subheader("Gambar evaluasi (jika ada)")
    cols = st.columns(3)
    imgs = [
        ("MLP", ["mlp_loss_acc.png", "cm_mlp_val.png", "cm_mlp_test.png"]),
        ("TabNet", ["tabnet_loss_acc.png", "cm_tabnet_val.png", "cm_tabnet_test.png"]),
        ("FTTransformer", ["fttransformer_loss_acc.png", "cm_fttransformer_val.png", "cm_fttransformer_test.png"]),
    ]
    for i, (title, names) in enumerate(imgs):
        with cols[i]:
            st.markdown(f"**{title}**")
            for nm in names:
                p = REPORTS_DIR / nm
                if p.exists():
                    st.image(str(p), caption=nm, use_container_width=True)
                else:
                    st.caption(f"(tidak ada) {nm}")


def page_prediksi():
    st.title("🧠 Prediksi")
    st.caption("Upload CSV, jalankan prediksi, lalu download hasilnya dalam format CSV.")

    model_name = st.radio("Pilih model", ["MLP_OHE", "TabNet", "FTTransformer"], horizontal=True)

    bundle = None
    load_err = None
    try:
        if model_name == "MLP_OHE":
            bundle = load_mlp_bundle()
        elif model_name == "TabNet":
            bundle = load_tabnet_bundle()
        else:
            bundle = load_ftt_bundle()
    except Exception as e:
        load_err = str(e)

    if load_err:
        st.error(f"Gagal load {model_name}: {load_err}")
        st.stop()

    with st.expander("🔎 Lihat kolom yang DIHARAPKAN model"):
        if model_name == "MLP_OHE":
            cols = bundle.expected_cols  # type: ignore
        elif model_name == "TabNet":
            cols = bundle.expected_cols  # type: ignore
        else:
            meta = bundle.meta  # type: ignore
            cols = list(meta.get("num_cols", [])) + list(meta.get("cat_cols", []))
        st.write(f"Jumlah kolom yang diharapkan: **{len(cols)}**")
        st.code(", ".join(cols) if cols else "(tidak tersedia dari bundle)", language="text")

    st.markdown("---")
    mode = st.radio("Mode input", ["Upload CSV (batch)", "Ambil 1 baris dari CSV"], horizontal=True)

    max_rows = st.slider(
        "Jumlah baris yang diproses (agar tidak Out-Of-Memory)",
        min_value=50,
        max_value=20000,
        value=2000,
        step=50,
    )

    up = st.file_uploader("Upload file CSV", type=["csv"])
    if up is None:
        st.info("Upload CSV dulu.")
        st.stop()

    try:
        df_raw = read_csv_limited(up, nrows=max_rows)
    except Exception as e:
        st.error(f"Gagal baca CSV: {e}")
        st.stop()

    if mode == "Ambil 1 baris dari CSV":
        idx = st.number_input("Pilih index baris", min_value=0, max_value=max(len(df_raw) - 1, 0), value=0, step=1)
        df_use = df_raw.iloc[[int(idx)]].copy()
    else:
        df_use = df_raw.copy()

    st.write(f"Preview data (5 baris pertama) — **dipakai: {len(df_use)} baris**")
    st.dataframe(df_use.head(5), use_container_width=True)

    # threshold
    thr = bundle.threshold  # type: ignore
    st.caption(f"Threshold yang dipakai: **{thr:.4f}**")

    # tempat simpan hasil supaya bisa download setelah prediksi
    if "last_pred_out" not in st.session_state:
        st.session_state["last_pred_out"] = None
        st.session_state["last_pred_model"] = None

    colA, colB = st.columns([1, 2])
    with colA:
        run_btn = st.button("🚀 Jalankan Prediksi", type="primary")

    if run_btn:
        try:
            if model_name == "MLP_OHE":
                proba = predict_mlp_proba(bundle, df_use)  # type: ignore
            elif model_name == "TabNet":
                proba = predict_tabnet_proba(bundle, df_use)  # type: ignore
            else:
                proba = predict_ftt_proba(bundle, df_use)  # type: ignore

            proba = np.asarray(proba, dtype=np.float32).reshape(-1)

            out = df_use.copy()
            out["proba_canceled_0"] = (1.0 - proba).astype(np.float32)
            out["proba_canceled_1"] = proba.astype(np.float32)
            out["pred_is_canceled"] = (proba >= thr).astype(int)

            st.session_state["last_pred_out"] = out
            st.session_state["last_pred_model"] = model_name

            st.success("Prediksi berhasil ✅")
            st.dataframe(out.head(100), use_container_width=True)

        except Exception as e:
            st.error("Gagal prediksi.")
            st.exception(e)

    # tombol download (muncul kalau sudah ada hasil)
    out = st.session_state.get("last_pred_out", None)
    last_model = st.session_state.get("last_pred_model", None)

    if out is not None and last_model is not None:
        st.markdown("---")
        st.subheader("⬇️ Download hasil")
        file_name = f"pred_{last_model.lower()}.csv"
        st.caption(f"Nama file: `{file_name}`")

        buf = io.StringIO()
        out.to_csv(buf, index=False)

        st.download_button(
            "Download hasil prediksi (CSV)",
            data=buf.getvalue().encode("utf-8"),
            file_name=file_name,
            mime="text/csv",
        )


def main():
    st.set_page_config(page_title="Hotel Booking Cancellation", layout="wide")

    st.sidebar.title("Navigasi")
    menu = st.sidebar.radio("Menu", ["Tentang", "Prediksi", "Ringkasan Evaluasi"])

    if menu == "Tentang":
        page_tentang()
    elif menu == "Prediksi":
        page_prediksi()
    else:
        page_ringkasan()


if __name__ == "__main__":
    main()
