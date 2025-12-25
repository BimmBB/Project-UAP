# src/3_train_fttransformer.py
import os
import json
import math
import random
import pickle
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

import matplotlib.pyplot as plt


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    seed: int = 42
    batch_size: int = 1024
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 6

    # FT-Transformer params
    d_token: int = 64
    n_heads: int = 8
    n_layers: int = 3
    ffn_mult: int = 4
    dropout: float = 0.1

    # paths
    target_col: str = "is_canceled"


CFG = Config()


# ----------------------------
# Utils
# ----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_root() -> Path:
    # project_root/src/3_train_fttransformer.py -> project_root
    return Path(__file__).resolve().parents[1]


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_json(obj: Dict[str, Any], path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_pickle(obj: Any, path: Path):
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return pd.read_csv(path)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path):
    ensure_dir(out_path.parent)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_loss_acc(history: Dict[str, List[float]], out_path: Path, title: str):
    ensure_dir(out_path.parent)
    epochs = list(range(len(history["train_loss"])))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ----------------------------
# Data
# ----------------------------
def get_splits_paths(root: Path) -> Tuple[Path, Path, Path]:
    splits_dir = root / "data" / "splits"
    train_path = splits_dir / "train.csv"
    val_path = splits_dir / "val.csv"
    test_path = splits_dir / "test.csv"
    return train_path, val_path, test_path


def select_features(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' tidak ada di dataset!")

    y = df[target_col].astype(int)

    # Drop target + kolom leakage yang umumnya bikin model terlalu "curang"
    drop_candidates = [
        target_col,
        "reservation_status",        # sering mengandung label cancel
        "reservation_status_date",   # turunan dari status
    ]
    drop_cols = [c for c in drop_candidates if c in df.columns]
    X = df.drop(columns=drop_cols)

    return X, y


def build_preprocessor(X_train: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    num_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    # Pipeline numeric
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Pipeline categorical
    # encoded_missing_value + unknown_value => -1, nanti kita shift +1 (jadi 0)
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1
            )),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        n_jobs=None
    )

    return pre, num_cols, cat_cols


def split_num_cat(transformed: np.ndarray, n_num: int, n_cat: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    ColumnTransformer output = [num..., cat...]
    Pastikan cat tidak ada NaN sebelum cast ke int64.
    """
    if n_num == 0 and n_cat == 0:
        return np.zeros((transformed.shape[0], 0), dtype=np.float32), np.zeros((transformed.shape[0], 0), dtype=np.int64)

    num_part = transformed[:, :n_num].astype(np.float32) if n_num > 0 else np.zeros((transformed.shape[0], 0), dtype=np.float32)

    if n_cat > 0:
        cat_raw = transformed[:, n_num:n_num + n_cat].astype(np.float32)
        # FIX utama: buang NaN dulu
        cat_raw = np.nan_to_num(cat_raw, nan=-1.0, posinf=-1.0, neginf=-1.0)
        cat_part = cat_raw.astype(np.int64)
    else:
        cat_part = np.zeros((transformed.shape[0], 0), dtype=np.int64)

    return num_part, cat_part


def make_cat_cardinalities_and_clip(
    X_train_cat: np.ndarray,
    X_val_cat: np.ndarray,
    X_test_cat: np.ndarray
) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    """
    - shift +1 agar unknown/missing (-1) jadi 0
    - hitung cardinalities dari TRAIN
    - clip semua split agar index embedding aman
    """
    if X_train_cat.shape[1] == 0:
        return [], X_train_cat, X_val_cat, X_test_cat

    X_train_cat = X_train_cat + 1
    X_val_cat = X_val_cat + 1
    X_test_cat = X_test_cat + 1

    cat_cardinalities: List[int] = []
    n_cat = X_train_cat.shape[1]

    for j in range(n_cat):
        max_train = int(np.max(X_train_cat[:, j])) if X_train_cat.shape[0] else 0
        card = max(max_train + 1, 2)  # minimal 2
        cat_cardinalities.append(card)

        # CLIP SEMUA SPLIT (fix IndexError)
        X_train_cat[:, j] = np.clip(X_train_cat[:, j], 0, card - 1)
        X_val_cat[:, j] = np.clip(X_val_cat[:, j], 0, card - 1)
        X_test_cat[:, j] = np.clip(X_test_cat[:, j], 0, card - 1)

    return cat_cardinalities, X_train_cat, X_val_cat, X_test_cat


# ----------------------------
# Torch Dataset
# ----------------------------
class TabDataset(Dataset):
    def __init__(self, X_num: np.ndarray, X_cat: np.ndarray, y: np.ndarray):
        self.X_num = X_num.astype(np.float32)
        self.X_cat = X_cat.astype(np.int64)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_num[idx], self.X_cat[idx], self.y[idx]


# ----------------------------
# FT-Transformer (minimal, stable)
# ----------------------------
class FTTokenizer(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: List[int], d_token: int):
        super().__init__()
        self.n_num = n_num
        self.n_cat = len(cat_cardinalities)
        self.d_token = d_token

        # Numeric tokenization: per-feature affine embedding
        if n_num > 0:
            self.num_weight = nn.Parameter(torch.randn(n_num, d_token) * 0.02)
            self.num_bias = nn.Parameter(torch.zeros(n_num, d_token))
        else:
            self.num_weight = None
            self.num_bias = None

        # Categorical tokenization: embedding per categorical feature
        self.cat_embeds = nn.ModuleList([
            nn.Embedding(card, d_token) for card in cat_cardinalities
        ])

        self.cls = nn.Parameter(torch.zeros(1, 1, d_token))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        # x_num: [B, n_num], x_cat: [B, n_cat]
        B = x_num.shape[0]

        tokens = [self.cls.expand(B, -1, -1)]  # [B,1,d]

        if self.n_num > 0:
            # [B,n_num,1] * [n_num,d] -> [B,n_num,d]
            num_tok = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            tokens.append(num_tok)

        if self.n_cat > 0:
            cat_toks = []
            for j, emb in enumerate(self.cat_embeds):
                cat_toks.append(emb(x_cat[:, j]).unsqueeze(1))  # [B,1,d]
            tokens.append(torch.cat(cat_toks, dim=1))  # [B,n_cat,d]

        return torch.cat(tokens, dim=1)  # [B, 1+n_num+n_cat, d]


class FTTransformer(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: List[int], d_token: int, n_heads: int, n_layers: int, ffn_mult: int, dropout: float):
        super().__init__()
        self.tokenizer = FTTokenizer(n_num, cat_cardinalities, d_token)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=ffn_mult * d_token,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, 1)
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.tokenizer(x_num, x_cat)          # [B,T,d]
        x = self.dropout(x)
        x = self.encoder(x)                       # [B,T,d]
        cls = x[:, 0, :]                          # [B,d]
        logits = self.head(cls).squeeze(-1)       # [B]
        return logits


# ----------------------------
# Train / Eval
# ----------------------------
@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for xb_num, xb_cat, _ in loader:
        xb_num = xb_num.to(device)
        xb_cat = xb_cat.to(device)
        logits = model(xb_num, xb_cat)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def eval_loss_acc(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    correct = 0
    loss_fn = nn.BCEWithLogitsLoss()

    for xb_num, xb_cat, yb in loader:
        xb_num = xb_num.to(device)
        xb_cat = xb_cat.to(device)
        yb = yb.to(device)

        logits = model(xb_num, xb_cat)
        loss = loss_fn(logits, yb)

        total_loss += float(loss.item()) * yb.size(0)
        total_n += yb.size(0)

        preds = (torch.sigmoid(logits) >= threshold).float()
        correct += int((preds == yb).sum().item())

    return total_loss / max(total_n, 1), correct / max(total_n, 1)


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        y_pred = (probs >= t).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def main():
    set_seed(CFG.seed)
    root = project_root()

    # Paths
    train_path, val_path, test_path = get_splits_paths(root)

    models_dir = root / "models" / "fttransformer"
    figs_dir = root / "reports" / "figures"
    ensure_dir(models_dir)
    ensure_dir(figs_dir)

    # Load splits
    df_train = load_csv(train_path)
    df_val = load_csv(val_path)
    df_test = load_csv(test_path)

    X_train_df, y_train = select_features(df_train, CFG.target_col)
    X_val_df, y_val = select_features(df_val, CFG.target_col)
    X_test_df, y_test = select_features(df_test, CFG.target_col)

    pre, num_cols, cat_cols = build_preprocessor(X_train_df)

    # Fit-transform
    X_train_tr = pre.fit_transform(X_train_df)
    X_val_tr = pre.transform(X_val_df)
    X_test_tr = pre.transform(X_test_df)

    n_num = len(num_cols)
    n_cat = len(cat_cols)

    # Split
    X_train_num, X_train_cat = split_num_cat(X_train_tr, n_num, n_cat)
    X_val_num, X_val_cat = split_num_cat(X_val_tr, n_num, n_cat)
    X_test_num, X_test_cat = split_num_cat(X_test_tr, n_num, n_cat)

    # Shift + clip (fix utama IndexError embedding)
    cat_cardinalities, X_train_cat, X_val_cat, X_test_cat = make_cat_cardinalities_and_clip(
        X_train_cat, X_val_cat, X_test_cat
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")
    print(f"[INFO] n_num={n_num}, n_cat={n_cat}")

    # DataLoaders
    train_ds = TabDataset(X_train_num, X_train_cat, y_train.values)
    val_ds = TabDataset(X_val_num, X_val_cat, y_val.values)
    test_ds = TabDataset(X_test_num, X_test_cat, y_test.values)

    train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=0)

    # Model
    model = FTTransformer(
        n_num=n_num,
        cat_cardinalities=cat_cardinalities,
        d_token=CFG.d_token,
        n_heads=CFG.n_heads,
        n_layers=CFG.n_layers,
        ffn_mult=CFG.ffn_mult,
        dropout=CFG.dropout
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val = float("inf")
    best_state = None
    patience_left = CFG.patience

    # Train loop
    for epoch in range(CFG.epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        correct = 0

        for xb_num, xb_cat, yb in train_loader:
            xb_num = xb_num.to(device)
            xb_cat = xb_cat.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits = model(xb_num, xb_cat)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * yb.size(0)
            total_n += yb.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == yb).sum().item())

        train_loss = total_loss / max(total_n, 1)
        train_acc = correct / max(total_n, 1)

        val_loss, val_acc = eval_loss_acc(model, val_loader, device, threshold=0.5)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"[E{epoch+1:02d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} | train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        # Early stopping
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = CFG.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("[INFO] Early stopping triggered.")
                break

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save model + preprocessor + meta
    torch.save(model.state_dict(), models_dir / "fttransformer_model.pt")
    save_pickle(pre, models_dir / "preprocessor.pkl")
    save_pickle(
        {
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "cat_cardinalities": cat_cardinalities,
            "config": CFG.__dict__
        },
        models_dir / "meta.pkl"
    )

    # Plot loss/acc
    plot_loss_acc(history, figs_dir / "fttransformer_loss_acc.png", "Loss & Accuracy - FTTransformer (Train vs Val)")

    # Find best threshold from val
    val_probs = predict_proba(model, val_loader, device)
    best_t = find_best_threshold(y_val.values.astype(int), val_probs)

    with open(models_dir / "best_threshold.txt", "w", encoding="utf-8") as f:
        f.write(str(best_t))

    # Eval VAL
    val_pred = (val_probs >= best_t).astype(int)
    cm_val = confusion_matrix(y_val.values.astype(int), val_pred)
    rep_val = classification_report(y_val.values.astype(int), val_pred, output_dict=True)
    print("\n=== Classification Report (VAL) ===")
    print(classification_report(y_val.values.astype(int), val_pred))

    plot_confusion_matrix(cm_val, "Confusion Matrix (FTTransformer) - Validation", figs_dir / "cm_fttransformer_val.png")

    # Eval TEST
    test_probs = predict_proba(model, test_loader, device)
    test_pred = (test_probs >= best_t).astype(int)
    cm_test = confusion_matrix(y_test.values.astype(int), test_pred)
    rep_test = classification_report(y_test.values.astype(int), test_pred, output_dict=True)
    print("\n=== Classification Report (TEST) ===")
    print(classification_report(y_test.values.astype(int), test_pred))

    plot_confusion_matrix(cm_test, "Confusion Matrix (FTTransformer) - Test", figs_dir / "cm_fttransformer_test.png")

    metrics = {
        "model": "fttransformer",
        "best_threshold": best_t,
        "val": {
            "accuracy": float(accuracy_score(y_val.values.astype(int), val_pred)),
            "report": rep_val,
            "confusion_matrix": cm_val.tolist(),
        },
        "test": {
            "accuracy": float(accuracy_score(y_test.values.astype(int), test_pred)),
            "report": rep_test,
            "confusion_matrix": cm_test.tolist(),
        },
        "history": history,
        "n_num": n_num,
        "n_cat": n_cat,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }

    save_json(metrics, models_dir / "metrics_fttransformer.json")

    print("\n[OK] Selesai.")
    print(f"- Model: {models_dir / 'fttransformer_model.pt'}")
    print(f"- Preprocessor: {models_dir / 'preprocessor.pkl'}")
    print(f"- Metrics: {models_dir / 'metrics_fttransformer.json'}")
    print(f"- Figures: {figs_dir}")


if __name__ == "__main__":
    main()
