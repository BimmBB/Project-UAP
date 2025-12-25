from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

from utils import ROOT, MODELS_DIR, FIGURES_DIR, load_json, load_pickle, ensure_dir


def pick_metric_key(history: dict) -> str | None:
    if not isinstance(history, dict):
        return None

    preferred = [
        "valid_accuracy", "val_0_accuracy",
        "valid_auc", "val_0_auc",
        "valid_logloss", "val_0_logloss",
    ]
    for k in preferred:
        if k in history:
            return k

    for k in history.keys():
        if isinstance(k, str) and k.startswith("val_0_"):
            return k

    return None


def main():
    tabnet_dir = MODELS_DIR / "tabnet"
    hist_json = tabnet_dir / "history_tabnet.json"
    meta_pkl = tabnet_dir / "meta.pkl"

    history = None
    if hist_json.exists():
        history = load_json(hist_json)
    elif meta_pkl.exists():
        meta = load_pickle(meta_pkl)
        if isinstance(meta, dict) and "history" in meta and isinstance(meta["history"], dict):
            history = meta["history"]

    if history is None:
        print("[ERROR] History TabNet tidak ditemukan.")
        print("Solusi: re-run src/2_train_tabnet.py yang sudah menyimpan history_tabnet.json")
        return

    loss = history.get("loss")
    metric_key = pick_metric_key(history)

    if loss is None and metric_key is None:
        print("[ERROR] Key loss/metric tidak ada di history.")
        print("Keys:", list(history.keys())[:50])
        return

    out_path = FIGURES_DIR / "tabnet_loss_acc.png"
    ensure_dir(out_path.parent)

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

    print(f"[OK] Plot tersimpan: {out_path}")


if __name__ == "__main__":
    main()
