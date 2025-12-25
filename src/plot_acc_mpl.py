from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

# sesuaikan kalau file history kamu ada di tempat lain
history_path = ROOT / "models" / "mlp_ohe" / "history_mlp.csv"
out_path = ROOT / "reports" / "figures" / "mlp_loss_acc.png"
out_path.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(history_path)

# coba cari nama kolom yang umum (biar tahan banting)
cols = set(df.columns.str.lower())

def pick(*names):
    for n in names:
        if n in df.columns:
            return n
        # coba versi lowercase match
        for c in df.columns:
            if c.lower() == n.lower():
                return c
    return None

loss_col = pick("loss", "train_loss")
val_loss_col = pick("val_loss")
acc_col = pick("accuracy", "acc", "train_acc", "train_accuracy")
val_acc_col = pick("val_accuracy", "val_acc")

print("Columns:", list(df.columns))
print("Using:", loss_col, val_loss_col, acc_col, val_acc_col)

plt.figure(figsize=(8,5))

if loss_col and val_loss_col:
    plt.plot(df[loss_col], label="train_loss")
    plt.plot(df[val_loss_col], label="val_loss")

if acc_col and val_acc_col:
    plt.plot(df[acc_col], label="train_acc")
    plt.plot(df[val_acc_col], label="val_acc")

plt.title("Loss & Accuracy - MLP (Train vs Val)")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
plt.savefig(out_path, dpi=200)
plt.close()

print("Saved:", out_path)
