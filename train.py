"""
RBC Credit Card Approval - Transfer Learning with TabTransformer
================================================================
Uses a TabTransformer backbone pre-trained on a synthetic financial
dataset, then fine-tuned on the RBC card eligibility data.

Architecture:
  1. Pre-training phase  : train on expanded synthetic data (transfer source)
  2. Fine-tuning phase   : freeze backbone, train classification head on real data
  3. Full fine-tune phase: unfreeze all layers, low-LR pass

Run:
    python train.py                    # defaults
    python train.py --no-cuda          # force CPU
    python train.py --help             # all flags

Output:
    checkpoints/best_model.pt
    checkpoints/label_encoder.pkl
    results/confusion_matrix.png
    results/metrics_report.txt
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

warnings.filterwarnings("ignore")

# 
# PATHS
# 
ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "credit_cards.csv"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CKPT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# 
# HYPERPARAMETER DEFAULTS  (override via CLI or the dict below)
# 
DEFAULTS = {
    # --- Architecture ---
    "embed_dim": 64,          # transformer embedding size
    "num_heads": 4,           # attention heads
    "num_layers": 3,          # transformer encoder layers
    "ff_dim": 128,            # feed-forward hidden dim inside transformer
    "dropout": 0.2,           # dropout rate
    # --- Pre-training ---
    "pretrain_epochs": 40,
    "pretrain_lr": 1e-3,
    "pretrain_batch": 64,
    # --- Fine-tuning (head only) ---
    "finetune_epochs": 30,
    "finetune_lr": 5e-4,
    "finetune_batch": 32,
    # --- Full fine-tune ---
    "full_finetune_epochs": 20,
    "full_finetune_lr": 1e-4,
    # --- General ---
    "seed": 42,
    "test_size": 0.2,
    "weight_decay": 1e-4,
    "label_smoothing": 0.05,
    "scheduler": "cosine",    # "cosine" | "step" | "none"
    "step_size": 10,          # for StepLR
    "gamma": 0.5,             # for StepLR
}

# 
# FEATURE DEFINITIONS
# 
NUMERIC_FEATURES = [
    "minimum_annual_income",
    "minimum_household_income",
    "max_days_past_due",
]
BINARY_FEATURES = [
    "housing_municipal",
    "housing_coop",
    "housing_office",
    "is_high_risk",
    "student_option",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES
TARGET = "card_name"

CARD_TIER = {
    "Avion Visa Infinite Privilege": 0,
    "Avion Visa Infinite": 1,
    "British Airways Visa Infinite": 1,
    "Cathay Pacific Visa Platinum": 1,
    "CB Preferred World Elite": 1,
    "More Rewards Visa Infinite": 1,
    "WestJet RBC World Elite": 1,
    "Avion Visa Platinum": 2,
    "ION+ Visa": 2,
    "U.S. Dollar Visa Gold": 2,
    "Cash Back Mastercard": 3,
    "ION Visa": 3,
    "WestJet RBC Mastercard": 3,
    "More Rewards RBC Visa": 4,
    "RBC Visa Platinum (No Fee)": 4,
    "RateAdvantage Visa": 4,
    "Rewards+ Visa": 4,
    "Visa Classic Low Rate": 4,
    "moi RBC Visa": 4,
}


# 
# DATA LOADING & PREPROCESSING
# 
def load_and_preprocess(path: Path, scaler=None, le=None, fit=True):
    df = pd.read_csv(path)

    # booleans  int
    for col in ["student_option", "is_high_risk"]:
        if df[col].dtype == object:
            df[col] = df[col].str.upper().map({"TRUE": 1, "FALSE": 0})
    df[BINARY_FEATURES] = df[BINARY_FEATURES].astype(int)

    X_num = df[NUMERIC_FEATURES].values.astype(np.float32)
    X_bin = df[BINARY_FEATURES].values.astype(np.float32)

    if fit:
        scaler = StandardScaler()
        X_num = scaler.fit_transform(X_num)
        le = LabelEncoder()
        y = le.fit_transform(df[TARGET])
    else:
        X_num = scaler.transform(X_num)
        y = le.transform(df[TARGET])

    X = np.concatenate([X_num, X_bin], axis=1).astype(np.float32)
    return X, y.astype(np.int64), scaler, le, df


def synthetic_pretrain_data(n=5000, num_classes=19, n_features=8, seed=42):
    """Generate a synthetic tabular financial dataset for pre-training."""
    rng = np.random.default_rng(seed)
    n_numeric = 3
    n_binary = n_features - n_numeric

    # Numeric features: scaled to resemble income / days-past-due ranges
    X_num = rng.standard_normal((n, n_numeric)).astype(np.float32)

    # Binary features: must be strictly 0 or 1 for the embedding layer
    X_bin = rng.integers(0, 2, size=(n, n_binary)).astype(np.float32)

    X = np.concatenate([X_num, X_bin], axis=1)

    # Labels: income-like structure, clamped to valid class range
    income = np.abs(X_num[:, 0]) * 50000
    risk = X_bin[:, 3].astype(int)
    tier = np.clip((income / 50000).astype(int) + risk * 2, 0, num_classes - 1)
    y = tier.astype(np.int64)
    return X, y


# 
# MODEL   TabTransformer backbone + classification head
# 
class TabTransformerBackbone(nn.Module):
    """
    Lightweight TabTransformer.
    - Numeric features  linear projection  transformer
    - Binary features   embedding  concat
    - Output: flat feature vector (embed_dim)
    """

    def __init__(self, n_numeric, n_binary, cfg):
        super().__init__()
        ed = cfg["embed_dim"]

        # numeric projection
        self.num_proj = nn.Sequential(
            nn.Linear(n_numeric, ed),
            nn.LayerNorm(ed),
            nn.ReLU(),
        )

        # binary embeddings (each feature gets its own 2-entry embedding)
        self.bin_embeds = nn.ModuleList(
            [nn.Embedding(2, ed) for _ in range(n_binary)]
        )

        total_tokens = 1 + n_binary  # 1 numeric token + n_binary tokens

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=ed,
            nhead=cfg["num_heads"],
            dim_feedforward=cfg["ff_dim"],
            dropout=cfg["dropout"],
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg["num_layers"]
        )

        self.norm = nn.LayerNorm(ed)
        self.out_dim = ed * total_tokens

    def forward(self, x):
        n_num = 3  # must match NUMERIC_FEATURES length
        x_num = x[:, :n_num]
        x_bin = x[:, n_num:].long().clamp(0, 1)  # guard: must be 0 or 1

        num_tok = self.num_proj(x_num).unsqueeze(1)  # (B,1,ed)

        bin_toks = []
        for i, emb in enumerate(self.bin_embeds):
            bin_toks.append(emb(x_bin[:, i]).unsqueeze(1))  # (B,1,ed)

        tokens = torch.cat([num_tok] + bin_toks, dim=1)  # (B, T, ed)
        out = self.transformer(tokens)                     # (B, T, ed)
        out = self.norm(out)
        return out.flatten(1)                             # (B, T*ed)


class CreditCardClassifier(nn.Module):
    def __init__(self, n_numeric, n_binary, n_classes, cfg):
        super().__init__()
        self.backbone = TabTransformerBackbone(n_numeric, n_binary, cfg)
        feat_dim = self.backbone.out_dim
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(64, n_classes),
        )

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)


# 
# TRAINING UTILITIES
# 
def make_loader(X, y, batch_size, shuffle=True):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_scheduler(optimizer, cfg, n_epochs):
    s = cfg["scheduler"]
    if s == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    elif s == "step":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"]
        )
    return None


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        logits = model(X_b)
        loss = criterion(logits, y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_b)
        correct += (logits.argmax(1) == y_b).sum().item()
        total += len(y_b)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits = model(X_b)
        loss = criterion(logits, y_b)
        total_loss += loss.item() * len(y_b)
        preds = logits.argmax(1)
        correct += (preds == y_b).sum().item()
        total += len(y_b)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_b.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


def train_phase(
    model,
    train_loader,
    val_loader,
    n_epochs,
    lr,
    cfg,
    device,
    phase_name,
    n_classes,
    patience=10,
):
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=cfg["weight_decay"],
    )
    scheduler = get_scheduler(optimizer, cfg, n_epochs)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{'='*60}")
    print(f"  PHASE: {phase_name}  ({n_epochs} epochs, lr={lr})")
    print(f"{'='*60}")

    for epoch in tqdm(range(1, n_epochs + 1), desc=phase_name):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        if scheduler:
            scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Ep {epoch:3d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} "
                f"| val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )

    model.load_state_dict(best_state)
    return history


# 
# PLOTTING
# 
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix  RBC Credit Card Classifier", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Confusion matrix saved: {save_path}")


def plot_training_curves(histories, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["steelblue", "darkorange", "green"]
    labels = list(histories.keys())

    for ax_idx, metric in enumerate(["loss", "acc"]):
        ax = axes[ax_idx]
        for i, (phase, hist) in enumerate(histories.items()):
            tr_key = f"train_{metric}"
            val_key = f"val_{metric}"
            x = range(1, len(hist[tr_key]) + 1)
            ax.plot(x, hist[tr_key], "--", color=colors[i], alpha=0.6, label=f"{phase} train")
            ax.plot(x, hist[val_key], "-", color=colors[i], label=f"{phase} val")
        ax.set_title(f"{'Loss' if metric=='loss' else 'Accuracy'} by Phase")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Training Curves  Transfer Learning Pipeline", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Training curves saved: {save_path}")


def plot_correlation(df_encoded, save_path):
    fig, ax = plt.subplots(figsize=(10, 7))
    corr = df_encoded[ALL_FEATURES + ["label"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, center=0)
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"   Correlation matrix saved: {save_path}")


# 
# MAIN
# 
def parse_args():
    p = argparse.ArgumentParser(description="RBC Credit Card Transfer Learning Trainer")
    p.add_argument("--no-cuda", action="store_true", help="Force CPU training")
    p.add_argument("--embed-dim", type=int, default=DEFAULTS["embed_dim"])
    p.add_argument("--num-heads", type=int, default=DEFAULTS["num_heads"])
    p.add_argument("--num-layers", type=int, default=DEFAULTS["num_layers"])
    p.add_argument("--ff-dim", type=int, default=DEFAULTS["ff_dim"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--pretrain-epochs", type=int, default=DEFAULTS["pretrain_epochs"])
    p.add_argument("--pretrain-lr", type=float, default=DEFAULTS["pretrain_lr"])
    p.add_argument("--pretrain-batch", type=int, default=DEFAULTS["pretrain_batch"])
    p.add_argument("--finetune-epochs", type=int, default=DEFAULTS["finetune_epochs"])
    p.add_argument("--finetune-lr", type=float, default=DEFAULTS["finetune_lr"])
    p.add_argument("--finetune-batch", type=int, default=DEFAULTS["finetune_batch"])
    p.add_argument("--full-finetune-epochs", type=int, default=DEFAULTS["full_finetune_epochs"])
    p.add_argument("--full-finetune-lr", type=float, default=DEFAULTS["full_finetune_lr"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--test-size", type=float, default=DEFAULTS["test_size"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--label-smoothing", type=float, default=DEFAULTS["label_smoothing"])
    p.add_argument("--scheduler", choices=["cosine", "step", "none"], default=DEFAULTS["scheduler"])
    return p.parse_args()


def main():
    args = parse_args()

    cfg = {
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "ff_dim": args.ff_dim,
        "dropout": args.dropout,
        "pretrain_epochs": args.pretrain_epochs,
        "pretrain_lr": args.pretrain_lr,
        "pretrain_batch": args.pretrain_batch,
        "finetune_epochs": args.finetune_epochs,
        "finetune_lr": args.finetune_lr,
        "finetune_batch": args.finetune_batch,
        "full_finetune_epochs": args.full_finetune_epochs,
        "full_finetune_lr": args.full_finetune_lr,
        "seed": args.seed,
        "test_size": args.test_size,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "step_size": DEFAULTS["step_size"],
        "gamma": DEFAULTS["gamma"],
    }

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # Device
    if not args.no_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n CUDA detected: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("\nRunning on CPU")

    #  Load real data 
    print("\nLoading data...")
    X_real, y_real, scaler, le, df_raw = load_and_preprocess(DATA_PATH)
    n_classes = len(le.classes_)
    n_numeric = len(NUMERIC_FEATURES)
    n_binary = len(BINARY_FEATURES)

    print(f"   Samples: {len(X_real)} | Classes: {n_classes}")
    print(f"   Cards: {list(le.classes_)}")

    # Correlation plot (before split)
    df_corr = df_raw[ALL_FEATURES].copy()
    df_corr["label"] = y_real
    plot_correlation(df_corr, RESULTS_DIR / "correlation_matrix.png")

    # Train/val split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_real, y_real, test_size=cfg["test_size"], stratify=y_real, random_state=cfg["seed"]
    )
    tr_loader = make_loader(X_tr, y_tr, cfg["finetune_batch"])
    val_loader = make_loader(X_val, y_val, cfg["finetune_batch"], shuffle=False)

    #  Pre-training data (synthetic) 
    print("\nGenerating synthetic pre-training data...")
    X_pre, y_pre = synthetic_pretrain_data(n=5000, num_classes=n_classes, n_features=len(ALL_FEATURES))
    X_pre_tr, X_pre_val, y_pre_tr, y_pre_val = train_test_split(
        X_pre, y_pre, test_size=0.15, random_state=cfg["seed"]
    )
    pre_tr_loader = make_loader(X_pre_tr, y_pre_tr, cfg["pretrain_batch"])
    pre_val_loader = make_loader(X_pre_val, y_pre_val, cfg["pretrain_batch"], shuffle=False)

    #  Build model 
    model = CreditCardClassifier(n_numeric, n_binary, n_classes, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: TabTransformer | Parameters: {n_params:,}")

    histories = {}

    #  PHASE 1: Pre-training on synthetic data (full model) 
    hist1 = train_phase(
        model, pre_tr_loader, pre_val_loader,
        n_epochs=cfg["pretrain_epochs"],
        lr=cfg["pretrain_lr"],
        cfg=cfg,
        device=device,
        phase_name="Phase 1  Pre-training (synthetic)",
        n_classes=n_classes,
        patience=12,
    )
    histories["Pre-train"] = hist1

    #  PHASE 2: Fine-tune head only on real data 
    model.freeze_backbone()
    hist2 = train_phase(
        model, tr_loader, val_loader,
        n_epochs=cfg["finetune_epochs"],
        lr=cfg["finetune_lr"],
        cfg=cfg,
        device=device,
        phase_name="Phase 2  Fine-tune head (real data)",
        n_classes=n_classes,
        patience=10,
    )
    histories["Fine-tune head"] = hist2

    #  PHASE 3: Full fine-tune (low LR) 
    model.unfreeze_backbone()
    hist3 = train_phase(
        model, tr_loader, val_loader,
        n_epochs=cfg["full_finetune_epochs"],
        lr=cfg["full_finetune_lr"],
        cfg=cfg,
        device=device,
        phase_name="Phase 3  Full fine-tune (low LR)",
        n_classes=n_classes,
        patience=8,
    )
    histories["Full fine-tune"] = hist3

    #  Evaluation 
    print("\nEvaluating on validation set...")
    criterion = nn.CrossEntropyLoss()
    val_loss, val_acc, y_pred, y_true = evaluate(model, val_loader, criterion, device)

    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=le.classes_, zero_division=0)

    print(f"\n  Val Loss : {val_loss:.4f}")
    print(f"  Val Acc  : {val_acc:.4f}")
    print(f"  F1 (weighted): {f1:.4f}")
    print("\n" + report)

    # Save metrics
    metrics_path = RESULTS_DIR / "metrics_report.txt"
    with open(metrics_path, "w") as f:
        f.write(f"Validation Loss : {val_loss:.4f}\n")
        f.write(f"Validation Acc  : {val_acc:.4f}\n")
        f.write(f"F1 (weighted)   : {f1:.4f}\n\n")
        f.write(report)
    print(f"   Metrics saved: {metrics_path}")

    # Plots
    plot_confusion_matrix(y_true, y_pred, le.classes_, RESULTS_DIR / "confusion_matrix.png")
    plot_training_curves(histories, RESULTS_DIR / "training_curves.png")

    #  Save artifacts 
    print("\nSaving model artifacts...")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "cfg": cfg,
            "n_numeric": n_numeric,
            "n_binary": n_binary,
            "n_classes": n_classes,
        },
        CKPT_DIR / "best_model.pt",
    )
    joblib.dump(scaler, CKPT_DIR / "scaler.pkl")
    joblib.dump(le, CKPT_DIR / "label_encoder.pkl")

    # Save card metadata for inference UI
    card_meta = {
        card: {
            "tier": CARD_TIER.get(card, -1),
            "student_option": bool(
                df_raw[df_raw["card_name"] == card]["student_option"]
                .map({"TRUE": True, "FALSE": False, True: True, False: False})
                .iloc[0]
            ) if card in df_raw["card_name"].values else False,
        }
        for card in le.classes_
    }
    with open(CKPT_DIR / "card_meta.json", "w") as f:
        json.dump(card_meta, f, indent=2)

    print("\n Training complete!")
    print(f"    Checkpoints : {CKPT_DIR}")
    print(f"    Results     : {RESULTS_DIR}")
    print(f"\n    Run the inference app with:\n    python app.py\n")


if __name__ == "__main__":
    main()