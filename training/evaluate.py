#!/usr/bin/env python3
"""
AMC Phase 2 — Test-Set Evaluation & Visualization Script

Loads the best validation checkpoint (models/checkpoints/best_amc_cnn.pt),
evaluates it strictly once on the untouched test split (X_test.npy / y_test.npy),
and generates presentation-ready metrics and plots under results/:

  - results/evaluation_metrics.json
  - results/evaluation_report.txt
  - results/confusion_matrix.png
  - results/snr_accuracy.png
  - results/training_curves.png  (from results/training_history.json)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import AMCCNN1D


@torch.no_grad()
def predict_all(
    model: torch.nn.Module,
    x_mm: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference over a memmapped array and return predicted class indices."""
    model.eval()
    n = len(x_mm)
    preds = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(np.array(x_mm[start:end], dtype=np.float32, copy=True)).to(device)
        logits = model(xb)
        preds[start:end] = logits.argmax(dim=1).cpu().numpy()
    return preds


def save_training_curves(history_path: Path, out_path: Path) -> bool:
    if not history_path.exists():
        return False
    history = json.loads(history_path.read_text(encoding="utf-8"))
    rows = history["epochs"]
    epochs = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    train_acc = [r["train_acc"] * 100.0 for r in rows]
    val_acc = [r["val_acc"] * 100.0 for r in rows]
    best_ep = int(history["best_epoch"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle("AMCCNN1D Training & Validation Curves", fontsize=13, fontweight="bold")

    ax1.plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", markersize=4, label="Val Loss")
    ax1.axvline(best_ep, color="gray", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_ep})")
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", markersize=4, label="Train Accuracy")
    ax2.plot(epochs, val_acc, marker="s", markersize=4, label="Val Accuracy")
    ax2.axvline(best_ep, color="gray", linestyle="--", linewidth=1.2, label=f"Best Epoch ({best_ep})")
    ax2.set_title("Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def save_confusion_matrix(
    cm: np.ndarray, class_names: List[str], out_path: Path
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Accuracy (%)")

    ax.set_title("Test-Set Confusion Matrix (All SNRs: -10 to +20 dB)", fontsize=12, fontweight="bold")
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Modulation")
    ax.set_ylabel("True Modulation")

    thresh = 50.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_pct[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_snr_accuracy_plot(
    snrs_sorted: List[float],
    overall_acc_by_snr: List[float],
    per_class_by_snr: Dict[str, List[float]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        snrs_sorted,
        [a * 100.0 for a in overall_acc_by_snr],
        color="black",
        linewidth=2.6,
        marker="o",
        label="Overall (All Classes)",
        zorder=5,
    )

    markers = ["^", "s", "D", "v", "P"]
    for idx, (cls_name, acc_list) in enumerate(per_class_by_snr.items()):
        ax.plot(
            snrs_sorted,
            [a * 100.0 for a in acc_list],
            linewidth=1.5,
            linestyle="--",
            marker=markers[idx % len(markers)],
            markersize=4.5,
            alpha=0.88,
            label=cls_name,
        )

    ax.axhline(20.0, color="gray", linestyle=":", linewidth=1.0, label="Random Chance (20%)")
    ax.set_title("Test-Set Accuracy vs. SNR (-10 dB to +20 dB)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(snrs_sorted)
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", ncol=2, fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best AMCCNN1D checkpoint on test split.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "data",
        help="Directory containing X_test.npy, y_test.npy, snr_test.npy.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "checkpoints" / "best_amc_cnn.pt",
        help="Path to trained checkpoint.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory to write metrics and plots.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.checkpoint.exists():
        print(f"ERROR: Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names: List[str] = list(ckpt["class_names"])
    num_classes = len(class_names)
    dropout = float(ckpt.get("dropout", 0.3))

    model = AMCCNN1D(num_classes=num_classes, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    x_test = np.load(args.data_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(args.data_dir / "y_test.npy")
    snr_test = np.load(args.data_dir / "snr_test.npy")

    print(f"Evaluating checkpoint '{args.checkpoint.name}' (epoch {ckpt['epoch']}) on {len(y_test):,} test samples...")
    y_pred = predict_all(model, x_test, args.batch_size, device)

    overall_acc = float(accuracy_score(y_test, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=list(range(num_classes)), zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(class_names):
        cls_acc = float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0
        per_class_metrics[name] = {
            "accuracy": round(cls_acc, 6),
            "precision": round(float(prec_cls[i]), 6),
            "recall": round(float(rec_cls[i]), 6),
            "f1": round(float(f1_cls[i]), 6),
            "support": int(sup_cls[i]),
        }

    # SNR-wise accuracy (overall + per class)
    snrs_sorted = sorted(float(s) for s in np.unique(snr_test))
    overall_by_snr: List[float] = []
    per_class_by_snr: Dict[str, List[float]] = {name: [] for name in class_names}
    snr_table: Dict[str, Dict[str, float]] = {}

    for snr_db in snrs_sorted:
        mask = snr_test == np.float32(snr_db)
        acc_s = float(np.mean(y_pred[mask] == y_test[mask]))
        overall_by_snr.append(acc_s)
        entry: Dict[str, float] = {"overall": round(acc_s, 6)}
        for i, name in enumerate(class_names):
            cls_mask = mask & (y_test == i)
            cls_acc_s = float(np.mean(y_pred[cls_mask] == y_test[cls_mask])) if np.any(cls_mask) else 0.0
            per_class_by_snr[name].append(cls_acc_s)
            entry[name] = round(cls_acc_s, 6)
        snr_table[f"{snr_db:g}"] = entry

    # Save visualizations
    cm_path = args.results_dir / "confusion_matrix.png"
    snr_path = args.results_dir / "snr_accuracy.png"
    curves_path = args.results_dir / "training_curves.png"
    history_path = args.results_dir / "training_history.json"

    save_confusion_matrix(cm, class_names, cm_path)
    save_snr_accuracy_plot(snrs_sorted, overall_by_snr, per_class_by_snr, snr_path)
    curves_saved = save_training_curves(history_path, curves_path)

    # Identify top confusion pairs
    off_diag = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                off_diag.append((int(cm[i, j]), class_names[i], class_names[j], float(cm[i, j] / cm[i].sum())))
    off_diag.sort(reverse=True)

    high_snr_mask = snr_test >= 10.0
    high_snr_acc = float(np.mean(y_pred[high_snr_mask] == y_test[high_snr_mask]))

    metrics_payload = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint),
        "best_epoch": int(ckpt["epoch"]),
        "checkpoint_train_acc": round(float(ckpt["train_acc"]), 6),
        "checkpoint_val_acc": round(float(ckpt["val_acc"]), 6),
        "checkpoint_generalization_gap": round(float(ckpt["train_acc"] - ckpt["val_acc"]), 6),
        "test_samples": int(len(y_test)),
        "overall_accuracy": round(overall_acc, 6),
        "high_snr_accuracy_ge_10db": round(high_snr_acc, 6),
        "macro_precision": round(float(prec_macro), 6),
        "macro_recall": round(float(rec_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "weighted_precision": round(float(prec_weighted), 6),
        "weighted_recall": round(float(rec_weighted), 6),
        "weighted_f1": round(float(f1_weighted), 6),
        "per_class": per_class_metrics,
        "confusion_matrix_counts": cm.tolist(),
        "top_confusion_pairs": [
            {"true": t, "predicted": p, "count": c, "row_pct": round(r * 100.0, 2)}
            for c, t, p, r in off_diag[:6]
        ],
        "snr_accuracy": snr_table,
        "plots": {
            "confusion_matrix": cm_path.name,
            "snr_accuracy": snr_path.name,
            "training_curves": curves_path.name if curves_saved else None,
        },
    }

    metrics_path = args.results_dir / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Human-readable report
    cls_report = classification_report(
        y_test, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    report_lines = [
        "============================================================",
        "  AMC PHASE 2 — TEST-SET EVALUATION REPORT",
        "============================================================",
        f"  Checkpoint             : {args.checkpoint.name} (epoch {ckpt['epoch']})",
        f"  Test Samples           : {len(y_test):,}",
        f"  Overall Test Accuracy  : {overall_acc*100:.2f}%",
        f"  High-SNR Acc (>=10 dB) : {high_snr_acc*100:.2f}%",
        f"  Macro Precision / Recall / F1 : "
        f"{prec_macro:.4f} / {rec_macro:.4f} / {f1_macro:.4f}",
        f"  Checkpoint Train / Val Acc    : "
        f"{ckpt['train_acc']*100:.2f}% / {ckpt['val_acc']*100:.2f}% "
        f"(gap={(ckpt['train_acc']-ckpt['val_acc'])*100:+.2f}%)",
        "------------------------------------------------------------",
        "Classification Report:",
        cls_report.rstrip(),
        "------------------------------------------------------------",
        "Confusion Matrix (rows=true, cols=pred):",
        "          " + "  ".join(f"{name:>7}" for name in class_names),
    ]
    for i, name in enumerate(class_names):
        report_lines.append(
            f"  {name:<7} " + "  ".join(f"{cm[i, j]:>7}" for j in range(num_classes))
        )
    report_lines.append("------------------------------------------------------------")
    report_lines.append("Accuracy by SNR (dB):")
    for snr_db in snrs_sorted:
        row = snr_table[f"{snr_db:g}"]
        parts = "  ".join(f"{n}:{row[n]*100:5.1f}%" for n in class_names)
        report_lines.append(f"  {snr_db:+4.0f} dB | Overall: {row['overall']*100:5.1f}% | {parts}")
    report_lines.append("============================================================")

    report_text = "\n".join(report_lines)
    report_path = args.results_dir / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {report_path}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {snr_path}")
    if curves_saved:
        print(f"Saved: {curves_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
