"""Parse Ultralytics YOLO training log (see 01_train_yolo_orgline.ipynb) and plot clean training curves."""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

EPOCH_RE = re.compile(
    r"^\s*(\d+)/\d+\s+\S+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)
VAL_RE = re.compile(
    r"^\s*all\s+\d+\s+\d+\s+"
    r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
    r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)


def parse_yolo_log(log_path: Path) -> dict[str, list[float]]:
    """Extract per-epoch training losses and validation metrics from a YOLO log."""
    history: dict[str, list[float]] = {
        "epoch": [],
        "box_loss": [],
        "seg_loss": [],
        "cls_loss": [],
        "box_map50": [],
        "box_map50_95": [],
        "mask_map50": [],
        "mask_map50_95": [],
        "mask_precision": [],
        "mask_recall": [],
    }

    expecting_val = False
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "EarlyStopping:" in line or "Validating " in line:
                break

            epoch_match = EPOCH_RE.match(line)
            if epoch_match:
                history["epoch"].append(int(epoch_match.group(1)))
                history["box_loss"].append(float(epoch_match.group(2)))
                history["seg_loss"].append(float(epoch_match.group(3)))
                history["cls_loss"].append(float(epoch_match.group(4)))
                expecting_val = True
                continue

            if expecting_val:
                val_match = VAL_RE.match(line)
                if val_match:
                    history["box_map50"].append(float(val_match.group(3)))
                    history["box_map50_95"].append(float(val_match.group(4)))
                    history["mask_precision"].append(float(val_match.group(5)))
                    history["mask_recall"].append(float(val_match.group(6)))
                    history["mask_map50"].append(float(val_match.group(7)))
                    history["mask_map50_95"].append(float(val_match.group(8)))
                    expecting_val = False

    if not history["epoch"]:
        raise ValueError(f"No epoch entries found in {log_path}")

    return history


def plot_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Save a 2x2 summary figure of losses and validation metrics."""
    epochs = history["epoch"]
    best_idx = max(range(len(epochs)), key=lambda i: history["mask_map50"][i])
    best_epoch = epochs[best_idx]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)
    fig.suptitle("YOLOv8n-seg Training on OrgLine Subset", fontsize=14, fontweight="bold")

    # 1. Training losses
    ax = axes[0, 0]
    ax.plot(epochs, history["box_loss"], marker="o", ms=4, label="Box loss")
    ax.plot(epochs, history["seg_loss"], marker="s", ms=4, label="Seg loss")
    ax.plot(epochs, history["cls_loss"], marker="^", ms=4, label="Cls loss")
    ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6, label=f"Best (ep {best_epoch})")
    ax.set_title("Training Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Validation mAP50
    ax = axes[0, 1]
    ax.plot(epochs, history["box_map50"], marker="o", ms=4, label="Box mAP50")
    ax.plot(epochs, history["mask_map50"], marker="s", ms=4, label="Mask mAP50")
    ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Validation mAP@50")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Validation mAP50-95
    ax = axes[1, 0]
    ax.plot(epochs, history["box_map50_95"], marker="o", ms=4, label="Box mAP50-95")
    ax.plot(epochs, history["mask_map50_95"], marker="s", ms=4, label="Mask mAP50-95")
    ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Validation mAP@50-95")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.2, 0.7)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Mask Precision & Recall
    ax = axes[1, 1]
    ax.plot(epochs, history["mask_precision"], marker="o", ms=4, label="Mask Precision")
    ax.plot(epochs, history["mask_recall"], marker="s", ms=4, label="Mask Recall")
    ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("Mask Precision & Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves to: {output_path} (best epoch: {best_epoch})")


if __name__ == "__main__":
    log_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Cellule4.txt")
    out_file = Path("assets/figures/yolo_training_curves.png")
    data = parse_yolo_log(log_file)
    plot_curves(data, out_file)