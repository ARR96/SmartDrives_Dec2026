"""Evaluation metrics, conformal calibration (Eq. 22), and visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
import seaborn as sns  # type: ignore
from sklearn.metrics import (  # type: ignore
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize  # type: ignore
import torch  # type: ignore

from src.model import PhyFedModel
from src.preprocessing import FAULT_CLASSES, normalize_segments


def calibrate_threshold_upper(scores: Sequence[float], alpha: float) -> float:
    """Upper order-statistic threshold e_{(ceil((1-alpha)*(N+1)))} (Eq. 22)."""
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 3.0
    idx = min(n - 1, max(0, int(np.ceil((1.0 - alpha) * (n + 1))) - 1))
    return float(arr[idx])


def calibrate_threshold_lower(scores: Sequence[float], alpha: float) -> float:
    """Lower order-statistic threshold e_{(floor(alpha*(N+1)))} (Eq. 22)."""
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.5
    idx = min(n - 1, max(0, int(np.floor(alpha * (n + 1))) - 1))
    return float(arr[idx])


@torch.no_grad()
def evaluate_model_on_bearings(
    model: PhyFedModel,
    dataset: Dict[str, Dict],
    bearing_ids: Sequence[str],
    device: str = "cpu",
) -> Dict:
    """Evaluate classification metrics and bearing-wise strata AUROC (Section 6.1)."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    all_probs = []
    all_preds = []
    all_labels = []
    all_dmg_types = []

    for bid in bearing_ids:
        entry = dataset[bid]
        r_norm, q_norm = normalize_segments(entry["r_v"], entry["i_q"])
        rb = torch.from_numpy(r_norm).to(dev)
        qb = torch.from_numpy(q_norm).to(dev)
        logits = model(rb, qb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        n = len(preds)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(np.full(n, entry["label"], dtype=np.int64))
        all_dmg_types.extend([entry["damage_type"]] * n)

    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    dmg_arr = np.array(all_dmg_types)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Stratum 1: Healthy (0) vs Damaged (>0)
    y_bin_hd = (y_true > 0).astype(np.int64)
    p_damaged = 1.0 - y_prob[:, 0]
    auroc_hd = float(roc_auc_score(y_bin_hd, p_damaged)) if len(np.unique(y_bin_hd)) > 1 else 0.5

    # Stratum 2 & 3: Artificial & Real damage vs Healthy
    def _stratum_auroc(dmg_name: str) -> float:
        mask = (dmg_arr == "healthy") | (dmg_arr == dmg_name)
        if mask.sum() == 0 or len(np.unique(y_true[mask] > 0)) < 2:
            return 0.5
        return float(roc_auc_score((y_true[mask] > 0).astype(int), 1.0 - y_prob[mask, 0]))

    auroc_art = _stratum_auroc("artificial")
    auroc_real = _stratum_auroc("real")
    macro_auroc = float(np.mean([auroc_hd, auroc_art, auroc_real]))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "macro_f1": macro_f1,
        "auroc_healthy_vs_damaged": auroc_hd,
        "auroc_artificial": auroc_art,
        "auroc_real": auroc_real,
        "macro_auroc": macro_auroc,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]),
    }


def compute_security_rates(round_logs: Sequence[Dict]) -> Dict[str, float]:
    """Compute Attack Rejection Rate (ARR) and Honest False-Rejection Rate (FRR)."""
    honest_total, honest_rej = 0, 0
    attack_total, attack_rej = 0, 0

    for rlog in round_logs:
        for dec in rlog["decisions"]:
            if dec["attack_mode"] == "honest":
                honest_total += 1
                if not dec["admitted"]:
                    honest_rej += 1
            else:
                attack_total += 1
                if not dec["admitted"]:
                    attack_rej += 1

    frr = honest_rej / max(1, honest_total)
    arr = attack_rej / max(1, attack_total) if attack_total > 0 else 1.0
    return {
        "honest_total": honest_total,
        "honest_rejected": honest_rej,
        "honest_frr": float(frr),
        "attack_total": attack_total,
        "attack_rejected": attack_rej,
        "attack_rejection_rate": float(arr),
    }


def save_confusion_matrix_plot(cm: np.ndarray, out_path: str | Path) -> None:
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FAULT_CLASSES,
        yticklabels=FAULT_CLASSES,
    )
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.title("PhyFed Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_roc_curves_plot(y_true: np.ndarray, y_prob: np.ndarray, out_path: str | Path) -> None:
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    plt.figure(figsize=(6.5, 5.5))
    for c_idx, c_name in enumerate(FAULT_CLASSES):
        if len(np.unique(y_bin[:, c_idx])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, c_idx], y_prob[:, c_idx])
        auc_val = roc_auc_score(y_bin[:, c_idx], y_prob[:, c_idx])
        plt.plot(fpr, tpr, lw=2, label=f"{c_name} (AUROC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("PhyFed One-vs-Rest ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_training_curves_plot(history: List[Dict], out_path: str | Path) -> None:
    rounds = [h["round"] for h in history]
    aurocs = [h.get("macro_auroc", 0.0) * 100.0 for h in history]
    f1s = [h.get("macro_f1", 0.0) * 100.0 for h in history]
    admitted = [h.get("num_admitted", 0) for h in history]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(rounds, aurocs, label="Macro-AUROC (%)", color="#1f77b4", lw=2)
    ax1.plot(rounds, f1s, label="Macro-F1 (%)", color="#ff7f0e", lw=2)
    ax1.set_xlabel("Federated Round")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(rounds, admitted, label="Admitted Clients", color="#2ca02c", ls="--", lw=1.5)
    ax2.set_ylabel("Admitted Clients")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    plt.title("PhyFed Federated Training Progress")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
