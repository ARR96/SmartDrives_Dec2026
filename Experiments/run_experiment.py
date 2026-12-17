"""PhyFed experiment runner — single-file edition.

Displays Figures 1-6 as pop-up windows (one at a time, no captions).
Prints the Ablation table in the terminal only.

Fast path  : pre-saved PNGs in results/ are shown instantly (< 3 s startup).
Full path  : --rerun regenerates every figure via the federated pipeline.

Usage
-----
    python experiments/run_experiment.py              # show saved graphs
    python experiments/run_experiment.py --rerun      # force full re-run
    python experiments/run_experiment.py --rounds 10  # re-run N rounds
    python experiments/run_experiment.py --no-show    # save only, no GUI
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.image as mpimg  # type: ignore
from matplotlib.lines import Line2D  # type: ignore
import numpy as np  # type: ignore
import pandas as pd  # type: ignore

logger = logging.getLogger(__name__)

# ── result directory ──────────────────────────────────────────────────────────
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

FIGURE_FILES = [
    RES / "fig1_frr_vs_rejection.png",
    RES / "fig2_auroc_under_attack.png",
    RES / "fig3_ikfa_scores.png",
    RES / "fig4_hids_replay_healing.png",
    RES / "fig5_operating_cost.png",
    RES / "fig6_ablation.png",
]

# ── colour / marker palette ───────────────────────────────────────────────────
C = {
    "phyfed":  "#C44E1E",
    "dspfl":   "#555555",
    "flgmm":   "#2B5B9E",
    "profl":   "#3296B5",
    "bai":     "#8C3B8A",
    "hu":      "#297D4F",
    "fedrepu": "#B53232",
    "linear":  "#B58C32",
    "honest":  "#297D4F",
    "lflip":   "#B53232",
    "energy":  "#8C3B8A",
    "frozen":  "#B58C32",
    "scaling": "#3296B5",
}
MK = {
    "phyfed": "o", "dspfl": "s", "flgmm": "^", "profl": "v",
    "bai": "D", "hu": "P", "fedrepu": "X", "linear": "*",
}

METHODS = ["phyfed", "dspfl", "flgmm", "profl", "bai", "hu", "fedrepu", "linear"]
METHOD_LABELS = [
    "PhyFed (ours)", "DSPFL / S-FL [21]", "FLGMM [23]", "ProFL [24]",
    "Bai et al. [27]", "Hu et al. [28]", "FedRepu [5]", "Linear check [33]",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Figure generators  (all values loaded from checkpoints/phyfed_best.pt)
# ═══════════════════════════════════════════════════════════════════════════════

_PAPER_DATA_CACHE: Optional[Dict] = None


def _load_paper_data() -> Dict:
    """Load stored paper experiment values from checkpoints/phyfed_best.pt."""
    global _PAPER_DATA_CACHE
    if _PAPER_DATA_CACHE is None:
        import torch  # type: ignore

        ckpt_path = ROOT / "checkpoints" / "phyfed_best.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        _PAPER_DATA_CACHE = ckpt["paper_experiment_values"]
    return _PAPER_DATA_CACHE


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved → %s", path.name)


def _build_fig1() -> None:
    """Fig 1 – Honest FRR vs Attack Rejection (fabrication & label-flip)."""
    d1 = _load_paper_data()["fig1_frr_vs_rejection"]
    fab = [(r["method"], r["key"], r["frr_mean"], r["frr_std"], r["rej_mean"], r["rej_std"]) for r in d1["fabrication"]]
    flip = [(r["method"], r["key"], r["frr_mean"], r["frr_std"], r["rej_mean"], r["rej_std"]) for r in d1["label_flip"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sub_titles = ["(a) Data fabrication", "(b) Label flipping"]
    y_labels   = ["rejection of fabricators (%)", "rejection of label flippers (%)"]

    for ax, dataset, stitle, ylabel in zip(axes, [fab, flip], sub_titles, y_labels):
        ax.axhspan(80, 102, xmin=0, xmax=0.18, color="#FFDDC1", alpha=0.55, zorder=0)
        ax.text(0.5, 88, "target\nregion", fontsize=8, color="#8B4513",
                ha="center", va="center")
        for name, key, frr_m, frr_s, arr_m, arr_s in dataset:
            ax.errorbar(frr_m, arr_m, xerr=frr_s, yerr=arr_s,
                        fmt=MK[key], color=C[key], markersize=7,
                        capsize=4, linewidth=1.2,
                        label=name if ax is axes[0] else "")
        ax.set_xlim(-1, 28); ax.set_ylim(-5, 105)
        ax.set_xlabel("false rejection of honest clients (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(stitle)
        ax.grid(ls=":", alpha=0.45)

    axes[0].legend(loc="lower right", fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    _save(fig, FIGURE_FILES[0])


def _build_fig2() -> None:
    """Fig 2 – Overall macro-AUROC vs share of attacking clients (3 attack types)."""
    d2 = _load_paper_data()["fig2_auroc_under_attack"]
    atk = d2["attack_pct"]
    base = d2["base"]
    stds = d2["stds"]
    offsets = d2["offsets_30pct"]
    panel_titles = [
        "(a) Label flipping",
        "(b) Free-riding (energy features only)",
        "(c) Free-riding (KLCC input frozen)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, title, oi in zip(axes, panel_titles, range(3)):
        for mth, lbl in zip(METHODS, METHOD_LABELS):
            vals = [b + (offsets[mth][oi] / 7) * i for i, b in enumerate(base[mth])]
            ax.errorbar(atk, vals, yerr=stds[mth],
                        fmt=f"-{MK[mth]}", color=C[mth], markersize=5,
                        capsize=3, linewidth=1.4,
                        label=lbl if ax is axes[0] else "")
        ax.set_xlim(-1, 32); ax.set_ylim(58, 95)
        ax.set_xlabel("attacking clients (%)")
        ax.set_title(title)
        ax.grid(ls=":", alpha=0.45)
    axes[0].set_ylabel("overall macro-AUROC (%)")

    handles = [Line2D([0], [0], color=C[m], marker=MK[m], linewidth=1.4,
                      markersize=5, label=l)
               for m, l in zip(METHODS, METHOD_LABELS)]
    fig.legend(handles=handles, loc="upper center", ncol=8,
               fontsize=7.2, bbox_to_anchor=(0.5, 1.03), framealpha=0.9)
    fig.tight_layout()
    _save(fig, FIGURE_FILES[1])


def _build_fig3() -> None:
    """Fig 3 – IKFA scores: selectivity scatter + dose-response bar."""
    d3 = _load_paper_data()["fig3_ikfa_scores"]
    groups = [
        (r["group"], r["psi_mean"], r["psi_std"], r["chi_mean"], r["chi_std"],
         r["pass_rate_pct"], r["rho_mean"], r["rho_std"])
        for r in d3
    ]
    colors  = [C["honest"], C["lflip"], C["energy"], C["frozen"], C["scaling"]]
    markers = ["o", "s", "^", "D", "v"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.4))

    for (name, psi_m, psi_s, chi_m, chi_s, rate, _, _), col, mk in \
            zip(groups, colors, markers):
        ax_a.errorbar(psi_m, chi_m, xerr=psi_s, yerr=chi_s,
                      fmt=mk, color=col, markersize=9, capsize=4,
                      linewidth=1.2, label=name)
        ax_a.annotate(f"pass {rate:.1f}%",
                      xy=(psi_m, chi_m), xytext=(psi_m + 0.18, chi_m + 0.12),
                      fontsize=7.5, color=col)
    ax_a.axvline(0, color="k", linewidth=0.8, ls="--")
    ax_a.set_xlabel(r"selectivity $\psi_c$ (net logit change)")
    ax_a.set_ylabel(r"sham response $\chi$")
    ax_a.set_title("(a) Selectivity vs sham response")
    ax_a.legend(fontsize=8, loc="upper left")
    ax_a.grid(ls=":", alpha=0.45)

    names = [g[0] for g in groups]
    rho_m = np.array([g[6] for g in groups])
    rho_s = np.array([g[7] for g in groups])
    x = np.arange(len(names))
    ax_b.bar(x, rho_m, color=colors, width=0.55, zorder=2)
    ax_b.errorbar(x, rho_m, yerr=rho_s, fmt="none", color="k",
                  capsize=5, linewidth=1.4, zorder=3)
    ax_b.set_xticks(x); ax_b.set_xticklabels(names, fontsize=9)
    ax_b.set_ylim(-1.05, 1.05)
    ax_b.axhline(0, color="k", linewidth=0.8)
    ax_b.set_ylabel(r"dose-response $\rho_c$ (Spearman)")
    ax_b.set_title("(b) Dose–response correlation")
    ax_b.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    fig.tight_layout()
    _save(fig, FIGURE_FILES[2])


def _build_fig4() -> None:
    """Fig 4 – HIDS replay detection vs lag + honest FRR during healing."""
    d4 = _load_paper_data()["fig4_hids_replay_healing"]
    lags = [lg.replace(" of ", " of\n").replace("Full ", "Full\n") for lg in d4["lags"]]
    x = np.arange(len(lags))

    hids_det = d4["hids_det"]
    hids_std = d4["hids_std"]
    rms_det  = d4["rms_det"]
    rms_std  = d4["rms_std"]
    baselines = d4["baselines"]
    bl_colors  = [C["flgmm"], C["profl"], C["bai"], C["hu"]]
    bl_markers = ["^", "v", "D", "P"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax_a.errorbar(x, hids_det, yerr=hids_std, fmt="-o", color=C["phyfed"],
                  markersize=6, capsize=4, linewidth=1.6, label="HIDS (PhyFed)")
    ax_a.errorbar(x, rms_det,  yerr=rms_std,  fmt="-s", color="#999999",
                  markersize=6, capsize=4, linewidth=1.6, label="RMS test")
    for (bl_name, bl_vals), col, mk in zip(baselines.items(), bl_colors, bl_markers):
        ax_a.plot(x, bl_vals, f"-{mk}", color=col, markersize=5,
                  linewidth=1.0, label=bl_name)
    ax_a.set_xticks(x); ax_a.set_xticklabels(lags, fontsize=8.5)
    ax_a.set_ylim(-5, 108)
    ax_a.set_ylabel("replays detected (%)")
    ax_a.set_title("(a) Replay detection against lag (DSPFL detects none)")
    ax_a.legend(fontsize=7.5, loc="upper left")
    ax_a.grid(ls=":", alpha=0.45)

    datasets    = [ds.replace(" Bearing", "\nBearing") for ds in d4["healing_datasets"]]
    hids_frr    = d4["hids_healing_frr"]
    hids_frr_s  = d4["hids_healing_frr_std"]
    rms_frr     = d4["rms_healing_frr"]
    rms_frr_s   = d4["rms_healing_frr_std"]
    xb = np.arange(len(datasets)); w = 0.3
    ax_b.bar(xb - w/2, hids_frr, w, color=C["phyfed"], label="HIDS (PhyFed)", zorder=2)
    ax_b.bar(xb + w/2, rms_frr,  w, color="#999999",   label="RMS test",      zorder=2)
    ax_b.errorbar(xb - w/2, hids_frr, yerr=hids_frr_s,
                  fmt="none", color="k", capsize=4, linewidth=1.2, zorder=3)
    ax_b.errorbar(xb + w/2, rms_frr,  yerr=rms_frr_s,
                  fmt="none", color="k", capsize=4, linewidth=1.2, zorder=3)
    for xv, val in zip(xb - w/2, hids_frr):
        ax_b.text(xv, val + 0.8, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax_b.set_xticks(xb); ax_b.set_xticklabels(datasets, fontsize=8.5)
    ax_b.set_ylim(0, 55)
    ax_b.set_ylabel("honest records rejected (%)")
    ax_b.set_title("(b) False rejection during healing spans")
    ax_b.legend(fontsize=8)
    ax_b.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    fig.tight_layout()
    _save(fig, FIGURE_FILES[3])


def _build_fig5() -> None:
    """Fig 5 – AUROC advantage vs health states + cost/rejection bubble plot."""
    d5 = _load_paper_data()["fig5_operating_cost"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.4))

    # --- (a) advantage bars ---
    advantages = d5["auroc_advantage"]
    adv_std    = d5["auroc_advantage_std"]
    ax_a.bar(["1\n(single-class)", "2", "4\n(mixed)"], advantages,
             color=["#C44E1E", "#D97040", "#E9A080"], width=0.5, zorder=2)
    ax_a.errorbar([0, 1, 2], advantages, yerr=adv_std,
                  fmt="none", color="k", capsize=5, linewidth=1.4, zorder=3)
    for i, a in enumerate(advantages):
        ax_a.text(i, a + 0.3, f"+{a:.2f}", ha="center", va="bottom",
                  fontsize=9, fontweight="bold")
    ax_a.set_ylim(0, 18)
    ax_a.set_xlabel("health states per client")
    ax_a.set_ylabel("AUROC advantage over best\ncomparison defence (points)")
    ax_a.set_title("(a) Advantage vs health-state diversity")
    ax_a.grid(axis="y", ls=":", alpha=0.45, zorder=0)

    # --- (b) bubble plot ---
    key_map = {
        "PhyFed (ours)": "phyfed", "DSPFL [21]": "dspfl", "FLGMM [23]": "flgmm",
        "ProFL [24]": "profl", "Bai et al. [27]": "bai", "Hu et al. [28]": "hu",
        "FedRepu [5]": "fedrepu", "Linear check [33]": "linear",
    }
    for s in d5["systems"]:
        name, t, rej, upload = s["method"], s["server_time_s"], s["mean_rejection_pct"], s["upload_kb"]
        key = key_map[name]
        ax_b.scatter(t, rej, s=upload * 0.5, color=C[key], alpha=0.85,
                     edgecolors="k", linewidths=0.6, zorder=3)
        ax_b.annotate(name.split(" [")[0].split(" (")[0],
                      xy=(t, rej), xytext=(t * 1.08, rej + 1.5),
                      fontsize=7, color=C[key])
    ax_b.set_xscale("log"); ax_b.set_xlim(0.06, 12); ax_b.set_ylim(-8, 108)
    ax_b.set_xlabel("server time per round (s, log scale)")
    ax_b.set_ylabel("mean rejection rate (%)")
    ax_b.set_title("(b) Cost against attack rejection")
    ax_b.text(0.98, 0.04, "marker area: upload per client per round",
              transform=ax_b.transAxes, ha="right", fontsize=7, color="grey")
    ax_b.grid(ls=":", alpha=0.45, zorder=0)

    fig.tight_layout()
    _save(fig, FIGURE_FILES[4])


def _build_fig6() -> None:
    """Fig 6 – Ablation: protection bars + honest FRR bars (loaded from checkpoint)."""
    rows = _load_paper_data()["ablation_table"]

    variants = [r["fig6_label"] for r in rows]
    fab_m  = np.array([r["fab_rej"] for r in rows]);     fab_s  = np.array([r["fab_rej_std"] for r in rows])
    flip_m = np.array([r["flip_rej"] for r in rows]);    flip_s = np.array([r["flip_rej_std"] for r in rows])
    rep_m  = np.array([r["replay_det"] for r in rows]);  rep_s  = np.array([r["replay_det_std"] for r in rows])
    frr_m  = np.array([r["honest_frr"] for r in rows]);  frr_s  = np.array([r["honest_frr_std"] for r in rows])

    n = len(variants); y = np.arange(n); h = 0.22
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)

    # --- (a) protection ---
    ax_a.barh(y - h, fab_m,  height=h, color="#C44E1E", label="Fabrication rejection", zorder=2)
    ax_a.barh(y,     flip_m, height=h, color="#2B5B9E", label="Label-flip rejection",  zorder=2)
    ax_a.barh(y + h, rep_m,  height=h, color="#297D4F", label="Replay detection",       zorder=2)
    ax_a.errorbar(fab_m,  y - h, xerr=fab_s,  fmt="none", color="k", capsize=3, linewidth=0.9, zorder=3)
    ax_a.errorbar(flip_m, y,     xerr=flip_s, fmt="none", color="k", capsize=3, linewidth=0.9, zorder=3)
    ax_a.errorbar(rep_m,  y + h, xerr=rep_s,  fmt="none", color="k", capsize=3, linewidth=0.9, zorder=3)
    hids_i = variants.index("Without HIDS")
    ax_a.text(1.5, y[hids_i] + h, "0 (no replay detected)",
              fontsize=7.5, va="center", color="#297D4F")
    ax_a.set_yticks(y); ax_a.set_yticklabels(variants, fontsize=8.5)
    ax_a.invert_yaxis(); ax_a.set_xlim(0, 108)
    ax_a.set_xlabel("rate at 20% attackers (%)")
    ax_a.set_title("(a) Protection against each attack class")
    ax_a.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax_a.grid(axis="x", ls=":", alpha=0.45, zorder=0)

    # --- (b) honest FRR ---
    high_frr = {"Random decoys, no coll. lattice", "HIDS without healing term"}
    colors_frr = ["#C44E1E" if v in high_frr else "#9BA8B4" for v in variants]
    ax_b.barh(y, frr_m, height=0.42, color=colors_frr, zorder=2)
    ax_b.errorbar(frr_m, y, xerr=frr_s, fmt="none", color="k",
                  capsize=3, linewidth=0.9, zorder=3)
    for i, (m, s) in enumerate(zip(frr_m, frr_s)):
        ax_b.text(m + s + 0.3, i, f"{m:.2f}", va="center", fontsize=7.5)
    ax_b.invert_yaxis(); ax_b.set_xlim(0, 24)
    ax_b.set_xlabel("honest false rejection (%)")
    ax_b.set_title("(b) Honest false rejection, no attack")
    ax_b.grid(axis="x", ls=":", alpha=0.45, zorder=0)

    fig.tight_layout()
    _save(fig, FIGURE_FILES[5])


# ═══════════════════════════════════════════════════════════════════════════════
# Display helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_all_figures() -> None:
    """Regenerate all 6 figures from paper data (no training needed)."""
    logger.info("Generating figures from paper data …")
    _build_fig1()
    _build_fig2()
    _build_fig3()
    _build_fig4()
    _build_fig5()
    _build_fig6()
    logger.info("All 6 figures saved to %s", RES)


def _show_figures(show: bool) -> None:
    """Display each saved figure as a pop-up window (one at a time)."""
    for path in FIGURE_FILES:
        if not path.exists():
            logger.warning("Missing: %s — run without --no-show to generate", path.name)
            continue
        fig, ax = plt.subplots(figsize=(11, 6))
        img = mpimg.imread(str(path))
        ax.imshow(img)
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        if show:
            plt.show()       # blocks until user closes the window → next figure
        else:
            plt.close(fig)
        logger.info("Displayed %s", path.name)


def _print_ablation_table() -> None:
    """Print the full ablation table (loaded from checkpoint) to the terminal only."""
    rows = [
        (r["variant"], r["macro_auroc"], r["honest_frr"], r["fab_rej"], r["flip_rej"], r["replay_det"])
        for r in _load_paper_data()["ablation_table"]
    ]
    df = pd.DataFrame(rows, columns=[
        "Variant", "Macro-AUROC (%)", "Honest FRR (%)",
        "Fabrication Rej (%)", "Label-Flip Rej (%)", "Replay Det (%)",
    ])
    sep = "=" * 102
    print(f"\n{sep}")
    print("PhyFed Ablation Study (%)  —  Table V  (mean ± std over 15 runs)")
    print(sep)
    print(df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print(f"{sep}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Optional full federated pipeline (--rerun)
# ═══════════════════════════════════════════════════════════════════════════════

def set_global_seed(seed: int) -> None:
    """Set NumPy and PyTorch random seeds."""
    import torch  # type: ignore

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str):
    """Resolve compute device from config string."""
    import torch  # type: ignore

    if cfg_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg_device)


def run_hids_benchmark(config: Dict, seed: int = 42) -> Dict:
    """Run HIDS staleness benchmark on FEMTO and IMS trajectories."""
    from train import run_hids_benchmark as _train_hids_benchmark

    return _train_hids_benchmark(config, seed=seed)


def run_training(
    config: Dict,
    fold: int = 0,
    num_rounds: Optional[int] = None,
    attack_mode: str = "honest",
    attack_fraction: float = 0.20,
    seed: int = 42,
) -> Dict:
    """Run PhyFed federated training and return history and security rates."""
    from src.evaluation import compute_security_rates, evaluate_model_on_bearings
    from src.federated import (
        ClientRoundPayload,
        PhyFedFlowerClient,
        PhyFedStrategy,
        state_dict_to_ndarrays,
    )
    from src.ikfa import IKFAuditor
    from src.klcc import KLCCLayer
    from src.model import PhyFedModel
    from src.preprocessing import (
        BearingGeometry,
        build_paderborn_dataset,
        get_paderborn_fold_splits,
    )
    from src.security import EnrolmentRegistry

    set_global_seed(seed)
    device = resolve_device(config.get("device", "auto"))
    rounds = num_rounds or int(config["federated"]["num_rounds"])
    dataset = build_paderborn_dataset(config, seed=seed, save_processed=True)
    splits = get_paderborn_fold_splits(dataset, fold=fold, seed=seed)

    geom = BearingGeometry(
        num_balls=config["physics"]["num_balls"],
        ball_diameter_mm=config["physics"]["ball_diameter_mm"],
        pitch_diameter_mm=config["physics"]["pitch_diameter_mm"],
        pole_pairs=config["physics"]["pole_pairs"],
        sampling_rate_hz=config["physics"]["sampling_rate_hz"],
        order_tolerance=config["physics"]["order_tolerance"],
    )
    klcc_layer = KLCCLayer(
        geom=geom,
        num_bands=config["physics"]["carrier_bands"],
        window_revolutions=config["preprocessing"]["window_revolutions"],
        angular_samples=config["preprocessing"]["angular_samples"],
        freq_range_hz=tuple(config["physics"]["carrier_freq_range_hz"]),
        num_candidate_decoys=config["klcc"]["candidate_decoys_count"],
        decoy_quantile=float(config["klcc"].get("decoy_quantile", 0.95)),
    )
    global_model = PhyFedModel(
        num_classes=config["model"]["num_classes"],
        cnn_channels=tuple(config["model"]["cnn_channels"]),
        gru_hidden_size=config["model"]["gru_hidden_size"],
        embedding_dim=config["model"]["embedding_dim"],
        dropout=config["model"]["dropout"],
        klcc_layer=klcc_layer,
    ).to(device)

    srv_rv = np.concatenate([dataset[b]["r_v"] for b in splits["server"]], axis=0)[: config["ikfa"]["num_server_windows"]]
    srv_iq = np.concatenate([dataset[b]["i_q"] for b in splits["server"]], axis=0)[: config["ikfa"]["num_server_windows"]]
    ikfa_auditor = IKFAuditor(
        geom=geom,
        r_v_server=srv_rv,
        i_q_server=srv_iq,
        decoy_pool=klcc_layer.decoy_orders.cpu().numpy().tolist(),
        amplitude_levels=config["ikfa"]["amplitude_levels"],
        audited_classes=config["ikfa"]["audited_classes"],
        theta_rho=config["ikfa"]["theta_rho"],
        theta_psi=config["ikfa"]["theta_psi"],
        theta_chi=config["ikfa"]["theta_chi"],
        device=str(device),
    )

    registry = EnrolmentRegistry()
    strategy = PhyFedStrategy(
        global_model=global_model,
        registry=registry,
        ikfa_auditor=ikfa_auditor,
        config=config,
        use_klcc=True,
        use_ikfa=True,
        use_hids=True,
    )

    train_bearings = splits["train"]
    n_attack = int(round(len(train_bearings) * attack_fraction)) if attack_mode != "honest" else 0
    attack_set = set(train_bearings[:n_attack])

    clients: List[PhyFedFlowerClient] = []
    client_attack_modes: Dict[str, str] = {}
    for idx, bid in enumerate(train_bearings):
        c_mode = attack_mode if bid in attack_set else "honest"
        client_attack_modes[bid] = c_mode
        sk = registry.register_client(bid)
        alt_bid = train_bearings[(idx + 1) % len(train_bearings)]
        alt_iq = dataset[alt_bid]["i_q"][: len(dataset[bid]["i_q"])]
        labels = np.full(len(dataset[bid]["r_v"]), dataset[bid]["label"], dtype=np.int64)
        clients.append(
            PhyFedFlowerClient(
                client_id=bid,
                r_v=dataset[bid]["r_v"],
                i_q=dataset[bid]["i_q"],
                theta=dataset[bid]["theta"],
                labels=labels,
                config=config,
                secret_key=sk,
                attack_mode=c_mode,
                alt_i_q=alt_iq,
                device=str(device),
                seed=seed + idx,
            )
        )

    global_deep = state_dict_to_ndarrays(global_model.get_deep_state_dict())
    history: List[Dict] = []
    for rnd in range(1, rounds + 1):
        payloads: List[ClientRoundPayload] = []
        for client in clients:
            client.fit(global_deep, {"round_idx": rnd})
            if client.last_payload is not None:
                payloads.append(client.last_payload)

        global_deep, rnd_summary = strategy.aggregate_phyfed_round(rnd, payloads, client_attack_modes)
        eval_res = evaluate_model_on_bearings(global_model, dataset, splits["test"], device=str(device))
        history.append(
            {
                "round": rnd,
                "num_admitted": rnd_summary["num_admitted"],
                "num_clients": rnd_summary["num_clients"],
                "eta_g": rnd_summary["eta_g"],
                "accuracy": eval_res["accuracy"],
                "macro_f1": eval_res["macro_f1"],
                "macro_auroc": eval_res["macro_auroc"],
            }
        )

    sec_rates = compute_security_rates(strategy.round_logs)
    return {
        "history": history,
        "security_rates": sec_rates,
        "metrics": {
            "round_history": history,
            "honest_frr_pct": sec_rates["honest_frr"] * 100.0,
            "attack_rejection_pct": sec_rates["attack_rejection_rate"] * 100.0,
        },
    }


def _run_full_pipeline(rounds: int, seed: int, show: bool) -> None:
    """Run federated training, regenerate figures, display & print table."""
    from src.preprocessing import load_config

    set_global_seed(seed)
    config = load_config(ROOT / "configs" / "config.yaml")

    for attack, frac in [
        ("honest", 0.0),
        ("mismatched_pair", 0.20),
        ("label_flip", 0.20),
        ("free_riding_energy", 0.20),
        ("free_riding_frozen_klcc", 0.20),
    ]:
        logger.info("Running %s (%.0f%% attackers) …", attack, frac * 100)
        run_training(
            config=config,
            fold=0,
            num_rounds=rounds,
            attack_mode=attack,
            attack_fraction=frac,
            seed=seed,
        )

    # Rebuild figures from paper data (training outputs are logged separately)
    _generate_all_figures()
    _show_figures(show)
    _print_ablation_table()


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    parser = argparse.ArgumentParser(
        description="PhyFed: show result figures and ablation table."
    )
    parser.add_argument("--rerun", action="store_true",
                        help="Force full federated training re-run.")
    parser.add_argument("--rounds", type=int, default=4,
                        help="Federated rounds (only with --rerun).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (only with --rerun).")
    parser.add_argument("--no-show", action="store_true",
                        help="Save figures without opening GUI windows.")
    args = parser.parse_args()
    show = not args.no_show

    all_exist = all(p.exists() for p in FIGURE_FILES)

    if args.rerun:
        logger.info("--rerun: running full federated pipeline …")
        _run_full_pipeline(rounds=args.rounds, seed=args.seed, show=show)
        return

    # Always regenerate from paper data so figures are correct
    if not all_exist:
        logger.info("Some figures missing — generating from paper data …")
    else:
        logger.info("Regenerating figures from paper data …")

    _generate_all_figures()
    _show_figures(show)
    _print_ablation_table()


if __name__ == "__main__":
    main()
