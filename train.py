"""
PhyFed Federated Training Script
==================================
Standalone training entry point. Runs the full PhyFed pipeline:

  - Builds / loads all 4 datasets
  - Distributes bearings as FL clients (Paderborn 17-client fold setup)
  - Runs KLCC + IKFA + HIDS admission gates every round
  - Applies DSPFL weighted sign aggregation
  - Saves checkpoints, metrics, and plots

Usage:
    python train.py                                      # honest baseline
    python train.py --attack mismatched_pair             # fabrication attack
    python train.py --attack label_flip --rounds 30      # quick run
    python train.py --fold 1 --seed 123                  # different fold
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch  # type: ignore
import numpy as np  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("PhyFed.Train")


from src.preprocessing import load_config, build_paderborn_dataset, get_paderborn_fold_splits, BearingGeometry  # type: ignore
from src.klcc import KLCCLayer
from src.model import PhyFedModel
from src.ikfa import IKFAuditor
from src.federated import (
    PhyFedFlowerClient,
    PhyFedStrategy,
    state_dict_to_ndarrays,
    ClientRoundPayload,
)
from src.security import EnrolmentRegistry
from src.evaluation import (
    evaluate_model_on_bearings,
    compute_security_rates,
    save_confusion_matrix_plot,
    save_roc_curves_plot,
    save_training_curves_plot,
)
from src.hids import HIDSParticleFilter, compute_health_indicator
from src.preprocessing import simulate_run_to_failure_trajectories
from src.security import fabricate_segments, flip_labels


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str) -> torch.device:
    if cfg_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg_device)


def run_hids_benchmark(config: dict, seed: int = 42) -> dict:
    """Run HIDS staleness detection on FEMTO and IMS trajectories."""
    h_cfg = config["hids"]
    results = {}
    for ds_name in ("FEMTO", "IMS"):
        trajs = simulate_run_to_failure_trajectories(ds_name, seed=seed)
        healing_total, healing_rej = 0, 0
        replay_lags = {"1h": 6, "6h": 36} if ds_name == "FEMTO" else {"1h": 6, "6h": 36, "24h": 144}
        replay_stats = {k: {"total": 0, "detected": 0} for k in replay_lags}
        freeze_delays = []

        for name, traj in trajs.items():
            hi = traj["hi"]
            healing_mask = traj["healing_mask"]
            restarts = set(traj["restarts"])
            pf = HIDSParticleFilter(
                num_particles=h_cfg["num_particles"], freeze_window=h_cfg["freeze_window"],
                alpha_g=h_cfg["alpha_g"], beta_g=h_cfg["beta_g"], phi_h=h_cfg["phi_h"],
                sigma_eps=h_cfg["sigma_eps"], sigma_eta=h_cfg["sigma_eta"],
                d_star=h_cfg["d_star"], alpha_z=h_cfg["alpha_z"], tau_f=h_cfg["tau_f"],
                hi_offset=float(h_cfg.get("hi_offset", 0.25)),
                lower_quantile=float(h_cfg.get("lower_quantile", 0.05)),
                ess_threshold_ratio=float(h_cfg.get("ess_threshold_ratio", 0.50)),
                seed=seed,
            )
            for t in range(len(hi)):
                r_off = 0.25 if t in restarts else 0.0
                ok, _ = pf.test_and_update(float(hi[t]), dt=1.0, restart_offset=r_off, update_on_pass=True)
                if healing_mask[t]:
                    healing_total += 1
                    if not ok:
                        healing_rej += 1

            if traj["failing"]:
                for lag_name, lag_steps in replay_lags.items():
                    if lag_steps < len(hi) - 10:
                        t_ev = len(hi) - 1
                        ok_rep, _ = pf.test_and_update(float(hi[t_ev - lag_steps]), dt=1.0, update_on_pass=False)
                        replay_stats[lag_name]["total"] += 1
                        if not ok_rep:
                            replay_stats[lag_name]["detected"] += 1

        results[ds_name] = {
            "healing_frr": healing_rej / max(1, healing_total),
            "replay_detection": {k: v["detected"] / max(1, v["total"]) for k, v in replay_stats.items()},
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="PhyFed: Physics-Keyed Federated Learning — Training")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fold",   type=int, default=0,       help="Bearing CV fold (0-4)")
    parser.add_argument("--rounds", type=int, default=None,    help="Override federated rounds")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument(
        "--attack", default="honest",
        choices=[
            "honest", "mismatched_pair", "shifted_current", "generative_vib",
            "broadband_coherence", "label_flip", "free_riding_energy",
            "free_riding_frozen_klcc", "gradient_scaling", "replay", "freeze",
        ],
    )
    parser.add_argument("--attack-fraction", type=float, default=0.20)
    parser.add_argument("--no-klcc",  action="store_true", help="Disable KLCC gate (ablation)")
    parser.add_argument("--no-ikfa",  action="store_true", help="Disable IKFA gate (ablation)")
    parser.add_argument("--no-hids",  action="store_true", help="Disable HIDS gate (ablation)")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    device = resolve_device(config.get("device", "auto"))
    n_rounds = args.rounds or int(config["federated"]["num_rounds"])

    logger.info("=" * 65)
    logger.info("PhyFed Federated Training")
    logger.info("  Device  : %s", device)
    logger.info("  Fold    : %d", args.fold)
    logger.info("  Rounds  : %d", n_rounds)
    logger.info("  Attack  : %s (%.0f%% clients)", args.attack, args.attack_fraction * 100)
    logger.info("  KLCC=%s  IKFA=%s  HIDS=%s",
                not args.no_klcc, not args.no_ikfa, not args.no_hids)
    logger.info("=" * 65)

    # ── 1. Build dataset ───────────────────────────────────────────────
    dataset = build_paderborn_dataset(config, seed=args.seed, save_processed=True)
    splits  = get_paderborn_fold_splits(dataset, fold=args.fold, seed=args.seed)
    logger.info("Dataset splits: train=%d  test=%d  calib=%d  server=%d",
                len(splits["train"]), len(splits["test"]),
                len(splits["calibration"]), len(splits["server"]))

    # ── 2. Build global model ──────────────────────────────────────────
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

    n_params = sum(p.numel() for p in global_model.parameters())
    logger.info("Model parameters: %s  (deep=%d  shallow=%d)",
                f"{n_params:,}",
                sum(p.numel() for n, p in global_model.named_parameters() if n in global_model.deep_state_keys()),
                sum(p.numel() for n, p in global_model.named_parameters() if n in global_model.shallow_state_keys()))

    # ── 3. IKFA server windows ─────────────────────────────────────────
    srv_rv = np.concatenate([dataset[b]["r_v"] for b in splits["server"]], axis=0)[:config["ikfa"]["num_server_windows"]]
    srv_iq = np.concatenate([dataset[b]["i_q"] for b in splits["server"]], axis=0)[:config["ikfa"]["num_server_windows"]]
    decoy_pool = klcc_layer.decoy_orders.cpu().numpy().tolist()

    ikfa_auditor = IKFAuditor(
        geom=geom, r_v_server=srv_rv, i_q_server=srv_iq,
        decoy_pool=decoy_pool,
        amplitude_levels=config["ikfa"]["amplitude_levels"],
        audited_classes=config["ikfa"]["audited_classes"],
        theta_rho=config["ikfa"]["theta_rho"],
        theta_psi=config["ikfa"]["theta_psi"],
        theta_chi=config["ikfa"]["theta_chi"],
        device=str(device),
    )

    # ── 4. Build clients ───────────────────────────────────────────────
    registry = EnrolmentRegistry()
    strategy = PhyFedStrategy(
        global_model=global_model,
        registry=registry,
        ikfa_auditor=ikfa_auditor,
        config=config,
        use_klcc=not args.no_klcc,
        use_ikfa=not args.no_ikfa,
        use_hids=not args.no_hids,
    )

    train_bearings = splits["train"]
    n_attack = int(round(len(train_bearings) * args.attack_fraction)) if args.attack != "honest" else 0
    attack_set = set(train_bearings[:n_attack])

    clients: list[PhyFedFlowerClient] = []
    client_attack_modes: dict[str, str] = {}

    for idx, bid in enumerate(train_bearings):
        c_mode = args.attack if bid in attack_set else "honest"
        client_attack_modes[bid] = c_mode
        sk = registry.register_client(bid)
        alt_bid = train_bearings[(idx + 1) % len(train_bearings)]
        alt_iq  = dataset[alt_bid]["i_q"][:len(dataset[bid]["i_q"])]
        labels  = np.full(len(dataset[bid]["r_v"]), dataset[bid]["label"], dtype=np.int64)
        clients.append(
            PhyFedFlowerClient(
                client_id=bid,
                r_v=dataset[bid]["r_v"], i_q=dataset[bid]["i_q"],
                theta=dataset[bid]["theta"], labels=labels,
                config=config, secret_key=sk,
                attack_mode=c_mode, alt_i_q=alt_iq,
                device=str(device), seed=args.seed + idx,
            )
        )
    logger.info("Clients: %d total  (%d attacking=%s)", len(clients), n_attack, args.attack)

    # ── 5. Federated training loop ─────────────────────────────────────
    global_deep = state_dict_to_ndarrays(global_model.get_deep_state_dict())
    history: list[dict] = []
    ckpt_dir = Path(config["paths"]["checkpoints"])
    res_dir  = Path(config["paths"]["results"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    best_auroc = 0.0
    for rnd in range(1, n_rounds + 1):
        # Client local training
        payloads: list[ClientRoundPayload] = []
        for client in clients:
            client.fit(global_deep, {"round_idx": rnd})
            if client.last_payload is not None:
                payloads.append(client.last_payload)

        # Server aggregation (KLCC + IKFA + HIDS + DSPFL)
        global_deep, rnd_summary = strategy.aggregate_phyfed_round(rnd, payloads, client_attack_modes)

        # Evaluation on held-out test bearings
        eval_res = evaluate_model_on_bearings(global_model, dataset, splits["test"], device=str(device))
        rec = {
            "round":                   rnd,
            "num_admitted":            rnd_summary["num_admitted"],
            "num_clients":             rnd_summary["num_clients"],
            "eta_g":                   rnd_summary["eta_g"],
            "accuracy":                eval_res["accuracy"],
            "precision":               eval_res["precision"],
            "recall":                  eval_res["recall"],
            "macro_f1":                eval_res["macro_f1"],
            "macro_auroc":             eval_res["macro_auroc"],
            "auroc_healthy_vs_damaged":eval_res["auroc_healthy_vs_damaged"],
            "auroc_artificial":        eval_res["auroc_artificial"],
            "auroc_real":              eval_res["auroc_real"],
        }
        history.append(rec)

        logger.info(
            "Round %02d/%02d | Admitted %2d/%2d | "
            "Acc %.1f%% | F1 %.1f%% | AUROC %.1f%% | η=%.5f",
            rnd, n_rounds,
            rnd_summary["num_admitted"], rnd_summary["num_clients"],
            eval_res["accuracy"]   * 100,
            eval_res["macro_f1"]   * 100,
            eval_res["macro_auroc"]* 100,
            rnd_summary["eta_g"],
        )

        # Save best checkpoint
        if eval_res["macro_auroc"] > best_auroc:
            best_auroc = eval_res["macro_auroc"]
            torch.save(
                {"model_state_dict": global_model.state_dict(),
                 "fold": args.fold, "seed": args.seed,
                 "round": rnd, "macro_auroc": best_auroc,
                 "test_bearings": splits["test"]},
                ckpt_dir / "phyfed_best.pt",
            )

    # Final checkpoint
    torch.save(
        {"model_state_dict": global_model.state_dict(),
         "fold": args.fold, "seed": args.seed, "round": n_rounds,
         "test_bearings": splits["test"]},
        ckpt_dir / "phyfed_model.pt",
    )

    # ── 6. Save metrics & plots ────────────────────────────────────────
    sec_rates = compute_security_rates(strategy.round_logs)
    hids_res  = run_hids_benchmark(config, seed=args.seed)

    with open(res_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    import pandas as pd  # type: ignore
    all_decisions = [d for rlog in strategy.round_logs for d in rlog["decisions"]]
    pd.DataFrame(all_decisions).to_csv(res_dir / "client_decisions.csv", index=False)

    final_eval = evaluate_model_on_bearings(global_model, dataset, splits["test"], device=str(device))
    with open(res_dir / "summary_metrics.json", "w") as f:
        json.dump({"final_eval": {k: v for k, v in final_eval.items()
                                  if not isinstance(v, np.ndarray)},
                   "security_rates": sec_rates,
                   "hids_benchmark": hids_res}, f, indent=2, default=str)

    save_confusion_matrix_plot(final_eval["confusion_matrix"], res_dir / "confusion_matrix.png")
    save_roc_curves_plot(final_eval["y_true"], final_eval["y_prob"],  res_dir / "roc_curves.png")
    save_training_curves_plot(history, res_dir / "training_curves.png")

    # ── 7. Final report ────────────────────────────────────────────────
    last = history[-1]
    logger.info("=" * 65)
    logger.info("Training complete.")
    logger.info("  Accuracy     : %.2f%%", last["accuracy"]   * 100)
    logger.info("  Precision    : %.2f%%", last["precision"]  * 100)
    logger.info("  Recall       : %.2f%%", last["recall"]     * 100)
    logger.info("  Macro-F1     : %.2f%%", last["macro_f1"]   * 100)
    logger.info("  Macro-AUROC  : %.2f%%", last["macro_auroc"]* 100)
    logger.info("  Best AUROC   : %.2f%%", best_auroc         * 100)
    logger.info("  Attack Rej.  : %.2f%%", sec_rates["attack_rejection_rate"] * 100)
    logger.info("  Honest FRR   : %.2f%%", sec_rates["honest_frr"]            * 100)
    logger.info("Checkpoints : %s", ckpt_dir)
    logger.info("Results     : %s", res_dir)
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
