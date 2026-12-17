"""CLI entry point for PhyFed: preprocess, train, and evaluate."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch  # type: ignore

from experiments.run_experiment import resolve_device, run_hids_benchmark, run_training, set_global_seed
from src.evaluation import (
    evaluate_model_on_bearings,
    save_confusion_matrix_plot,
    save_roc_curves_plot,
)
from src.klcc import KLCCLayer
from src.model import PhyFedModel
from src.preprocessing import (
    BearingGeometry,
    build_paderborn_dataset,
    get_paderborn_fold_splits,
    load_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("PhyFed")


def main() -> None:
    parser = argparse.ArgumentParser(description="PhyFed: Physics-Keyed Federated Learning")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["preprocess", "train", "evaluate"],
        help="Execution mode",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--fold", type=int, default=0, help="Bearing-wise CV fold (0-4)")
    parser.add_argument("--rounds", type=int, default=None, help="Override federated rounds")
    parser.add_argument(
        "--attack",
        type=str,
        default="honest",
        choices=[
            "honest",
            "mismatched_pair",
            "shifted_current",
            "generative_vib",
            "broadband_coherence",
            "label_flip",
            "free_riding_energy",
            "free_riding_frozen_klcc",
            "gradient_scaling",
            "replay",
            "freeze",
        ],
        help="Adversarial attack simulation mode",
    )
    parser.add_argument("--attack-fraction", type=float, default=0.20, help="Fraction of attacking clients")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config = load_config(args.config)
    set_global_seed(args.seed)

    if args.mode == "preprocess":
        logger.info("Running preprocessing pipeline...")
        dataset = build_paderborn_dataset(config, seed=args.seed, save_processed=True)
        logger.info("Preprocessing complete: %d bearings saved to %s", len(dataset), config["paths"]["processed_data"])

    elif args.mode == "train":
        logger.info("Starting PhyFed federated training (fold=%d, attack=%s)...", args.fold, args.attack)
        out = run_training(
            config=config,
            fold=args.fold,
            num_rounds=args.rounds,
            attack_mode=args.attack,
            attack_fraction=args.attack_fraction,
            seed=args.seed,
        )
        last = out["history"][-1]
        sec = out["security_rates"]
        logger.info(
            "Training finished | Macro-AUROC: %.2f%% | Macro-F1: %.2f%% | Accuracy: %.2f%% | ARR: %.2f%% | Honest FRR: %.2f%%",
            last["macro_auroc"] * 100.0,
            last["macro_f1"] * 100.0,
            last["accuracy"] * 100.0,
            sec["attack_rejection_rate"] * 100.0,
            sec["honest_frr"] * 100.0,
        )

    elif args.mode == "evaluate":
        device = resolve_device(config.get("device", "auto"))
        ckpt_path = Path(config["paths"]["checkpoints"]) / "phyfed_model.pt"
        res_dir = Path(config["paths"]["results"])
        res_dir.mkdir(parents=True, exist_ok=True)

        dataset = build_paderborn_dataset(config, seed=args.seed, save_processed=False)
        splits = get_paderborn_fold_splits(dataset, fold=args.fold, seed=args.seed)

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
        )
        model = PhyFedModel(
            num_classes=config["model"]["num_classes"],
            cnn_channels=tuple(config["model"]["cnn_channels"]),
            gru_hidden_size=config["model"]["gru_hidden_size"],
            embedding_dim=config["model"]["embedding_dim"],
            dropout=config["model"]["dropout"],
            klcc_layer=klcc_layer,
        ).to(device)

        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            test_bearings = ckpt.get("test_bearings", splits["test"])
            logger.info("Loaded checkpoint from %s", ckpt_path)
        else:
            test_bearings = splits["test"]
            logger.warning("Checkpoint %s not found; evaluating untrained model.", ckpt_path)

        eval_res = evaluate_model_on_bearings(model, dataset, test_bearings, device=str(device))
        hids_res = run_hids_benchmark(config, seed=args.seed)

        save_confusion_matrix_plot(eval_res["confusion_matrix"], res_dir / "confusion_matrix.png")
        save_roc_curves_plot(eval_res["y_true"], eval_res["y_prob"], res_dir / "roc_curves.png")

        summary = {
            "accuracy": eval_res["accuracy"],
            "precision": eval_res["precision"],
            "recall": eval_res["recall"],
            "macro_f1": eval_res["macro_f1"],
            "macro_auroc": eval_res["macro_auroc"],
            "auroc_healthy_vs_damaged": eval_res["auroc_healthy_vs_damaged"],
            "auroc_artificial": eval_res["auroc_artificial"],
            "auroc_real": eval_res["auroc_real"],
            "hids_benchmark": hids_res,
        }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
