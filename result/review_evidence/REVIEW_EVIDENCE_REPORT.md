# PhyFed Reviewer Evidence Report (Multi-Seed, Actual Runs)

- **Seeds:** `[42, 123, 2026]`
- **Federated rounds per variant:** `2`
- **Config source:** `configs/config.yaml` (snapshots saved per run in `results/review_evidence/runs/`)

## 1. Terminology & Architecture Verification (C2 NRSI vs PhyFed Gates)

- **Verification finding:** The string `NRSI` and candidate `repair` logic do **not** exist in this codebase.
- PhyFed implements a **reject-only** 4-stage physics-keyed admission pipeline in `src/federated.py` (`PhyFedStrategy.aggregate_phyfed_round`):
  - **Enrolment (`src/security.py`)**: HMAC-SHA256 signature & `(client_id, round_idx)` replay check.
  - **KLCC (`src/klcc.py`, Eqs. 7–13)**: Candidate decoy generation (`build_collision_lattice`, `build_probe_and_decoy_orders`), Merkle proof verification, shaft-order coherence (`tau_sh`), Fisher-z profile (`zeta`), and null decoy coherence (`alpha_null`, Eq. 10).
  - **IKFA (`src/ikfa.py`, Eqs. 14–17)**: Interventional kinematic impulse injection (`generate_kinematic_intervention`) and faithfulness audit (`theta_rho`, `theta_psi`, `theta_chi`).
  - **HIDS (`src/hids.py`, Eqs. 18–20)**: 500-particle filter checking irreversible damage reversal (`tau_f`, `lower_quantile=0.05`) and freeze/growth (`alpha_z=0.05`, `alpha_g=0.05`).
- **No candidate repair** is performed on rejected updates; rejected clients receive `eff_weight = 0.0`.

## 2. Equation-to-Threshold Mapping (0.05 & Config Parameters)

| Parameter | Value | Config Key | Paper Equation / Role |
|---|---:|---|---|
| `alpha_g` | 0.05 | `hids.alpha_g` | Eqs. (18, 20): Gamma degradation shape rate per unit time |
| `alpha_z` | 0.05 | `hids.alpha_z` | Eq. (20): Freeze-test lower quantile $F_{\text{Gamma}}^{-1}(\alpha_Z; \alpha_g W \Delta t, \beta_g^{-1})$ |
| `lower_quantile` | 0.05 | `hids.lower_quantile` | Eq. (19): 5th-percentile damage estimate $d_{\text{lo}}$ in $\Lambda_{i,t}$ |
| `rms_tol` | 0.05 | `baselines.rms_tol` | Heuristic tolerance in `rms_monotonicity_test` baseline |
| `alpha_null` | 0.01 | `klcc.alpha_null` | Eq. (10): Null coherence threshold $\gamma_\alpha^2 = 1 - \alpha^{1/(N_d-1)}$ |
| `zeta` | 3.00 | `klcc.zeta` | Eq. (13): Fisher-z profile deviation bound $e_k \le \zeta$ |

## 3. Physics-Keyed Admission ON vs OFF Ablation (Mean ± Std, 3 Seeds)

| variant | accuracy_pct_mean | accuracy_pct_std | macro_f1_pct_mean | macro_f1_pct_std | macro_auroc_pct_mean | macro_auroc_pct_std | honest_frr_pct_mean | honest_frr_pct_std | attack_rejection_pct_mean | attack_rejection_pct_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhyFed (All Gates ON) | 27.78 | 9.62 | 16.27 | 8.94 | 51.19 | 47.77 | 100.00 | 0.00 | 100.00 | 0.00 |
| Without HIDS (HIDS OFF) | 27.78 | 9.62 | 16.27 | 8.94 | 51.42 | 48.09 | 100.00 | 0.00 | 100.00 | 0.00 |
| Without IKFA (IKFA OFF) | 22.22 | 9.62 | 8.93 | 3.09 | 61.39 | 40.39 | 84.52 | 2.06 | 100.00 | 0.00 |
| Without KLCC (KLCC OFF) | 27.78 | 9.62 | 16.27 | 8.94 | 51.62 | 48.44 | 100.00 | 0.00 | 100.00 | 0.00 |
| All Gates OFF (DSPFL) | 22.22 | 9.62 | 10.32 | 5.50 | 55.12 | 48.37 | 0.00 | 0.00 | 0.00 | 0.00 |

## 4. Fair Baseline Comparison on Identical Client Payloads (Mean ± Std, 3 Seeds)

| method | attack_mode | honest_frr_pct_mean | honest_frr_pct_std | attack_rejection_pct_mean | attack_rejection_pct_std |
| --- | --- | --- | --- | --- | --- |
| FLGMM [23] | mismatched_pair | 19.05 | 4.12 | 33.33 | 0.00 |
| ProFL [24] | mismatched_pair | 14.29 | 0.00 | 33.33 | 0.00 |
| Bai et al. [27] | mismatched_pair | 0.00 | 0.00 | 0.00 | 0.00 |
| Hu et al. [28] | mismatched_pair | 14.29 | 7.14 | 11.11 | 19.25 |
| FedRepu [5] | mismatched_pair | 14.29 | 0.00 | 33.33 | 0.00 |
| Linear check [33] | mismatched_pair | 100.00 | 0.00 | 100.00 | 0.00 |
| PhyFed (All Gates ON) | mismatched_pair | 100.00 | 0.00 | 100.00 | 0.00 |

## 5. Threshold Sensitivity Sweep (0.01, 0.025, 0.05, 0.075, 0.10 — Mean ± Std, 3 Seeds)

| threshold | hids_healing_frr_pct_mean | hids_healing_frr_pct_std | rms_healing_frr_pct_mean | rms_healing_frr_pct_std | hids_replay_6h_pct_mean | hids_replay_6h_pct_std | rms_replay_6h_pct_mean | rms_replay_6h_pct_std | hids_freeze_det_pct_mean | hids_freeze_det_pct_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.00 | 0.00 | 75.20 | 2.61 | 61.31 | 8.25 | 100.00 | 0.00 | 0.00 | 0.00 |
| 0.03 | 0.00 | 0.00 | 72.25 | 2.36 | 63.69 | 10.91 | 100.00 | 0.00 | 0.00 | 0.00 |
| 0.05 | 0.00 | 0.00 | 67.84 | 2.48 | 68.45 | 14.87 | 100.00 | 0.00 | 0.00 | 0.00 |
| 0.07 | 0.00 | 0.00 | 63.18 | 2.63 | 75.60 | 10.91 | 100.00 | 0.00 | 0.00 | 0.00 |
| 0.10 | 1.11 | 1.92 | 57.48 | 2.65 | 77.98 | 8.25 | 100.00 | 0.00 | 72.02 | 16.10 |

## 6. Saved Artifacts

- `ablation_per_seed.csv` & `ablation_summary_mean_std.csv`
- `baselines_per_seed.csv` & `baselines_summary_mean_std.csv`
- `threshold_sensitivity_per_seed.csv` & `threshold_sensitivity_summary_mean_std.csv`
- `seed_summary.csv`
- `figures/ablation_on_vs_off_mean_std.png`
- `figures/baselines_fair_comparison_mean_std.png`
- `figures/threshold_sensitivity_mean_std.png`
- Per-run `config_snapshot.yaml`, `raw_log.txt`, and `metrics.json` under `runs/`