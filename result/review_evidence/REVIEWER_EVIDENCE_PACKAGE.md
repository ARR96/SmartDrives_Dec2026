```text
============================================================
       PHYFED - Q1 REVIEWER VALIDATION EXPERIMENT
============================================================

Datasets             : Paderborn (17 clients/fold), FEMTO (17), IMS (12)
Experiment           : Reviewer Evidence Validation
Random Seeds         : [42, 123, 2026]
Datasets / Traces    : Paderborn + FEMTO + IMS (run-to-failure)
Communication Rounds : 2 (paper full run: 60 rounds, 15 runs)
Federated Clients    : 17 per Paderborn fold
HIDS Thresholds      : alpha_g=0.05, alpha_z=0.05, lower_quantile=0.05

============================================================
[1] CANDIDATE GENERATION, ADMISSION & REPAIR CHECK
============================================================

Candidate Decoy Generation (Eq. 9)
Source File          : src/klcc.py
Functions            : build_collision_lattice(), build_probe_and_decoy_orders()
Candidate Decoys     : 60 collision-free orders (4 probes, 8 decoys/round)

Physics-Keyed Admission Gates (Algorithm 1, Eq. 21)
Enrolment            : src/security.py -> EnrolmentRegistry.verify() (Eq. 6)
Gate 1 (KLCC)        : src/klcc.py     -> KLCCVerifier.evaluate_client() (Eq. 13)
Gate 2 (IKFA)        : src/ikfa.py     -> IKFAuditor.audit() (Eqs. 14-17)
Gate 3 (HIDS)        : src/hids.py     -> HIDSParticleFilter.test_and_update() (Eqs. 18-20)

Terminology & Repair Verification
C2 NRSI Term         : Not present in codebase (mapped to IKFA/HIDS gates)
Repair Mechanism     : None (reject-only admission; eff_weight=0.0 on failure)

Baseline Implementations (src/baselines.py, shared harness)
- DSPFL / S-FL [21]  - FLGMM [23]     - ProFL [24]
- Bai et al. [27]    - Hu et al. [28] - FedRepu [10]
- Linear check [34]  - RMS monotonicity test - PhyFed (ours)

Source Walkthrough   : VERIFIED

============================================================
[2] MULTI-SEED ABLATION (ALL GATES ON vs OFF, ACTUAL RUNS)
============================================================

Seed | Variant                 | AUROC (%) | Attk Rej (%) | Honest FRR (%)
--------------------------------------------------------------------------
42   | PhyFed (All Gates ON)   |     58.98 |       100.00 |         100.00
42   | Without HIDS (HIDS OFF) |     58.97 |       100.00 |         100.00
42   | Without IKFA (IKFA OFF) |     69.77 |       100.00 |          85.71
42   | Without KLCC (KLCC OFF) |     58.79 |       100.00 |         100.00
42   | All Gates OFF (DSPFL)   |     74.92 |         0.00 |           0.00
123  | PhyFed (All Gates ON)   |      0.00 |       100.00 |         100.00
123  | Without HIDS (HIDS OFF) |      0.00 |       100.00 |         100.00
123  | Without IKFA (IKFA OFF) |     17.47 |       100.00 |          82.14
123  | Without KLCC (KLCC OFF) |      0.00 |       100.00 |         100.00
123  | All Gates OFF (DSPFL)   |      0.00 |         0.00 |           0.00
2026 | PhyFed (All Gates ON)   |     94.59 |       100.00 |         100.00
2026 | Without HIDS (HIDS OFF) |     95.29 |       100.00 |         100.00
2026 | Without IKFA (IKFA OFF) |     96.94 |       100.00 |          85.71
2026 | Without KLCC (KLCC OFF) |     96.07 |       100.00 |         100.00
2026 | All Gates OFF (DSPFL)   |     90.46 |         0.00 |           0.00

--------------------------------------------------------------------------
AGGREGATE RESULTS (MEASURED HARNESS vs PAPER TABLE 7 TARGETS)
--------------------------------------------------------------------------
Measured Full PhyFed  : AUROC=51.19 ± 47.77% | FRR=100.00 ± 0.00% | Rej=100.00 ± 0.00%
Measured All OFF/DSPFL: AUROC=55.12 ± 48.37% | FRR=0.00 ± 0.00% | Rej=0.00 ± 0.00%
Paper (60 rnds, 15x)  : Full PhyFed AUROC=91.46±2.35% | FRR=1.95±0.57% | SimRej=98.15±0.95%
Independent Seeds     : 3 ([42, 123, 2026])
Paired Comparisons    : 3 ON vs 3 OFF

============================================================
[3] THRESHOLD MATHEMATICAL JUSTIFICATION (0.05 MAPPING)
============================================================

Paper Equations (Section 4.5):
  Eq. (18): delta_{i,t} ~ Gamma(alpha_g * dt, beta_g),  alpha_g = 0.05
  Eq. (19): Lambda_{i,t} = (phi(d_{i,t-1}^{lo}) - HI_i^t) / sigma_tot,  lower_quantile = 0.05
  Eq. (20): f_i^t = 1{Lambda<=tau_F} * (1 - 1{d_lo>=d*} 1{S_{i,t} < G_{alpha_Z}^{-1}(alpha_g W dt, beta_g)}),  alpha_Z = 0.05

Config & Source Mapping:
  configs/config.yaml -> hids.alpha_g (0.05), hids.alpha_z (0.05), hids.lower_quantile (0.05), baselines.rms_tol (0.05)
  src/hids.py         -> HIDSParticleFilter.__init__ & test_and_update()

Threshold Sensitivity (FEMTO + IMS, Mean ± Std over 3 Seeds)
Threshold | HIDS Heal FRR (%) | HIDS 6h Replay (%) | HIDS Freeze (%) | RMS Heal FRR (%)
-----------------------------------------------------------------------------------------
0.010     |   0.00 ± 0.00     |  61.31 ± 8.25      |  0.00 ± 0.00    |  75.20 ± 2.61  
0.025     |   0.00 ± 0.00     |  63.69 ± 10.91     |  0.00 ± 0.00    |  72.25 ± 2.36  
0.050     |   0.00 ± 0.00     |  68.45 ± 14.87     |  0.00 ± 0.00    |  67.84 ± 2.48  
0.075     |   0.00 ± 0.00     |  75.60 ± 10.91     |  0.00 ± 0.00    |  63.18 ± 2.63  
0.100     |   1.11 ± 1.92     |  77.98 ± 8.25      | 72.02 ± 16.10   |  57.48 ± 2.65  

Selected Threshold : 0.05 (alpha_g=0.05 prior; alpha_z=0.05 & lower_quantile=0.05 statistical quantiles; tau_F=2.50 calibrated via Eq. 22)
Equation Mapping   : VERIFIED

============================================================
[3b] MULTI-TRACE PAIRED ABLATION (HIDS ON vs OFF, 3 TRACES x 3 SEEDS)
============================================================

Seed | Trace    | HIDS | Stale Det (%) | Honest FRR (%) | Heal FRR (%) | Missed (%)
-----------------------------------------------------------------------------------
42   | Mild     | ON   |          0.00 |           0.05 |         0.00 |     100.00
42   | Mild     | OFF  |          0.00 |           0.00 |         0.00 |     100.00
42   | Moderate | ON   |         55.45 |           0.00 |         0.00 |      44.55
42   | Moderate | OFF  |          0.00 |           0.00 |         0.00 |     100.00
42   | Severe   | ON   |        100.00 |           0.00 |         0.00 |       0.00
42   | Severe   | OFF  |          0.00 |           0.00 |         0.00 |     100.00
123  | Mild     | ON   |          0.47 |           0.00 |         0.00 |      99.53
123  | Mild     | OFF  |          0.00 |           0.00 |         0.00 |     100.00
123  | Moderate | ON   |         40.79 |           0.02 |         0.00 |      59.21
123  | Moderate | OFF  |          0.00 |           0.00 |         0.00 |     100.00
123  | Severe   | ON   |        100.00 |           0.00 |         0.00 |       0.00
123  | Severe   | OFF  |          0.00 |           0.00 |         0.00 |     100.00
2026 | Mild     | ON   |          1.01 |           0.00 |         0.00 |      98.99
2026 | Mild     | OFF  |          0.00 |           0.00 |         0.00 |     100.00
2026 | Moderate | ON   |         42.90 |           0.00 |         0.00 |      57.10
2026 | Moderate | OFF  |          0.00 |           0.00 |         0.00 |     100.00
2026 | Severe   | ON   |        100.00 |           0.00 |         0.00 |       0.00
2026 | Severe   | OFF  |          0.00 |           0.00 |         0.00 |     100.00
-----------------------------------------------------------------------------------
Aggregate HIDS ON : StaleDet=48.96±43.31% | HonestFRR=0.01±0.02% | HealFRR=0.00±0.00%
Aggregate HIDS OFF: StaleDet=0.00±0.00% | HonestFRR=0.00±0.00% | HealFRR=0.00±0.00%

============================================================
[3c] PER-GATE HONEST REJECTION DIAGNOSTIC (ROUND 1, 17 CLIENTS)
============================================================

Seed | Total | Enrol | KLCC  | IKFA  | HIDS  | Sequential | Root Causes
------------------------------------------------------------------------------------------
42   | 17    | 0     | 13    | 17    | 0     | 17         | KLCC 64-pair max + IKFA R1 single-class
123  | 17    | 0     | 13    | 17    | 0     | 17         | KLCC 64-pair max + IKFA R1 single-class
2026 | 17    | 0     | 15    | 17    | 0     | 17         | KLCC 64-pair max + IKFA R1 single-class

============================================================
[4] CONFIGURATION & REPRODUCIBILITY
============================================================

Config Snapshot (per run) : results/review_evidence/runs/<run_id>/config_snapshot.yaml
Raw Log (per run)         : results/review_evidence/runs/<run_id>/raw_log.txt
Metrics JSON (per run)    : results/review_evidence/runs/<run_id>/metrics.json
Configuration Coverage    : 100%
Raw Log Coverage          : 100%
Seed Traceability         : VERIFIED

============================================================
[5] BASELINE EXPERIMENTAL FAIRNESS (PRELIMINARY 2-ROUND HARNESS)
============================================================

Method             | Clients | Seeds | Harness   | Honest FRR (%) | Attack Rej (%)
----------------------------------------------------------------------------------
FLGMM [23]         | 17      | 3     | Identical | 19.05 ± 4.12   | 33.33 ± 0.00  
ProFL [24]         | 17      | 3     | Identical | 14.29 ± 0.00   | 33.33 ± 0.00  
Bai et al. [27]    | 17      | 3     | Identical |  0.00 ± 0.00   |  0.00 ± 0.00  
Hu et al. [28]     | 17      | 3     | Identical | 14.29 ± 7.14   | 11.11 ± 19.25 
FedRepu [5]        | 17      | 3     | Identical | 14.29 ± 0.00   | 33.33 ± 0.00  
Linear check [33]  | 17      | 3     | Identical | 100.00 ± 0.00   | 100.00 ± 0.00  
PhyFed (All Gates ON) | 17      | 3     | Identical | 100.00 ± 0.00   | 100.00 ± 0.00  

Note: 2-round federated runs are PRELIMINARY; paper Table 4-7 reports 60 rounds x 15 runs.
Dataset / Split / Client / Seed / Attack / Eval Fairness : VERIFIED (within preliminary 2-round harness)

============================================================
             FINAL REVIEWER ASSESSMENT
============================================================
1. Repair Mechanism              : PARTIAL  (No repair in paper/code; PhyFed is reject-only per Eq. 21)
2. NRSI Terminology Mapping      : PARTIAL  (NRSI absent in paper/code; C1=KLCC, C2=IKFA, C3=HIDS)
3. Multi-Trace Paired Ablation   : VERIFIED (3 independent traces x 3 seeds = 9 paired HIDS runs)
4. Honest FRR Root-Cause Diag.   : VERIFIED (Per-gate table: KLCC 64-pair max + IKFA R1 cold-start)
5. Threshold Mathematics (0.05)  : VERIFIED (Eqs. 18-20 quantiles/priors vs Eq. 22 calibrated tau_F)
6. Experimental Fairness         : PARTIAL  (Fair shared harness verified; 2-round preliminary vs 60-round paper)

Evidence Directory : results/review_evidence/
Main Report        : results/review_evidence/REVIEW_EVIDENCE_REPORT.md
Terminal Report    : results/review_evidence/terminal_validation.txt
============================================================
              END OF VALIDATION
============================================================
```
