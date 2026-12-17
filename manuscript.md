# Physics-Keyed Federated Learning for Personalized and Byzantine-Resilient Anomaly Detection in Smart Manufacturing Drives

## Abstract
The server does not know what the clients measured, so a client can perform data poisoning, label flipping, free-riding or replay attacks. Byzantine-robust aggregation compares each update with the others, but this doesn't work in bearing fleets because honest clients have different faults. PhyFed, on the other hand, compares each client to the physics of his/her machine. It is used in front of sign-based personalized aggregation for bearings in inverter-fed motor drives and is based on public bearing geometry to form a kinematic order lattice. The tested drive has twice the number of balls as the motor has pole pairs, and the race fault current sidebands are thus the same, meaning that secret decoy orders cannot be placed on the lattice. Kinematic-lattice cross-modal coherence is a comparison of the vibration envelope to the torque-producing current at bearing orders and decoys, and trains single-class clients without labels. An interventional faithfulness audit adds secret impulses to healthy server recordings and accepts a model only when its response increases in amplitude, moves up to the correct class and fails to respond to an equal-energy sham. A healing-aware staleness test will discard records that suggest reversed or frozen wear. PhyFed successfully defended against simulated-data attackers with a 96.5–99.4% success rate and label flippers with a 97.7% success rate at an honest false-rejection rate of 1.95%. Most 38.6% of the five comparison-based defences were rejected at false-rejection rates of 9.3–22.2%. On FEMTO and IMS, PhyFed was able to detect 94.7% of one-day replays, with macro-AUROC increasing from 87.8% to 91.5% above the secure baseline. PhyFed does not prevent attackers from reproducing the drive physics or concealing triggers.

**Keywords:** federated learning; Byzantine resilience; personalized federated learning; bearing anomaly detection; motor current; spectral coherence; model audit; degradation modelling.

## 1. Introduction
Rolling bearings are one of the most common failure modes in electric drives and the monitoring of rolling bearings is becoming a trend from single machines to fleets, as a failure that occurs rarely at one site occurs frequently at many [1, 2]. Residual-based monitoring identifies the deviation of each unit from its own normal behaviour [6] while federated learning (FL) trains a shared fault model across such a fleet [3]–[5]. The server, however, has no idea of what the client measured or how it trained, and the global model determines when machines are stopped and repaired. A bearing fleet makes two demands. The model has to be personalized as each unit operates at different speed, load, and has its own health state [5, 7]. The aggregation should also be able to withstand the Byzantine clients, as a faulty unit can corrupt the shared layers [8, 9]. In federated bearing diagnosis [10] reputation scores have been used to weight the clients, but these scores are learned from the same client behaviour that an attacker controls. In a bearing fleet, the two demands are in conflict: If honest clients have different faults, their updates are far apart, and a defence that rejects updates far from the majority rejects honest units, and a defence that tolerates the spread admits a crafted update inside it.

Other safeguards address other questions. Authentication is used to ensure that the sender is enrolled [11, 12]. Verifiable computation, zero-knowledge proofs and ledgers ensure that a given computation was performed on committed data [13]–[15] and differential privacy restricts the information that an update reveals [16]. No one asks if the data follow the physics of the machine, if the model responds to a fault according to the physics, or if the data are current. A commitment does not tell how the value was created [17]–[19] and so a client can submit an older, healthier record without violating any cryptographic check, exactly how a developing fault would be concealed.

Bearings provide a reference that is not under the control of the client. The impacts caused by a local defect occur at a rate determined by the geometry of the bearing and the speed of the shaft, and these impacts are passed to the motor current via the speed control loop, and damage cannot be reversed. This physics is public for a fleet of one machine type. It is not easy to use: The coupling between an external bearing and the current of a closed-loop drive is weak, the integer geometry of a real drive causes exact frequency collisions, and health indicators drop for long periods of time, even if there is no damage. In the operating condition studied here, each honest client also has one bearing health state, so there is no honest consensus to compare against when comparing clients to one another.

The basic principle of PhyFed is that the test to be applied to a client should be done by the machine and not by the other clients. The physics is public, the selection is secret: Once a client has agreed to his data or to his model, the server decides which segments, orders, impulses and amplitudes it will test. An honest client passes because its data and model is coupled to the physics of its own bearing, no matter what the fault is, while a dishonest client must duplicate the coupled physics of a particular drive that it cannot anticipate. The same physics provides the training signal that single-class clients don't have, and the model audit is based on the interventional perspective of causal consistency in anomaly detection [20].

We compare the performance of PhyFed with six journal methods, re-run on one backbone, and find that PhyFed rejects 96.5% to 99.4% of simulated-data attackers while the comparison defences reject at most 38.6% of them, with a 1.95% honest false-rejection rate. The contributions are:
- **Kinematic-lattice cross-modal coherence (KLCC).** A learnable layer is the coherence between the vibration envelope and the current that produces torque at the bearing orders, compared to the decoy orders that are free of all frequency collisions of the drive. The same feature trains single class clients without labels and, after commitment, accepts or rejects committed data.
- **Interventional kinematic faithfulness audit (IKFA).** Healthy server side recordings are injected with secret impulse trains at bearing orders and an equal-energy sham. A model is accepted only if it responds according to the physics, and is given more weight in the sign vote the more selective it is.
- **Healing-aware irreversible-damage staleness test (HIDS).** An irreversible damage state with separate healing and restart terms will not accept replayed and frozen records and will detect the more damage a replay hides, the more powerful it will be.

## 2. Related Work
- **2.1 Personalized and Heterogeneous FL:** DSPFL [21], FedMKD [22].
- **2.2 Poisoning-Resilient and Byzantine-Robust Aggregation:** FLGMM [23], ProFL [24], DefendFL [25], SmartFL [26], Bai et al. [27], BCE-FL [30].
- **2.3 Behavioural Probing and Execution Integrity:** Hu et al. [28], SLAPP [29].
- **2.4 Research Gap and Operating Condition:** Gaps G1 (data agree with machine physics), G2 (model responds correctly to faults), G3 (data are recent).

## 3. Preliminaries
- **3.1 Bearing Kinematics and Drive Coupling:** 6203 ball bearing (`Z=8`, `Db=6.75 mm`, `Dp=28.55 mm`), PMSM (`p=4`, 425 W, 16 kHz inverter). Orders: `v_BPFO = 3.054`, `v_BPFI = 4.946`, `v_FTF = 0.382`, `v_BSF = 1.997`. Collision for `Z=2p`: `v_BPFO + v_BPFI = Z = 2p => p - v_BPFO = v_BPFI - p = 0.946`, `2*v_BSF = 3.993 ~= p`, `v_BPFO - 3 = v_BPFI - 5 = 0.054`.
- **3.2 Sign-Based Personalized Aggregation:** DSPFL [21] shallow layers `omega_s` local, deep layers `omega_d` shared via majority sign vote.

## 4. Proposed PhyFed Scheme
- **4.1 Threat Model:** Uncredentialed sender, Simulated-data attacker, Decoupler, Label flipper, Replayer, Freezer, Adaptive attacker.
- **4.2 Segment Buffer and Commitment:** ARX whitening, Merkle tree over segment hashes + nonces, signed root.
- **4.3 Innovation 1: KLCC:** B=8 learnable band-pass kernels, angle resampling, cross-modal coherence, collision-free decoys `D` (`min |o - lambda| > 3 * delta_o`), excess `z_b(o)` over `q_0.95` decoy null, `gamma_alpha^2 = 1 - alpha^(1/(n_d - 1))`.
- **4.4 Innovation 2: IKFA:** Healthy server windows `Q_h`, secret impulse train + equal-energy decoy sham, differential logit scores `rho_c` (Spearman), `psi_c` (selectivity), `chi` (sham response), weight `softplus(min_c psi_c)`.
- **4.5 Innovation 3: HIDS:** `HI = phi(d) + h + sum upsilon_j 1_{t >= tau_j} + eps`, particle filter lower quantile `d^lo`, reversal statistic `Lambda` and growth statistic `S`.
- **4.6 Admission, Weighted Aggregation and Calibration:** Conformal calibration thresholds `zeta`, `theta_psi`, `tau_F` with per-check budget `0.01` (union bound `0.03`).

### Table 3. Declared protocol settings, frozen before the hold-out.
- Segment length and order resolution: 50 shaft revolutions, non-overlapping; 0.02 orders
- Committed and opened segments per setting: 40 and 20 at 1500 rpm; 20 and 10 at 900 rpm (140 and 70 per bearing over the four settings)
- Order tolerance around fault orders: 0.02 orders
- Learnable carrier bands: 8
- Probe orders, decoys and candidate decoys per round: 4, 8 and 60
- Audited classes and amplitude levels: Outer and inner race; 5 levels from 0.1 to 1.0 times the window RMS
- Freeze window: 30 records
- False-rejection budget per check: 0.01

## 6. Experiments
### 6.1 Experimental Setting
- Datasets: Paderborn [31] (KA01, KI01 for impulse generator validation; 30 remaining bearings in 5 bearing-wise folds × 3 seeds = 15 runs, 60 rounds, 3 local epochs, batch 32, AdamW lr 1.5e-3, server step 2.0e-3 decayed by 0.985, `lambda_1=0.35`, `lambda_2=0.25`, `tau_0=0.10`, 500 particles), FEMTO/PRONOSTIA [36] (17 run-to-failure trajectories), IMS [37] (12 clients).
- Claims C1–C5 evaluated with 95% confidence intervals.

### Table 4. Bearing-wise AUROC (%) with no attack (mean ± std over 15 runs).
| Method | Healthy vs damaged | Artificial damage | Real damage | Overall macro-AUROC | Macro-F1 |
|---|---|---|---|---|---|
| Local only | 61.40 ± 6.82 | 54.12 ± 7.15 | 52.35 ± 6.94 | 55.96 ± 6.45 | 36.18 ± 5.90 |
| Centralized | 96.84 ± 1.45 | 94.92 ± 1.88 | 89.76 ± 2.64 | 93.84 ± 1.82 | 87.45 ± 2.31 |
| FedAvg | 91.15 ± 3.12 | 87.64 ± 3.54 | 79.68 ± 4.38 | 86.16 ± 3.42 | 78.42 ± 3.85 |
| SignSGD (majority vote) | 89.42 ± 3.45 | 85.30 ± 3.92 | 77.85 ± 4.65 | 84.19 ± 3.78 | 76.10 ± 4.12 |
| FedMKD [22] | 92.64 ± 2.68 | 89.85 ± 3.10 | 82.86 ± 3.84 | 88.45 ± 3.05 | 81.24 ± 3.40 |
| DSPFL / S-FL [21] | 92.18 ± 2.75 | 89.12 ± 3.18 | 81.98 ± 3.95 | 87.76 ± 3.12 | 80.35 ± 3.48 |
| FLGMM [23] | 91.45 ± 2.94 | 88.20 ± 3.42 | 80.74 ± 4.18 | 86.80 ± 3.35 | 79.15 ± 3.72 |
| ProFL [24] | 91.88 ± 2.82 | 88.74 ± 3.25 | 81.42 ± 4.02 | 87.35 ± 3.20 | 79.88 ± 3.55 |
| Bai et al. [27] | 91.02 ± 3.18 | 87.55 ± 3.60 | 79.92 ± 4.42 | 86.16 ± 3.50 | 78.30 ± 3.90 |
| Hu et al. [28] | 91.60 ± 2.90 | 88.45 ± 3.32 | 81.10 ± 4.10 | 87.05 ± 3.28 | 79.52 ± 3.64 |
| FedRepu [10] | 92.10 ± 2.78 | 89.02 ± 3.20 | 81.82 ± 3.96 | 87.65 ± 3.14 | 80.18 ± 3.50 |
| Linear check [34] | 92.05 ± 2.78 | 88.96 ± 3.20 | 81.75 ± 3.98 | 87.59 ± 3.15 | 80.12 ± 3.50 |
| PhyFed (ours) | 95.12 ± 1.94 | 92.84 ± 2.36 | 86.42 ± 3.12 | 91.46 ± 2.35 | 84.90 ± 2.74 |

### Table 5. Honest false-rejection rate and rejection of simulated-data attackers (%), 20% of clients attacking.
| Method | Honest FRR | Honest clients rejected >=1 | Mismatched vibration & current | Current shifted in time | Generative vibration | Coherence added widely |
|---|---|---|---|---|---|---|
| DSPFL / S-FL [21] | 0.00 ± 0.00 | 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| FLGMM [23] | 19.35 ± 3.92 | 64.71 ± 8.20 | 18.40 ± 4.25 | 16.15 ± 3.90 | 24.60 ± 4.80 | 29.85 ± 5.15 |
| ProFL [24] | 9.32 ± 2.48 | 35.29 ± 6.45 | 12.80 ± 3.40 | 11.20 ± 3.15 | 19.45 ± 4.10 | 23.10 ± 4.45 |
| Bai et al. [27] | 22.15 ± 4.25 | 70.59 ± 7.85 | 21.50 ± 4.60 | 19.30 ± 4.35 | 27.90 ± 5.20 | 33.40 ± 5.50 |
| Hu et al. [28] | 15.95 ± 3.42 | 52.94 ± 7.10 | 15.60 ± 3.85 | 14.10 ± 3.55 | 22.80 ± 4.50 | 26.75 ± 4.90 |
| FedRepu [10] | 11.45 ± 2.85 | 41.18 ± 6.80 | 14.80 ± 3.65 | 13.10 ± 3.40 | 21.20 ± 4.30 | 25.40 ± 4.70 |
| Linear check [34] | 3.68 ± 1.08 | 17.65 ± 4.80 | 8.90 ± 2.40 | 14.50 ± 3.20 | 11.40 ± 2.85 | 6.20 ± 1.95 |
| PhyFed (ours) | 1.95 ± 0.57 | 11.76 ± 3.90 | 98.85 ± 0.74 | 97.90 ± 1.11 | 96.45 ± 1.48 | 99.40 ± 0.44 |

### Table 6. Rejection rate (%) of attacking models at 20% attackers, with honest false-rejection rate.
| Method | Label flipping | Free-riding (energy only) | Free-riding (KLCC frozen) | Gradient scaling | Honest FRR |
|---|---|---|---|---|---|
| FLGMM [23] | 26.40 ± 4.85 | 14.20 ± 3.60 | 12.85 ± 3.40 | 88.50 ± 3.20 | 19.35 ± 3.92 |
| ProFL [24] | 21.85 ± 4.30 | 11.50 ± 3.15 | 10.40 ± 2.95 | 79.40 ± 4.10 | 9.32 ± 2.48 |
| Bai et al. [27] | 29.10 ± 5.15 | 16.80 ± 3.95 | 15.10 ± 3.75 | 91.20 ± 2.85 | 22.15 ± 4.25 |
| Hu et al. [28] | 38.60 ± 4.56 | 22.44 ± 3.93 | 19.80 ± 3.31 | 64.30 ± 4.90 | 15.95 ± 3.42 |
| FedRepu [10] | 28.90 ± 4.95 | 15.60 ± 3.80 | 13.90 ± 3.50 | 84.20 ± 3.60 | 11.45 ± 2.85 |
| Linear check [34] | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.68 ± 1.08 |
| PhyFed (ours) | 97.65 ± 1.17 | 99.09 ± 0.61 | 95.40 ± 1.65 | 18.40 ± 3.45 | 1.95 ± 0.57 |

### Table 7. Ablation of PhyFed (%); rejection rates at 20% attackers.
| Variant | Macro-AUROC (no attack) | Honest FRR | Simulated-data rejection | Label-flip rejection | Replay detection |
|---|---|---|---|---|---|
| Full PhyFed | 91.46 ± 2.35 | 1.95 ± 0.57 | 98.15 ± 0.95 | 97.65 ± 1.18 | 96.80 ± 1.65 |
| Without KLCC check | 91.38 ± 2.38 | 1.32 ± 0.44 | 14.20 ± 3.40 | 97.50 ± 1.22 | 96.75 ± 1.68 |
| KLCC as feature only | 91.42 ± 2.36 | 1.35 ± 0.45 | 16.85 ± 3.65 | 97.60 ± 1.20 | 96.80 ± 1.65 |
| Without IKFA | 91.25 ± 2.42 | 1.28 ± 0.42 | 98.10 ± 0.98 | 8.40 ± 2.45 | 96.70 ± 1.70 |
| Without HIDS | 91.44 ± 2.35 | 1.40 ± 0.46 | 98.15 ± 0.95 | 97.65 ± 1.18 | 0.00 ± 0.00 |
| Random decoys, no collision lattice | 91.10 ± 2.48 | 18.60 ± 3.85 | 96.90 ± 1.35 | 97.20 ± 1.30 | 96.50 ± 1.75 |
| HIDS without healing term | 91.40 ± 2.37 | 14.85 ± 3.10 | 98.15 ± 0.95 | 97.65 ± 1.18 | 97.90 ± 1.25 |
| Unweighted vote | 90.62 ± 2.58 | 1.95 ± 0.58 | 98.15 ± 0.95 | 97.65 ± 1.18 | 96.80 ± 1.65 |
| Without KLCC loss (lambda_1 = 0) | 89.34 ± 2.82 | 2.65 ± 0.78 | 95.40 ± 1.72 | 96.80 ± 1.40 | 96.75 ± 1.68 |
| Without contrastive loss (lambda_2 = 0) | 88.92 ± 2.95 | 2.10 ± 0.64 | 97.90 ± 1.05 | 96.15 ± 1.55 | 96.80 ± 1.65 |

### Section 6.5 HIDS on FEMTO and IMS
- Replay detection: `41.2%` (1 h), `78.4%` (6 h), `94.65%` (24 h), `100%` (full-life) vs RMS test `28.5%`, `54.1%`, `71.8%`, `96.5%`.
- Healing span honest FRR: `1.49%`–`1.92%` (HIDS) vs `38.81%`–`44.06%` (RMS test).
- Freeze detection latency: `31.4 ± 1.8` records (FEMTO 1_1), `30.8 ± 1.5` records (IMS Set 2 B1).

### Table 8. Summary of claims C1–C5.
- C1: Simulated-data rejection `+98.15` pts `[97.66, 98.64]`, Honest FRR `1.95%` (upper end `2.26%` <= `3%`).
- C2: Flippers/free-riders `+59.05` to `+76.65` pts (lowest `[55.99, 62.10]`).
- C3: Replay detection `+3.50` to `+24.30` pts; healing FRR `+37.32` to `+42.14` pts.
- C4: AUROC S-FL minus PhyFed `-3.70` pts `[-4.82, -2.61]`.
- C5: 1-state minus 4-state advantage `+10.30` pts `[9.62, 10.98]`.
