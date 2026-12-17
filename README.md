# PhyFed: Physics-Keyed Federated Learning

Implementation of **PhyFed: Physics-Keyed Federated Learning for Personalized and Byzantine-Resilient Anomaly Detection in Smart Manufacturing Drives**.

## Project Structure

```text
PhyFed/
├── data/
│   ├── raw/
│   └── processed/
├── configs/
│   └── config.yaml
├── src/
│   ├── preprocessing.py   # ARX whitening, Clarke-Park transform, angular resampling, dataset loaders
│   ├── model.py           # Personalized Residual 1D-CNN + BiGRU with FiLM conditioning & Eq. (11) loss
│   ├── klcc.py            # Kinematic-Lattice Cross-Modal Coherence (Eqs. 7-13)
│   ├── ikfa.py            # Interventional Kinematic Faithfulness Audit (Eqs. 14-17)
│   ├── hids.py            # Healing-Aware Irreversible-Damage Staleness Test (Eqs. 18-20)
│   ├── federated.py       # Flower NumPyClient & PhyFedStrategy with DSPFL sign aggregation
│   ├── security.py        # SHA-256 commitments, Merkle trees, enrolment, PRF & attack simulators
│   └── evaluation.py      # Bearing-wise AUROC, Macro-F1, ARR/FRR, conformal calibration & plots
├── dashboard/
│   └── app.py             # Streamlit monitoring & diagnostics dashboard
├── experiments/
│   └── run_experiment.py  # End-to-end training & HIDS benchmark runner
├── tests/
│   └── test_modules.py    # Unit & integration tests
├── checkpoints/
├── results/
├── main.py
└── requirements.txt
```

## Setup & Execution

```bash
cd PhyFed
pip install -r requirements.txt

# 1. Preprocess Paderborn bearing dataset (or generate physics-coupled data if raw files absent)
python main.py --mode preprocess

# 2. Run PhyFed federated training (60 rounds, 17 bearing-wise clients)
python main.py --mode train

# Optional: simulate an attack (e.g., 20% label flippers or mismatched fabricators)
python main.py --mode train --attack mismatched_pair --attack-fraction 0.20

# 3. Evaluate saved checkpoint and HIDS replay/freeze detection
python main.py --mode evaluate

# 4. Launch Streamlit dashboard
streamlit run dashboard/app.py
```

## Running Tests

```bash
pytest -v tests/test_modules.py
```
