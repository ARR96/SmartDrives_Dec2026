"""Flower-based Personalized Federated Learning with DSPFL Sign-Based Aggregation
and PhyFed Physics-Keyed Admission (Algorithm 1, Section 4.2 & 4.7).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import flwr as fl  # type: ignore
from flwr.common import (  # type: ignore
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy  # type: ignore
from flwr.server.strategy import Strategy  # type: ignore
import numpy as np  # type: ignore
import torch  # type: ignore
from torch.utils.data import DataLoader, TensorDataset  # type: ignore

from src.hids import HIDSParticleFilter, compute_health_indicator
from src.ikfa import IKFAuditor
from src.klcc import KLCCLayer, KLCCVerifier
from src.model import PhyFedModel, compute_phyfed_loss
from src.preprocessing import BearingGeometry, normalize_segments
from src.security import (
    EnrolmentRegistry,
    MerkleTree,
    fabricate_segments,
    flip_labels,
    hash_segment,
    sample_klcc_challenge,
)

logger = logging.getLogger(__name__)


def state_dict_to_ndarrays(sd: Dict[str, torch.Tensor]) -> NDArrays:
    return [v.detach().cpu().numpy() for v in sd.values()]


def ndarrays_to_state_dict(keys: Sequence[str], arrays: NDArrays) -> Dict[str, torch.Tensor]:
    return {k: torch.tensor(a) for k, a in zip(keys, arrays)}


@dataclass
class ClientRoundPayload:
    """Artifacts exchanged in the 5-message PhyFed round (Fig. 1)."""

    client_id: str
    round_idx: int
    commitment_root: bytes
    signature: bytes
    num_segments: int
    r_v_all: np.ndarray
    i_q_all: np.ndarray
    theta_all: np.ndarray
    nonces: List[bytes]
    merkle_tree: MerkleTree
    deep_sign_update: NDArrays
    submitted_deep_sd: Dict[str, torch.Tensor]
    submitted_shallow_sd: Dict[str, torch.Tensor]


class PhyFedFlowerClient(fl.client.NumPyClient):
    """Flower NumPyClient holding one bearing's data, local shallow layers omega_s, and attack mode."""

    def __init__(
        self,
        client_id: str,
        r_v: np.ndarray,
        i_q: np.ndarray,
        theta: np.ndarray,
        labels: np.ndarray,
        config: Dict,
        secret_key: bytes,
        attack_mode: str = "honest",
        alt_i_q: Optional[np.ndarray] = None,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.client_id = client_id
        self.r_v_raw = r_v.astype(np.float32)
        self.i_q_raw = i_q.astype(np.float32)
        self.theta_raw = theta.astype(np.float32)
        self.labels_raw = labels.astype(np.int64)
        self.config = config
        self.secret_key = secret_key
        self.attack_mode = attack_mode
        self.alt_i_q = alt_i_q
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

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
        self.model = PhyFedModel(
            num_classes=config["model"]["num_classes"],
            cnn_channels=tuple(config["model"]["cnn_channels"]),
            gru_hidden_size=config["model"]["gru_hidden_size"],
            embedding_dim=config["model"]["embedding_dim"],
            dropout=config["model"]["dropout"],
            klcc_layer=klcc_layer,
        ).to(self.device)
        self.deep_keys = self.model.deep_state_keys()

        # History for replay/freeze attacks
        self._committed_history: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.last_payload: Optional[ClientRoundPayload] = None

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        return state_dict_to_ndarrays(self.model.get_deep_state_dict())

    def set_parameters(self, parameters: NDArrays) -> None:
        deep_sd = ndarrays_to_state_dict(self.deep_keys, parameters)
        self.model.load_deep_state_dict(deep_sd)

    def _active_probe_indices(self, label: int) -> List[int]:
        # Probes: [1.0, 2.0, BPFO, BPFI]
        if label == 0:
            return [0, 1]
        if label == 1:
            return [0, 1, 2]
        if label == 2:
            return [0, 1, 3]
        return [0, 1, 2, 3]

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> tuple[NDArrays, int, Dict[str, Scalar]]:
        round_idx = int(config.get("round_idx", 1))
        self.set_parameters(parameters)
        prev_deep = {k: v.detach().clone() for k, v in self.model.get_deep_state_dict().items()}

        r_v, i_q, theta = self.r_v_raw.copy(), self.i_q_raw.copy(), self.theta_raw.copy()
        labels = self.labels_raw.copy()

        # Apply data-level attacks if configured
        if self.attack_mode in ("mismatched_pair", "shifted_current", "generative_vib", "broadband_coherence"):
            r_v, i_q = fabricate_segments(
                r_v, i_q, attack_type=self.attack_mode, seed=round_idx + 17, alt_i_q=self.alt_i_q
            )
        elif self.attack_mode == "label_flip":
            labels = flip_labels(labels)
        elif self.attack_mode == "replay" and self._committed_history:
            r_v, i_q, theta = self._committed_history[0]
        elif self.attack_mode == "freeze" and self._committed_history:
            r_v, i_q, theta = self._committed_history[-1]

        self._committed_history.append((r_v.copy(), i_q.copy(), theta.copy()))
        r_norm, q_norm = normalize_segments(r_v, i_q)

        # Build Merkle tree commitment (Eq. 6)
        n_seg = len(r_v)
        nonces = [os.urandom(16) for _ in range(n_seg)]
        leaves = [hash_segment(r_v[s], i_q[s], theta[s], nonces[s]) for s in range(n_seg)]
        tree = MerkleTree(leaves)
        sig = EnrolmentRegistry.sign_commitment(self.secret_key, tree.root, round_idx, self.client_id)

        # Local training (Eq. 11)
        self.model.train()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.config["federated"]["client_lr"]),
            weight_decay=float(self.config["federated"]["weight_decay"]),
        )
        local_epochs = int(self.config["federated"]["local_epochs"])
        batch_size = min(int(self.config["federated"]["batch_size"]), n_seg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, local_epochs * max(1, n_seg // batch_size))
        )

        ds = TensorDataset(
            torch.from_numpy(r_norm),
            torch.from_numpy(q_norm),
            torch.from_numpy(labels),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

        dominant_label = int(np.bincount(labels).argmax())
        active_probes = self._active_probe_indices(dominant_label)

        # Energy-only or frozen-KLCC free-riding simulations
        freeze_klcc = self.attack_mode in ("free_riding_frozen_klcc", "free_riding_energy")
        last_loss = 0.0
        for _ in range(local_epochs):
            for rb, qb, yb in loader:
                rb, qb, yb = rb.to(self.device), qb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                if freeze_klcc:
                    z_zero = torch.zeros(
                        rb.shape[0],
                        self.model.klcc_layer.num_bands * len(self.model.klcc_layer.probe_orders),
                        device=self.device,
                    )
                    logits = self.model(rb, qb, z=z_zero)
                    loss = torch.nn.functional.cross_entropy(logits, yb)
                else:
                    loss, _ = compute_phyfed_loss(
                        self.model, rb, qb, yb,
                        active_probe_indices=active_probes,
                        lambda_klcc=float(self.config["klcc"]["lambda_klcc"]),
                        lambda_contrastive=float(self.config["klcc"]["lambda_contrastive"]),
                        temperature=float(self.config["klcc"]["temperature"]),
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                last_loss = float(loss.item())

        """[DSPFL CLIENT SIGN UPDATE] Computes sign(Delta omega_d) for DSPFL sign-based aggregation."""
        new_deep = self.model.get_deep_state_dict()
        sign_updates: NDArrays = []
        for k in self.deep_keys:
            delta = (prev_deep[k].cpu() - new_deep[k].cpu()).numpy()
            if self.attack_mode == "gradient_scaling":
                delta = delta * 100.0
            sign_updates.append(np.sign(delta).astype(np.float32))

        self.last_payload = ClientRoundPayload(
            client_id=self.client_id,
            round_idx=round_idx,
            commitment_root=tree.root,
            signature=sig,
            num_segments=n_seg,
            r_v_all=r_v,
            i_q_all=i_q,
            theta_all=theta,
            nonces=nonces,
            merkle_tree=tree,
            deep_sign_update=sign_updates,
            submitted_deep_sd={k: v.detach().cpu().clone() for k, v in new_deep.items()},
            submitted_shallow_sd={
                k: self.model.state_dict()[k].detach().cpu().clone()
                for k in self.model.shallow_state_keys()
            },
        )
        return sign_updates, n_seg, {"loss": last_loss, "client_id": self.client_id}

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> tuple[float, int, Dict[str, Scalar]]:
        self.set_parameters(parameters)
        self.model.eval()
        r_norm, q_norm = normalize_segments(self.r_v_raw, self.i_q_raw)
        with torch.no_grad():
            rb = torch.from_numpy(r_norm).to(self.device)
            qb = torch.from_numpy(q_norm).to(self.device)
            yb = torch.from_numpy(self.labels_raw).to(self.device)
            logits = self.model(rb, qb)
            loss = float(torch.nn.functional.cross_entropy(logits, yb).item())
            acc = float((logits.argmax(dim=-1) == yb).float().mean().item())
        return loss, len(self.labels_raw), {"accuracy": acc}


class PhyFedStrategy(Strategy):
    """Flower Strategy implementing Algorithm 1: Enrolment + KLCC + IKFA + HIDS + Weighted DSPFL Vote."""

    def __init__(
        self,
        global_model: PhyFedModel,
        registry: EnrolmentRegistry,
        ikfa_auditor: IKFAuditor,
        config: Dict,
        use_klcc: bool = True,
        use_ikfa: bool = True,
        use_hids: bool = True,
        use_weighted_vote: bool = True,
    ):
        self.global_model = global_model
        self.deep_keys = global_model.deep_state_keys()
        self.registry = registry
        self.ikfa_auditor = ikfa_auditor
        self.config = config
        self.use_klcc = use_klcc
        self.use_ikfa = use_ikfa
        self.use_hids = use_hids
        self.use_weighted_vote = use_weighted_vote

        self.server_lr = float(config["federated"]["server_lr"])
        self.server_lr_decay = float(config["federated"]["server_lr_decay"])
        self.klcc_secret_key = b"phyfed_klcc_secret_key_32bytes!!"

        self.klcc_verifier = KLCCVerifier(
            klcc_layer=global_model.klcc_layer,
            tau_sh=float(config["klcc"]["tau_sh"]),
            alpha_null=float(config["klcc"]["alpha_null"]),
            zeta=float(config["klcc"].get("zeta", 3.0)),
            sigma_floor=float(config["klcc"].get("sigma_floor", 0.08)),
        )
        self.hids_filters: Dict[str, HIDSParticleFilter] = {}
        self.verified_profiles: Dict[str, tuple[Dict[float, float], Dict[float, float]]] = {}
        self.round_logs: List[Dict] = []

    def initialize_parameters(self, client_manager=None) -> Optional[Parameters]:
        return ndarrays_to_parameters(state_dict_to_ndarrays(self.global_model.get_deep_state_dict()))

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager=None):
        return []

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager=None):
        return []

    def evaluate(self, server_round: int, parameters: Parameters):
        return None

    def aggregate_evaluate(self, server_round: int, results, failures):
        return None, {}

    def aggregate_fit(
        self,
        server_round: int,
        results: List[tuple[ClientProxy, FitRes]],
        failures: List[BaseException | tuple[ClientProxy, FitRes]],
    ) -> tuple[Optional[Parameters], Dict[str, Scalar]]:
        raise NotImplementedError("Use aggregate_phyfed_round() with ClientRoundPayload objects.")

    def aggregate_phyfed_round(
        self,
        server_round: int,
        payloads: List[ClientRoundPayload],
        client_attack_modes: Dict[str, str],
    ) -> tuple[NDArrays, Dict]:
        """Execute Algorithm 1 over client payloads for one federated round."""
        admitted_updates: List[tuple[NDArrays, float]] = []
        client_decisions: List[Dict] = []

        probe_pool = self.global_model.klcc_layer.probe_orders
        decoy_pool = self.global_model.klcc_layer.decoy_orders.cpu().numpy().tolist()

        for p in payloads:
            cid = p.client_id
            # 1. Enrolment check
            s_ok = self.registry.verify(cid, server_round, p.commitment_root, p.signature)
            k_ok, m_ok, f_ok = False, False, False
            weight = 0.0
            fail_reason = "" if s_ok else "enrolment"
            seg_idx: List[int] = list(range(p.num_segments))

            # 2. KLCC challenge & opening
            if s_ok:
                num_open = min(int(self.config["preprocessing"]["opened_segments_1500"]), p.num_segments)
                seg_idx, sel_probes, sel_decoys = sample_klcc_challenge(
                    self.klcc_secret_key, p.commitment_root, server_round, cid,
                    p.num_segments, num_open,
                    probe_pool, int(self.config["klcc"]["probe_orders_count"]),
                    decoy_pool, int(self.config["klcc"]["decoy_orders_count"]),
                )
                paths_valid = all(
                    MerkleTree.verify_proof(
                        hash_segment(p.r_v_all[idx], p.i_q_all[idx], p.theta_all[idx], p.nonces[idx]),
                        p.merkle_tree.get_proof(idx),
                        p.commitment_root,
                    )
                    for idx in seg_idx
                )
                r_open = torch.from_numpy(p.r_v_all[seg_idx])
                q_open = torch.from_numpy(p.i_q_all[seg_idx])

                if self.use_klcc:
                    mu_prof, sig_prof = self.verified_profiles.get(cid, (None, None))
                    k_ok, klcc_stats = self.klcc_verifier.evaluate_client(
                        r_open, q_open, sel_probes, sel_decoys, paths_valid, mu_prof, sig_prof
                    )
                else:
                    k_ok = paths_valid
                if not k_ok:
                    fail_reason = "klcc"

            # 3. IKFA model audit
            if s_ok and k_ok:
                if self.use_ikfa:
                    audit_model = PhyFedModel(
                        num_classes=self.config["model"]["num_classes"],
                        cnn_channels=tuple(self.config["model"]["cnn_channels"]),
                        gru_hidden_size=self.config["model"]["gru_hidden_size"],
                        embedding_dim=self.config["model"]["embedding_dim"],
                        dropout=self.config["model"]["dropout"],
                        klcc_layer=self.global_model.klcc_layer,
                    )
                    full_sd = {**p.submitted_shallow_sd, **p.submitted_deep_sd}
                    audit_model.load_state_dict(full_sd, strict=False)
                    m_ok, weight, _ = self.ikfa_auditor.audit(
                        audit_model, server_round, warmup=(server_round <= 1)
                    )
                else:
                    m_ok, weight = True, 1.0
                if not m_ok:
                    fail_reason = "ikfa"

            # 4. HIDS staleness test
            if s_ok and k_ok and m_ok:
                if self.use_hids:
                    if cid not in self.hids_filters:
                        h_cfg = self.config["hids"]
                        self.hids_filters[cid] = HIDSParticleFilter(
                            num_particles=h_cfg["num_particles"],
                            freeze_window=h_cfg["freeze_window"],
                            alpha_g=h_cfg["alpha_g"],
                            beta_g=h_cfg["beta_g"],
                            phi_h=h_cfg["phi_h"],
                            sigma_eps=h_cfg["sigma_eps"],
                            sigma_eta=h_cfg["sigma_eta"],
                            d_star=h_cfg["d_star"],
                            alpha_z=h_cfg["alpha_z"],
                            tau_f=h_cfg["tau_f"],
                            hi_offset=float(h_cfg.get("hi_offset", 0.25)),
                            lower_quantile=float(h_cfg.get("lower_quantile", 0.05)),
                            ess_threshold_ratio=float(h_cfg.get("ess_threshold_ratio", 0.50)),
                        )
                    hi_obs = compute_health_indicator(p.r_v_all[seg_idx])
                    f_ok, _ = self.hids_filters[cid].test_and_update(hi_obs, update_on_pass=True)
                else:
                    f_ok = True
                if not f_ok:
                    fail_reason = "hids"

            """[REJECT-ONLY ADMISSION - NO REPAIR LOGIC] Failed clients receive eff_weight = 0.0; no candidate repair/reconstruction is performed."""
            pi = s_ok and k_ok and m_ok and f_ok
            eff_weight = weight if (pi and self.use_weighted_vote) else (1.0 if pi else 0.0)
            if pi:
                admitted_updates.append((p.deep_sign_update, eff_weight))

            client_decisions.append({
                "round": server_round,
                "client_id": cid,
                "attack_mode": client_attack_modes.get(cid, "honest"),
                "admitted": pi,
                "fail_reason": fail_reason,
                "weight": eff_weight,
            })

        """[DSPFL SERVER AGGREGATION (Eq. 21)] Weighted DSPFL sign aggregation; running with all gates OFF executes pure DSPFL."""
        eta_g = self.server_lr * (self.server_lr_decay ** max(0, server_round - 1))
        curr_deep = state_dict_to_ndarrays(self.global_model.get_deep_state_dict())
        if admitted_updates:
            new_deep: NDArrays = []
            for idx, w_arr in enumerate(curr_deep):
                weighted_sum = np.zeros_like(w_arr, dtype=np.float32)
                for upd_arrays, w_i in admitted_updates:
                    weighted_sum += float(w_i) * upd_arrays[idx]
                new_deep.append((w_arr - eta_g * np.sign(weighted_sum)).astype(np.float32))
            self.global_model.load_deep_state_dict(ndarrays_to_state_dict(self.deep_keys, new_deep))
        else:
            new_deep = curr_deep

        summary = {
            "round": server_round,
            "num_clients": len(payloads),
            "num_admitted": len(admitted_updates),
            "eta_g": eta_g,
            "decisions": client_decisions,
        }
        self.round_logs.append(summary)
        return new_deep, summary
