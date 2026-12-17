"""Interventional Kinematic Faithfulness Audit (IKFA) module (Section 4.5, Eqs. 14-17)."""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence

import numpy as np  # type: ignore
from scipy.stats import spearmanr  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

from src.preprocessing import BearingGeometry, normalize_segments
from src.security import sample_ikfa_challenge


def generate_kinematic_intervention(
    r_v_healthy: np.ndarray,
    i_q_healthy: np.ndarray,
    nu_order: float,
    amplitude: float,
    f_r: float = 25.0,
    f_res: float = 6800.0,
    t_r: float = 0.0025,
    sampling_rate_hz: float = 64000.0,
    window_revolutions: int = 50,
    ball_slip_std: float = 0.015,
    kappa_c: float = 0.15,
    is_sham: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject secret impulse train at order nu_order (or equal-energy sham) into healthy windows (Eq. 14).

    Args:
        r_v_healthy: [Q, L_s] healthy vibration segments.
        i_q_healthy: [Q, L_s] healthy torque-producing current segments.
        nu_order: Target kinematic order (BPFO/BPFI) or sham decoy order nu'.
        amplitude: Injection amplitude in multiples of window RMS.
        is_sham: If True, injects equal-energy resonance at sham order nu'.
    """
    rng = np.random.default_rng(seed)
    q_count, ls = r_v_healthy.shape
    duration_s = float(window_revolutions) / float(f_r)
    dt = duration_s / float(ls)
    t_grid = np.arange(ls, dtype=np.float64) * dt
    theta_grid = np.linspace(0.0, 2.0 * np.pi * window_revolutions, ls, endpoint=False, dtype=np.float64)

    # Decaying resonance impulse kernel (sampled at KLCCLayer reference rate)
    dt_carrier = 1.0 / float(sampling_rate_hz)
    imp_len = min(ls, max(32, int(0.012 / dt_carrier)))
    t_imp = np.arange(imp_len, dtype=np.float64) * dt_carrier
    kernel = np.exp(-t_imp / t_r) * np.sin(2.0 * np.pi * f_res * t_imp)

    r_out = r_v_healthy.astype(np.float64).copy()
    q_out = i_q_healthy.astype(np.float64).copy()

    for idx in range(q_count):
        mean_dt = 1.0 / (nu_order * f_r)
        t_curr = rng.uniform(0.0, mean_dt)
        imp_train = np.zeros(ls, dtype=np.float64)
        while t_curr < duration_s:
            pos = int(t_curr / dt)
            if 0 <= pos < ls:
                imp_train[pos] += 1.0
            jitter = 0.0 if is_sham else rng.normal(0.0, ball_slip_std)
            t_curr += mean_dt * max(0.5, 1.0 + jitter)

        vib_inj = np.convolve(imp_train, kernel, mode="full")[:ls]
        vib_rms = np.sqrt(np.mean(vib_inj ** 2)) + 1e-8
        win_rms = np.sqrt(np.mean(r_out[idx] ** 2)) + 1e-8
        vib_inj = vib_inj * (amplitude * win_rms / vib_rms)
        r_out[idx] += vib_inj

        # Coupled current modulation at nu_order (scaled relative to i_q RMS)
        q_rms = np.sqrt(np.mean(q_out[idx] ** 2)) + 1e-8
        cur_inj = amplitude * kappa_c * q_rms * np.cos(nu_order * theta_grid)
        q_out[idx] += cur_inj

    r_norm, q_norm = normalize_segments(r_out.astype(np.float32), q_out.astype(np.float32))
    return r_norm, q_norm


class IKFAuditor:
    """Server-side Interventional Kinematic Faithfulness Audit (Eqs. 14-17)."""

    def __init__(
        self,
        geom: BearingGeometry,
        r_v_server: np.ndarray,
        i_q_server: np.ndarray,
        decoy_pool: Sequence[float],
        amplitude_levels: Sequence[float] = (0.1, 0.325, 0.55, 0.775, 1.0),
        audited_classes: Sequence[int] = (1, 2),
        theta_rho: float = 0.50,
        theta_psi: float = 0.50,
        theta_chi: float = 0.25,
        secret_key: bytes = b"phyfed_ikfa_secret_key_32bytes!!",
        device: str = "cpu",
    ):
        self.geom = geom
        self.r_v_server, self.i_q_server = normalize_segments(r_v_server, i_q_server)
        self.decoy_pool = list(decoy_pool)
        self.amplitude_levels = list(amplitude_levels)
        self.audited_classes = list(audited_classes)
        self.theta_rho = theta_rho
        self.theta_psi = theta_psi
        self.theta_chi = theta_chi
        self.secret_key = secret_key
        self.device = torch.device(device)

        self.class_orders = {
            1: geom.nu_bpfo,
            2: geom.nu_bpfi,
        }

    @staticmethod
    def hash_model(model: nn.Module) -> bytes:
        h = hashlib.sha256()
        for p in model.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
        return h.digest()

    @torch.no_grad()
    def _mean_logits(self, model: nn.Module, r_v: np.ndarray, i_q: np.ndarray) -> np.ndarray:
        model.eval()
        rv_t = torch.from_numpy(r_v).to(self.device)
        iq_t = torch.from_numpy(i_q).to(self.device)
        logits = model(rv_t, iq_t)
        return logits.mean(dim=0).cpu().numpy()

    def audit(
        self,
        model: nn.Module,
        round_idx: int,
        seed_offset: int = 0,
        warmup: bool = False,
    ) -> tuple[bool, float, Dict[str, float]]:
        """[REVIEWER DEMO 6] IKFA AUDIT (Eqs. 14-17): Evaluates sham chi <= theta_chi and class-order Spearman/margin (warmup=True skips Round-1 rho/psi rejection)."""
        model.to(self.device)
        model_hash = self.hash_model(model)
        sham_order, f_res = sample_ikfa_challenge(
            self.secret_key, model_hash, round_idx, self.decoy_pool
        )

        base_logits = self._mean_logits(model, self.r_v_server, self.i_q_server)
        a_max = self.amplitude_levels[-1]

        # Sham responses across amplitude ladder
        sham_deltas: List[np.ndarray] = []
        for l_idx, amp in enumerate(self.amplitude_levels):
            r_sh, q_sh = generate_kinematic_intervention(
                self.r_v_server, self.i_q_server,
                nu_order=sham_order, amplitude=amp, f_res=f_res,
                is_sham=True, seed=round_idx * 100 + l_idx + seed_offset,
            )
            sham_deltas.append(self._mean_logits(model, r_sh, q_sh) - base_logits)

        chi = float(np.max(np.abs(sham_deltas[-1])))

        rho_scores: Dict[int, float] = {}
        psi_scores: Dict[int, float] = {}
        all_pass = chi <= self.theta_chi

        for c in self.audited_classes:
            nu_c = self.class_orders[c]
            net_c_ladder = []
            last_delta_c = None
            for l_idx, amp in enumerate(self.amplitude_levels):
                r_inj, q_inj = generate_kinematic_intervention(
                    self.r_v_server, self.i_q_server,
                    nu_order=nu_c, amplitude=amp, f_res=f_res,
                    is_sham=False, seed=round_idx * 1000 + c * 50 + l_idx + seed_offset,
                )
                delta = self._mean_logits(model, r_inj, q_inj) - base_logits
                net_c_ladder.append(float(delta[c] - sham_deltas[l_idx][c]))
                last_delta_c = delta

            if np.std(net_c_ladder) < 1e-12:
                rho_c = 0.0
            else:
                corr, _ = spearmanr(self.amplitude_levels, net_c_ladder)
                rho_c = 0.0 if np.isnan(corr) else float(corr)

            assert last_delta_c is not None
            net_vec = last_delta_c - sham_deltas[-1]
            other_max = float(np.max([net_vec[k] for k in range(len(net_vec)) if k != c]))
            psi_c = float(net_vec[c] - other_max)

            rho_scores[c] = rho_c
            psi_scores[c] = psi_c
            if not warmup and (rho_c < self.theta_rho or psi_c < self.theta_psi):
                all_pass = False

        min_psi = min(psi_scores.values()) if psi_scores else 0.0
        min_rho = min(rho_scores.values()) if rho_scores else 0.0
        weight = float(F.softplus(torch.tensor(min_psi)).item()) if all_pass else 0.0

        stats = {
            "admitted": 1.0 if all_pass else 0.0,
            "weight": weight,
            "min_rho": min_rho,
            "min_psi": min_psi,
            "chi": chi,
            "sham_order": sham_order,
        }
        return all_pass, weight, stats
