"""Healing-Aware Irreversible-Damage Staleness Test (HIDS) module (Section 4.6, Eqs. 18-20)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np  # type: ignore
from scipy.stats import gamma as gamma_dist  # type: ignore


def compute_health_indicator(r_v: np.ndarray) -> float:
    """Public encoder mapping opened vibration segments to scalar Health Indicator HI_i^t."""
    rms = float(np.sqrt(np.mean(np.asarray(r_v, dtype=np.float64) ** 2)))
    return rms


class HIDSParticleFilter:
    """500-particle filter tracking irreversible damage d_{i,t} and healing h_{i,t} (Eq. 18-20)."""

    def __init__(
        self,
        num_particles: int = 500,
        freeze_window: int = 30,
        alpha_g: float = 0.05,
        beta_g: float = 1.0,
        phi_h: float = 0.92,
        sigma_eps: float = 0.12,
        sigma_eta: float = 0.10,
        d_star: float = 0.50,
        alpha_z: float = 0.05,
        tau_f: float = 2.50,
        hi_offset: float = 0.25,
        lower_quantile: float = 0.05,
        ess_threshold_ratio: float = 0.50,
        seed: int = 42,
    ):
        self.num_particles = num_particles
        self.freeze_window = freeze_window
        self.alpha_g = alpha_g
        self.beta_g = beta_g
        self.phi_h = phi_h
        self.sigma_eps = sigma_eps
        self.sigma_eta = sigma_eta
        self.d_star = d_star
        self.alpha_z = alpha_z
        self.tau_f = tau_f
        self.hi_offset = hi_offset
        self.lower_quantile = lower_quantile
        self.ess_threshold_ratio = ess_threshold_ratio
        self.rng = np.random.default_rng(seed)

        # Combined spread sigma_tot (Eq. 19)
        self.sigma_tot = float(np.sqrt(sigma_eps ** 2 + (sigma_eta ** 2) / (1.0 - phi_h ** 2)))

        # Per-unit state
        self.d_particles = np.zeros(num_particles, dtype=np.float64)
        self.h_particles = np.zeros(num_particles, dtype=np.float64)
        self.weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)
        self.delta_history: list[float] = []
        self.restart_accum = 0.0
        self.round_idx = 0

    def phi_link(self, d: np.ndarray | float) -> np.ndarray | float:
        """Increasing link function phi(d) = hi_offset + d."""
        return self.hi_offset + d

    def _d_lo(self) -> float:
        idx = np.argsort(self.d_particles)
        cdf = np.cumsum(self.weights[idx])
        pos = int(np.searchsorted(cdf, self.lower_quantile))
        pos = min(pos, len(idx) - 1)
        return float(self.d_particles[idx[pos]])

    def test_and_update(
        self,
        hi_obs: float,
        dt: float = 1.0,
        restart_offset: float = 0.0,
        update_on_pass: bool = True,
    ) -> tuple[bool, Dict[str, float]]:
        """Evaluate HIDS staleness test (Eq. 20) and update particle filter if admitted."""
        self.round_idx += 1
        d_lo_prev = self._d_lo()

        # Reversal statistic Lambda_{i,t} (Eq. 19)
        adj_hi = hi_obs - (self.restart_accum + restart_offset)
        lambda_stat = float((self.phi_link(d_lo_prev) - adj_hi) / self.sigma_tot)
        reversal_ok = lambda_stat <= self.tau_f

        # Propagate particles tentatively to compute growth statistic S_{i,t}
        shape = max(1e-4, self.alpha_g * dt)
        scale = 1.0 / self.beta_g
        deltas = self.rng.gamma(shape=shape, scale=scale, size=self.num_particles)
        d_pred = self.d_particles + deltas

        propagating = d_pred >= self.d_star
        eta = self.rng.normal(0.0, self.sigma_eta, size=self.num_particles)
        h_pred = np.where(propagating, self.phi_h * self.h_particles + eta, 0.0)

        mean_hi = self.phi_link(d_pred) + h_pred
        log_lik = -0.5 * ((adj_hi - mean_hi) / self.sigma_eps) ** 2
        log_lik -= np.max(log_lik)
        w_new = self.weights * np.exp(log_lik)
        w_sum = np.sum(w_new)
        if w_sum <= 1e-15 or not np.isfinite(w_sum):
            w_new = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
        else:
            w_new /= w_sum

        exp_delta = float(np.sum(w_new * deltas))
        recent_deltas = (self.delta_history + [exp_delta])[-self.freeze_window :]
        s_stat = float(np.sum(recent_deltas))

        freeze_ok = True
        if d_lo_prev >= self.d_star and len(recent_deltas) >= self.freeze_window:
            thresh_growth = float(
                gamma_dist.ppf(self.alpha_z, a=self.alpha_g * self.freeze_window * dt, scale=scale)
            )
            if s_stat < thresh_growth:
                freeze_ok = False

        passed = reversal_ok and freeze_ok

        if passed and update_on_pass:
            self.restart_accum += restart_offset
            self.delta_history.append(exp_delta)
            # Systematic resampling when ESS drops below ess_threshold_ratio * N_p
            ess = 1.0 / float(np.sum(w_new ** 2))
            if ess < self.ess_threshold_ratio * self.num_particles:
                positions = (self.rng.random() + np.arange(self.num_particles)) / self.num_particles
                cumsum = np.cumsum(w_new)
                cumsum[-1] = 1.0
                idx = np.searchsorted(cumsum, positions)
                self.d_particles = d_pred[idx]
                self.h_particles = h_pred[idx]
                self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
            else:
                self.d_particles = d_pred
                self.h_particles = h_pred
                self.weights = w_new

        stats = {
            "passed": 1.0 if passed else 0.0,
            "lambda_stat": lambda_stat,
            "s_stat": s_stat,
            "d_lo": d_lo_prev,
            "hi_obs": hi_obs,
            "reversal_ok": 1.0 if reversal_ok else 0.0,
            "freeze_ok": 1.0 if freeze_ok else 0.0,
        }
        return passed, stats
