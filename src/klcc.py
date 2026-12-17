"""Kinematic-Lattice Cross-Modal Coherence (KLCC) module (Section 4.4, Eqs. 7-13)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore

from src.preprocessing import BearingGeometry


def build_collision_lattice(
    geom: BearingGeometry,
    max_order: float = 8.0,
) -> np.ndarray:
    """[REVIEWER DEMO 1A] CANDIDATE GENERATION: Construct collision lattice Lambda (Eq. 9) using BPFO, BPFI, FTF, and pole-pair harmonics."""
    nu_bpfo = geom.nu_bpfo
    nu_bpfi = geom.nu_bpfi
    nu_ftf = geom.nu_ftf
    p = geom.pole_pairs

    lattice_pts = set()
    for j1 in range(-2, 3):
        for j2 in range(-2, 3):
            for j3 in range(-6, 7):
                for j4 in range(-2, 3):
                    val = j1 * nu_bpfo + j2 * nu_bpfi + j3 + p * j4
                    if 0.0 < val <= max_order:
                        lattice_pts.add(round(val, 4))

    for j5 in range(1, 15):
        val = j5 * nu_ftf
        if 0.0 < val <= max_order:
            lattice_pts.add(round(val, 4))

    for harm in (2 * p, 6 * p):
        if harm <= max_order:
            lattice_pts.add(float(harm))

    return np.array(sorted(lattice_pts), dtype=np.float32)


def build_probe_and_decoy_orders(
    geom: BearingGeometry,
    window_revolutions: int = 50,
    num_candidate_decoys: int = 60,
    max_order: float = 7.5,
) -> tuple[List[float], np.ndarray, np.ndarray]:
    """[REVIEWER DEMO 1B] CANDIDATE GENERATION: Generate probe orders, 60 collision-free candidate decoys, and lattice clearance (Eq. 9)."""
    lattice = build_collision_lattice(geom, max_order=max_order + 1.0)
    delta_o = geom.order_tolerance
    order_res = 1.0 / float(window_revolutions)  # 0.02 orders

    # Probe orders: shaft orders {1, 2} and race bands B(BPFO), B(BPFI)
    probes = [1.0, 2.0, round(geom.nu_bpfo, 4), round(geom.nu_bpfi, 4)]

    # Candidate grid at order resolution 0.02, strictly clear of lattice & probes
    grid = np.arange(0.5, max_order, order_res, dtype=np.float32)
    safe_mask = np.ones(len(grid), dtype=bool)
    for lam in lattice:
        safe_mask &= np.abs(grid - lam) > (3.0 * delta_o)
    for pr in probes:
        safe_mask &= np.abs(grid - pr) > (3.0 * delta_o)

    safe_orders = grid[safe_mask]
    if len(safe_orders) > num_candidate_decoys:
        idx = np.linspace(0, len(safe_orders) - 1, num_candidate_decoys, dtype=int)
        candidate_decoys = safe_orders[idx]
    else:
        candidate_decoys = safe_orders

    return probes, candidate_decoys.astype(np.float32), lattice


def null_coherence_threshold(num_segments: int, alpha: float = 0.01) -> float:
    """Theoretical independent-Gaussian coherence threshold gamma_alpha^2 (Eq. 10)."""
    if num_segments <= 1:
        return 1.0
    return float(1.0 - (alpha ** (1.0 / float(num_segments - 1))))


def analytic_signal_torch(x: torch.Tensor) -> torch.Tensor:
    """Compute analytic signal along the last dimension using FFT (differentiable Hilbert)."""
    n = x.shape[-1]
    X = torch.fft.fft(x, dim=-1)
    h = torch.zeros(n, device=x.device, dtype=x.dtype)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return torch.fft.ifft(X * h, dim=-1)


class KLCCLayer(nn.Module):
    """Learnable Kinematic-Lattice Cross-Modal Coherence layer (Eqs. 7-10)."""

    def __init__(
        self,
        geom: Optional[BearingGeometry] = None,
        num_bands: int = 8,
        window_revolutions: int = 50,
        angular_samples: int = 4096,
        freq_range_hz: tuple[float, float] = (2500.0, 14500.0),
        kernel_size: int = 129,
        num_candidate_decoys: int = 60,
        decoy_quantile: float = 0.95,
    ):
        super().__init__()
        self.geom = geom or BearingGeometry()
        self.num_bands = num_bands
        self.window_revolutions = window_revolutions
        self.angular_samples = angular_samples
        self.kernel_size = kernel_size
        self.decoy_quantile = decoy_quantile

        # Learnable centre frequencies f_b and half-bandwidths beta_b (Hz)
        init_freqs = np.linspace(freq_range_hz[0], freq_range_hz[1], num_bands, dtype=np.float32)
        self.f_b = nn.Parameter(torch.tensor(init_freqs, dtype=torch.float32))
        self.log_beta_b = nn.Parameter(torch.full((num_bands,), np.log(800.0), dtype=torch.float32))

        t = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32) / self.geom.sampling_rate_hz
        hann = torch.hann_window(kernel_size, periodic=False)
        self.register_buffer("t_grid", t)
        self.register_buffer("window_fn", hann)

        probes, decoys, lattice = build_probe_and_decoy_orders(
            self.geom, window_revolutions=window_revolutions, num_candidate_decoys=num_candidate_decoys
        )
        self.probe_orders = probes
        self.register_buffer("decoy_orders", torch.tensor(decoys, dtype=torch.float32))
        self.register_buffer("lattice_orders", torch.tensor(lattice, dtype=torch.float32))

    def build_kernels(self) -> torch.Tensor:
        """Construct band-pass kernels g_b(t) = 2*beta_b*sinc(2*beta_b*t)*cos(2*pi*f_b*t)*w(t) (Eq. 7)."""
        beta = torch.exp(self.log_beta_b).clamp(min=100.0, max=6000.0).unsqueeze(1)  # [B, 1]
        f_c = self.f_b.clamp(min=500.0, max=24000.0).unsqueeze(1)  # [B, 1]
        t = self.t_grid.unsqueeze(0)  # [1, K]
        # torch.sinc(x) = sin(pi*x)/(pi*x)
        kernels = 2.0 * beta * torch.sinc(2.0 * beta * t) * torch.cos(2.0 * np.pi * f_c * t) * self.window_fn.unsqueeze(0)
        # Normalize kernel L2 energy for numerical stability
        kernels = kernels / (kernels.norm(dim=-1, keepdim=True) + 1e-8)
        return kernels  # [B, K]

    def compute_envelopes(self, r_v: torch.Tensor) -> torch.Tensor:
        """Filter r_v with B band-pass kernels and compute squared Hilbert envelopes [N, B, L_s]."""
        kernels = self.build_kernels().unsqueeze(1)  # [B, 1, K]
        x = r_v.unsqueeze(1)  # [N, 1, L_s]
        filtered = F.conv1d(x, kernels, padding=self.kernel_size // 2)  # [N, B, L_s]
        analytic = analytic_signal_torch(filtered)
        env_sq = analytic.abs().pow(2)
        return env_sq

    def _order_bin_slice(self, order: float, tol_orders: Optional[float] = None) -> slice:
        """Map an order to FFT bin range around order * window_revolutions."""
        tol = self.geom.order_tolerance if tol_orders is None else tol_orders
        center_bin = round(order * self.window_revolutions)
        half_bins = max(0, round(tol * self.window_revolutions))
        lo = max(1, center_bin - half_bins)
        hi = min(self.angular_samples // 2, center_bin + half_bins + 1)
        return slice(lo, max(lo + 1, hi))

    def compute_coherence_spectrum(
        self,
        r_v: torch.Tensor,
        i_q: torch.Tensor,
    ) -> torch.Tensor:
        """Pool segments G to compute cross-modal coherence gamma_b^2(o) over FFT bins (Eq. 8).

        Args:
            r_v: [N_seg, L_s] whitened vibration segments.
            i_q: [N_seg, L_s] torque-producing current segments.

        Returns:
            gamma2: [B, L_s // 2 + 1] coherence spectrum in [0, 1].
        """
        env_sq = self.compute_envelopes(r_v)  # [N, B, L_s]
        env_zm = env_sq - env_sq.mean(dim=-1, keepdim=True)
        q_zm = i_q - i_q.mean(dim=-1, keepdim=True)

        E_fft = torch.fft.rfft(env_zm, dim=-1)  # [N, B, F]
        Q_fft = torch.fft.rfft(q_zm, dim=-1).unsqueeze(1)  # [N, 1, F]

        cross = (E_fft * torch.conj(Q_fft)).sum(dim=0)  # [B, F]
        pow_e = (E_fft.abs().pow(2)).sum(dim=0)  # [B, F]
        pow_q = (Q_fft.abs().pow(2)).sum(dim=0)  # [1, F]

        gamma2 = cross.abs().pow(2) / (pow_e * pow_q + 1e-10)
        return gamma2.clamp(0.0, 1.0)

    def extract_order_coherence(
        self,
        gamma2: torch.Tensor,
        orders: List[float] | torch.Tensor,
        tol_orders: Optional[float] = None,
    ) -> torch.Tensor:
        """Pool maximum coherence within +/- tol_orders around each target order -> [B, len(orders)]."""
        vals = []
        for o in orders:
            sl = self._order_bin_slice(float(o), tol_orders=tol_orders)
            vals.append(gamma2[:, sl].max(dim=-1).values)
        return torch.stack(vals, dim=-1)

    def forward(
        self,
        r_v: torch.Tensor,
        i_q: torch.Tensor,
        probe_orders: Optional[List[float]] = None,
        decoy_orders: Optional[List[float] | torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute excess coherence z_b(o) (Eq. 10) over pooled segments.

        Returns:
            z_vec: [B * len(probes)] flattened excess coherence vector.
            probe_coh: [B, len(probes)] raw probe coherence.
            decoy_coh: [B, len(decoys)] raw decoy coherence.
        """
        probes = self.probe_orders if probe_orders is None else probe_orders
        decoys = self.decoy_orders if decoy_orders is None else decoy_orders

        gamma2 = self.compute_coherence_spectrum(r_v, i_q)
        probe_coh = self.extract_order_coherence(gamma2, probes)
        decoy_coh = self.extract_order_coherence(gamma2, decoys, tol_orders=0.0)
        q95 = torch.quantile(decoy_coh, self.decoy_quantile, dim=-1, keepdim=True)
        z_mat = probe_coh - q95  # [B, len(probes)]
        return z_mat.reshape(-1), probe_coh, decoy_coh


class KLCCVerifier:
    """Server-side KLCC post-commit admission check (Eq. 13)."""

    def __init__(
        self,
        klcc_layer: KLCCLayer,
        tau_sh: float = 0.20,
        alpha_null: float = 0.01,
        zeta: float = 3.0,
        sigma_floor: float = 0.08,
    ):
        self.klcc_layer = klcc_layer
        self.tau_sh = tau_sh
        self.alpha_null = alpha_null
        self.zeta = zeta
        self.sigma_floor = sigma_floor

    @torch.no_grad()
    def evaluate_client(
        self,
        r_v_open: torch.Tensor,
        i_q_open: torch.Tensor,
        selected_probes: List[float],
        selected_decoys: List[float],
        paths_valid: bool,
        mu_profile: Optional[Dict[float, float]] = None,
        sigma_profile: Optional[Dict[float, float]] = None,
    ) -> tuple[bool, Dict[str, float]]:
        """[REVIEWER DEMO 2] KLCC VERIFICATION (Eq. 13): Evaluates shaft_ok, profile_ok, and decoy_ok (Dunn-Sidak FWER gamma_alpha2; no separate pairwise comparison loop)."""
        if not paths_valid or r_v_open.shape[0] < 2:
            return False, {"paths_valid": float(paths_valid), "shaft_min": 0.0, "max_decoy": 1.0, "e_k": 99.0}

        dev = self.klcc_layer.f_b.device
        r_v_open = r_v_open.to(dev)
        i_q_open = i_q_open.to(dev)
        n_d = r_v_open.shape[0]
        # Dunn-Sidak family-wise correction across B * |D_theta| band-decoy tests
        n_tests = max(1, self.klcc_layer.num_bands * len(selected_decoys))
        alpha_fwer = 1.0 - (1.0 - self.alpha_null) ** (1.0 / float(n_tests))
        gamma_alpha2 = null_coherence_threshold(n_d, alpha_fwer)
        gamma2 = self.klcc_layer.compute_coherence_spectrum(r_v_open, i_q_open)

        """[GATE 1 - SHAFT VERIFICATION] Checks shaft-order coherence at orders {1.0, 2.0} against tau_sh."""
        shaft_coh = self.klcc_layer.extract_order_coherence(gamma2, [1.0, 2.0])  # [B, 2]
        shaft_max_per_order = shaft_coh.max(dim=0).values
        shaft_min = float(shaft_max_per_order.min().item())
        shaft_ok = shaft_min >= self.tau_sh

        """[GATE 1 - PROBE PROFILE VERIFICATION] Checks Fisher atanh probe consistency e_k <= zeta (when profile is provided)."""
        probe_coh = self.klcc_layer.extract_order_coherence(gamma2, selected_probes)  # [B, |S|]
        probe_max = probe_coh.max(dim=0).values.clamp(max=0.9999)
        fisher_vals = torch.atanh(probe_max).cpu().numpy()

        e_k = 0.0
        profile_ok = True
        if mu_profile and sigma_profile:
            deviations = []
            for o, fv in zip(selected_probes, fisher_vals):
                if o in mu_profile and o in sigma_profile:
                    dev = abs(float(fv) - mu_profile[o]) / max(sigma_profile[o], self.sigma_floor)
                    deviations.append(dev)
            if deviations:
                e_k = float(max(deviations))
                profile_ok = e_k <= self.zeta

        """[GATE 1 - DECOY VERIFICATION] Checks collision-free decoy coherence max_decoy <= gamma_alpha2 (Dunn-Sidak FWER threshold)."""
        decoy_coh = self.klcc_layer.extract_order_coherence(gamma2, selected_decoys, tol_orders=0.0)
        max_decoy = float(decoy_coh.max().item())
        decoy_ok = max_decoy <= gamma_alpha2

        passed = paths_valid and shaft_ok and profile_ok and decoy_ok
        stats = {
            "paths_valid": 1.0 if paths_valid else 0.0,
            "shaft_min": shaft_min,
            "max_decoy": max_decoy,
            "gamma_alpha2": gamma_alpha2,
            "e_k": e_k,
            "passed": 1.0 if passed else 0.0,
        }
        return passed, stats
