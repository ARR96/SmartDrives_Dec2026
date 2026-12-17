"""[REVIEWER DEMO 5] BASELINE IMPLEMENTATIONS (Section 6.1):
FLGMM, ProFL, Bai et al., Hu et al., FedRepu, Linear torque-current check, and RMS monotonicity test.
NOTE: DSPFL is NOT in this file — DSPFL sign-based aggregation is implemented in src/federated.py.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np  # type: ignore
from sklearn.mixture import GaussianMixture  # type: ignore


def flatten_updates(updates: Sequence[List[np.ndarray]]) -> np.ndarray:
    """Flatten each client's list of parameter arrays into a 1D vector [M, D]."""
    return np.stack([np.concatenate([u.ravel() for u in client_u]) for client_u in updates], axis=0)


def flgmm_filter(updates: Sequence[List[np.ndarray]], sigma_k: float = 2.0) -> List[bool]:
    """FLGMM [23]: Euclidean distance to centroid + 2-component GMM / Shewhart control limit."""
    vecs = flatten_updates(updates)
    centroid = np.mean(vecs, axis=0, keepdims=True)
    dists = np.linalg.norm(vecs - centroid, axis=1)
    if len(dists) < 4 or np.std(dists) < 1e-8:
        return [True] * len(dists)
    gmm = GaussianMixture(n_components=2, random_state=42).fit(dists.reshape(-1, 1))
    benign_comp = int(np.argmin(gmm.means_.ravel()))
    mu = float(gmm.means_.ravel()[benign_comp])
    sigma = float(np.sqrt(gmm.covariances_.ravel()[benign_comp])) + 1e-6
    limit = mu + sigma_k * sigma
    return [bool(d <= limit) for d in dists]


def profl_filter(updates: Sequence[List[np.ndarray]], sigma_k: float = 1.5) -> List[bool]:
    """ProFL [24]: Inverse pairwise-distance outlier rejection."""
    vecs = flatten_updates(updates)
    n = len(vecs)
    if n < 3:
        return [True] * n
    dist_mat = np.linalg.norm(vecs[:, None, :] - vecs[None, :, :], axis=-1)
    mean_dist = dist_mat.sum(axis=1) / max(1, n - 1)
    thresh = float(np.median(mean_dist) + sigma_k * np.std(mean_dist))
    return [bool(d <= thresh) for d in mean_dist]


def bai_spectral_filter(updates: Sequence[List[np.ndarray]], sigma_k: float = 1.3) -> List[bool]:
    """Bai et al. [27]: Spectral norm / top-eigenvector projection outlier detection."""
    vecs = flatten_updates(updates)
    if len(vecs) < 3:
        return [True] * len(vecs)
    centered = vecs - np.mean(vecs, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = np.abs(centered @ vt[0])
    thresh = float(np.median(proj) + sigma_k * np.std(proj))
    return [bool(p <= thresh) for p in proj]


def hu_frequency_filter(responses: Sequence[np.ndarray], sigma_k: float = 1.4) -> List[bool]:
    """Hu et al. [28]: Frequency-domain signature comparison across client models."""
    specs = np.stack([np.abs(np.fft.rfft(r.ravel())) for r in responses], axis=0)
    median_spec = np.median(specs, axis=0, keepdims=True)
    dists = np.linalg.norm(specs - median_spec, axis=1)
    thresh = float(np.median(dists) + sigma_k * np.std(dists))
    return [bool(d <= thresh) for d in dists]


def fedrepu_filter(
    updates: Sequence[List[np.ndarray]],
    prev_scores: np.ndarray | None = None,
    ema: float = 0.7,
    sigma_k: float = 1.2,
) -> tuple[List[bool], np.ndarray]:
    """FedRepu [5]: Reputation-based filtering from cosine similarity to fleet mean."""
    vecs = flatten_updates(updates)
    mean_v = np.mean(vecs, axis=0)
    norms = np.linalg.norm(vecs, axis=1) * (np.linalg.norm(mean_v) + 1e-8) + 1e-8
    cos_sim = (vecs @ mean_v) / norms
    scores = cos_sim if prev_scores is None else ema * prev_scores + (1.0 - ema) * cos_sim
    thresh = float(np.median(scores) - sigma_k * np.std(scores))
    return [bool(s >= thresh) for s in scores], scores


def linear_torque_current_check(r_v: np.ndarray, i_q: np.ndarray, tol: float = 0.35) -> bool:
    """Linear check [33]: steady torque-current correlation / energy ratio."""
    e_v = float(np.mean(r_v ** 2))
    e_q = float(np.mean(i_q ** 2))
    ratio = abs(e_v - e_q) / (e_v + e_q + 1e-8)
    return ratio <= tol


def rms_monotonicity_test(hi_history: Sequence[float], hi_curr: float, tol: float = 0.05) -> bool:
    """Raw RMS monotonicity check: rejects any drop below recent maximum minus tol."""
    if not hi_history:
        return True
    return hi_curr >= (float(np.max(hi_history)) - tol)
