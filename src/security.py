"""Cryptographic commitments, Merkle trees, enrolment verification, PRF challenge sampling,
and adversarial attack simulators (Section 4.1-4.3, Table 2).
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np  # type: ignore


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hash_segment(r_v: np.ndarray, i_q: np.ndarray, theta: np.ndarray, nonce: bytes) -> bytes:
    """Compute H(X_{i,zeta}^t || rho_{i,zeta}^t) (Eq. 6)."""
    h = hashlib.sha256()
    h.update(np.asarray(r_v, dtype=np.float32).tobytes())
    h.update(np.asarray(i_q, dtype=np.float32).tobytes())
    h.update(np.asarray(theta, dtype=np.float32).tobytes())
    h.update(nonce)
    return h.digest()


class MerkleTree:
    """Binary SHA-256 Merkle tree over committed segment hashes."""

    def __init__(self, leaves: Sequence[bytes]):
        if not leaves:
            raise ValueError("MerkleTree requires at least one leaf.")
        self.num_leaves = len(leaves)
        self.levels: List[List[bytes]] = [list(leaves)]
        curr = list(leaves)
        while len(curr) > 1:
            if len(curr) % 2 == 1:
                curr.append(curr[-1])
            nxt = [sha256_bytes(curr[i] + curr[i + 1]) for i in range(0, len(curr), 2)]
            self.levels.append(nxt)
            curr = nxt

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def root_hex(self) -> str:
        return self.root.hex()

    def get_proof(self, index: int) -> List[tuple[bytes, bool]]:
        """Return Merkle authentication path as [(sibling_hash, sibling_is_left), ...]."""
        if not (0 <= index < self.num_leaves):
            raise IndexError(f"Leaf index {index} out of range [0, {self.num_leaves}).")
        proof: List[tuple[bytes, bool]] = []
        idx = index
        for level in self.levels[:-1]:
            padded = level if len(level) % 2 == 0 else level + [level[-1]]
            if idx % 2 == 0:
                proof.append((padded[idx + 1], False))
            else:
                proof.append((padded[idx - 1], True))
            idx //= 2
        return proof

    @staticmethod
    def verify_proof(leaf_hash: bytes, proof: Sequence[tuple[bytes, bool]], expected_root: bytes) -> bool:
        """[REVIEWER DEMO 4B] MERKLE VERIFICATION: Verifies SHA-256 Merkle inclusion proof against committed root."""
        curr = leaf_hash
        for sib, sib_is_left in proof:
            if sib_is_left:
                curr = sha256_bytes(sib + curr)
            else:
                curr = sha256_bytes(curr + sib)
        return hmac.compare_digest(curr, expected_root)


class EnrolmentRegistry:
    """Enrolment check s_i^t in {0, 1} verifying client signatures and (id_i, t) freshness (Lemma 1)."""

    def __init__(self):
        self._keys: Dict[str, bytes] = {}
        self._seen_pairs: set[tuple[str, int]] = set()

    def register_client(self, client_id: str, secret_key: Optional[bytes] = None) -> bytes:
        key = secret_key if secret_key is not None else os.urandom(32)
        self._keys[client_id] = key
        return key

    @staticmethod
    def sign_commitment(secret_key: bytes, root: bytes, round_idx: int, client_id: str) -> bytes:
        msg = root + round_idx.to_bytes(8, "big") + client_id.encode("utf-8")
        return hmac.new(secret_key, msg, hashlib.sha256).digest()

    def verify(self, client_id: str, round_idx: int, root: bytes, signature: bytes) -> bool:
        if client_id not in self._keys:
            return False
        if (client_id, round_idx) in self._seen_pairs:
            return False
        expected = self.sign_commitment(self._keys[client_id], root, round_idx, client_id)
        if not hmac.compare_digest(expected, signature):
            return False
        self._seen_pairs.add((client_id, round_idx))
        return True


def _prf_rng(secret_key: bytes, context: bytes) -> np.random.Generator:
    seed_bytes = hmac.new(secret_key, context, hashlib.sha256).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")
    return np.random.default_rng(seed_int)


def sample_klcc_challenge(
    secret_key: bytes,
    commitment_root: bytes,
    round_idx: int,
    client_id: str,
    num_segments: int,
    num_open: int,
    probe_pool: Sequence[float],
    num_probes: int,
    decoy_pool: Sequence[float],
    num_decoys: int,
) -> tuple[List[int], List[float], List[float]]:
    """[REVIEWER DEMO 4A] KLCC CHALLENGE SAMPLING (Eq. 12): Samples opened segments, probes, and decoys (NOTE: challenge sampling only, NO candidate repair)."""
    ctx = commitment_root + round_idx.to_bytes(8, "big") + client_id.encode("utf-8")
    rng = _prf_rng(secret_key, ctx)

    k_open = min(num_open, num_segments)
    seg_indices = sorted(rng.choice(num_segments, size=k_open, replace=False).tolist())

    # Always include shaft orders 1.0, 2.0 plus random race probes up to num_probes
    base_probes = [o for o in probe_pool if o in (1.0, 2.0)]
    other_probes = [o for o in probe_pool if o not in (1.0, 2.0)]
    extra_needed = max(0, min(num_probes - len(base_probes), len(other_probes)))
    chosen_other = rng.choice(other_probes, size=extra_needed, replace=False).tolist() if extra_needed > 0 else []
    selected_probes = base_probes + chosen_other

    k_dec = min(num_decoys, len(decoy_pool))
    selected_decoys = rng.choice(decoy_pool, size=k_dec, replace=False).tolist()
    return seg_indices, [float(x) for x in selected_probes], [float(x) for x in selected_decoys]


def sample_ikfa_challenge(
    secret_key: bytes,
    model_hash: bytes,
    round_idx: int,
    decoy_pool: Sequence[float],
    freq_range_hz: tuple[float, float] = (3500.0, 12000.0),
) -> tuple[float, float]:
    """Derive secret sham order nu' and resonance frequency f_res bound to submitted model (Eq. 15)."""
    ctx = model_hash + round_idx.to_bytes(8, "big")
    rng = _prf_rng(secret_key, ctx)
    sham_order = float(rng.choice(decoy_pool))
    f_res = float(rng.uniform(freq_range_hz[0], freq_range_hz[1]))
    return sham_order, f_res


# ---------------------------------------------------------------------------
# Attack Simulators (Table 2, Sections 6.4 - 6.6)
# ---------------------------------------------------------------------------

def fabricate_segments(
    r_v: np.ndarray,
    i_q: np.ndarray,
    attack_type: str,
    seed: int = 0,
    alt_i_q: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the four data-fabrication attacks of Table 5."""
    rng = np.random.default_rng(seed)
    if attack_type == "mismatched_pair":
        if alt_i_q is not None and len(alt_i_q) == len(i_q):
            return r_v.copy(), alt_i_q.copy()
        # Independent random current
        fake_q = rng.standard_normal(i_q.shape).astype(np.float32) * (i_q.std() + 1e-6)
        return r_v.copy(), fake_q

    if attack_type == "shifted_current":
        shift = int(rng.integers(250, 1200))
        return r_v.copy(), np.roll(i_q, shift=shift, axis=-1)

    if attack_type == "generative_vib":
        fake_r = rng.standard_normal(r_v.shape).astype(np.float32) * (r_v.std() + 1e-6)
        return fake_r, i_q.copy()

    if attack_type == "broadband_coherence":
        # Inject shared broadband multi-order sinusoids across both channels
        n_seg, ls = r_v.shape
        theta = np.linspace(0, 2.0 * np.pi * 50.0, ls, endpoint=False, dtype=np.float32)
        orders = np.arange(0.5, 7.5, 0.25, dtype=np.float32)
        sig = np.zeros_like(r_v)
        for o in orders:
            phase = rng.uniform(0, 2 * np.pi)
            sig += 0.35 * np.cos(o * theta + phase)
        return (r_v + sig * np.cos(20.0 * theta)).astype(np.float32), (i_q + 0.5 * sig).astype(np.float32)

    raise ValueError(f"Unknown fabrication attack: {attack_type}")


def flip_labels(labels: np.ndarray) -> np.ndarray:
    """Label-flipping attack: swap Outer Race (1) <-> Inner Race (2), Healthy (0) <-> Combined (3)."""
    mapping = np.array([3, 2, 1, 0], dtype=labels.dtype)
    return mapping[labels]
