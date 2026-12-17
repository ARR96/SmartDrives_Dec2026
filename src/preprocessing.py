"""Data preprocessing, bearing kinematics, ARX whitening, Clarke-Park transform,
angular resampling, and dataset loading/simulation for Paderborn, FEMTO, and IMS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np  # type: ignore
from scipy.io import loadmat  # type: ignore
import yaml  # type: ignore

logger = logging.getLogger(__name__)

FAULT_CLASSES = ("Healthy", "Outer Race", "Inner Race", "Combined Damage")


@dataclass(frozen=True)
class BearingGeometry:
    """Bearing and PMSM drive geometry (Section 3.1, Eq. 1)."""

    num_balls: int = 8              # Z
    ball_diameter_mm: float = 6.75  # D_b
    pitch_diameter_mm: float = 28.55  # D_p
    pole_pairs: int = 4             # p
    sampling_rate_hz: float = 64000.0
    order_tolerance: float = 0.02

    @property
    def nu_bpfo(self) -> float:
        return (self.num_balls / 2.0) * (1.0 - self.ball_diameter_mm / self.pitch_diameter_mm)

    @property
    def nu_bpfi(self) -> float:
        return (self.num_balls / 2.0) * (1.0 + self.ball_diameter_mm / self.pitch_diameter_mm)

    @property
    def nu_ftf(self) -> float:
        return 0.5 * (1.0 - self.ball_diameter_mm / self.pitch_diameter_mm)

    @property
    def nu_bsf(self) -> float:
        ratio = self.ball_diameter_mm / self.pitch_diameter_mm
        return (self.pitch_diameter_mm / (2.0 * self.ball_diameter_mm)) * (1.0 - ratio ** 2)

    def fault_orders(self) -> Dict[str, float]:
        return {
            "BPFO": self.nu_bpfo,
            "BPFI": self.nu_bpfi,
            "FTF": self.nu_ftf,
            "BSF": self.nu_bsf,
        }


def clarke_park_transform(
    i_a: np.ndarray,
    i_b: np.ndarray,
    theta_e: np.ndarray,
    pole_pairs: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert two phase currents to torque-producing current i_q and shaft angle (Eq. 3).

    Args:
        i_a: Phase A current [N].
        i_b: Phase B current [N].
        theta_e: Electrical angle in radians [N].
        pole_pairs: Number of motor pole pairs p.

    Returns:
        (i_q, theta_shaft) each of shape [N].
    """
    i_alpha = i_a
    i_beta = (i_a + 2.0 * i_b) / np.sqrt(3.0)
    i_q = -i_alpha * np.sin(theta_e) + i_beta * np.cos(theta_e)
    theta_shaft = theta_e / float(pole_pairs)
    return i_q.astype(np.float32), theta_shaft.astype(np.float32)


def estimate_electrical_angle_pll(
    i_a: np.ndarray,
    i_b: np.ndarray,
    fs: float,
    nominal_fe: float,
) -> np.ndarray:
    """Estimate electrical angle theta_e from phase currents via analytic-signal PLL."""
    i_alpha = i_a
    i_beta = (i_a + 2.0 * i_b) / np.sqrt(3.0)
    # Complex space vector i_alpha + j * i_beta rotates at electrical frequency
    space_vec = i_alpha + 1j * i_beta
    if np.allclose(np.abs(space_vec), 0.0):
        t = np.arange(len(i_a), dtype=np.float64) / fs
        return (2.0 * np.pi * nominal_fe * t).astype(np.float64)
    theta_e = np.unwrap(np.angle(space_vec))
    return theta_e.astype(np.float64)


class ARXWhitener:
    """Per-unit ARX whitening filter for housing vibration (Eq. 5)."""

    def __init__(self, pa: int = 12, pb: int = 4, reg: float = 1e-4):
        self.pa = pa
        self.pb = pb
        self.reg = reg
        self.a: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None

    def fit(self, y_v: np.ndarray, u: Optional[np.ndarray] = None) -> "ARXWhitener":
        """Identify ARX coefficients (a_l, b_l) by regularized least squares."""
        y_v = np.asarray(y_v, dtype=np.float64)
        n = len(y_v)
        max_lag = max(self.pa, self.pb)
        if n <= max_lag + 10:
            self.a = np.zeros(self.pa, dtype=np.float64)
            self.b = np.zeros(self.pb, dtype=np.float64)
            return self

        if u is None:
            u = np.zeros_like(y_v)
        else:
            u = np.asarray(u, dtype=np.float64)

        rows = n - max_lag
        cols = self.pa + self.pb
        X = np.zeros((rows, cols), dtype=np.float64)
        for l in range(1, self.pa + 1):
            X[:, l - 1] = y_v[max_lag - l : n - l]
        for l in range(1, self.pb + 1):
            X[:, self.pa + l - 1] = u[max_lag - l : n - l]
        target = y_v[max_lag:n]

        xtx = X.T @ X + self.reg * np.eye(cols, dtype=np.float64)
        theta = np.linalg.solve(xtx, X.T @ target)
        self.a = theta[: self.pa]
        self.b = theta[self.pa :]
        return self

    def transform(self, y_v: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute ARX residual r_v[n] = y_v[n] - sum a_l y_v[n-l] - sum b_l u[n-l]."""
        if self.a is None or self.b is None:
            raise RuntimeError("ARXWhitener must be fitted before calling transform().")
        y_v = np.asarray(y_v, dtype=np.float64)
        u = np.zeros_like(y_v) if u is None else np.asarray(u, dtype=np.float64)
        n = len(y_v)
        y_hat = np.zeros(n, dtype=np.float64)
        for l in range(1, self.pa + 1):
            y_hat[l:] += self.a[l - 1] * y_v[:-l]
        for l in range(1, self.pb + 1):
            y_hat[l:] += self.b[l - 1] * u[:-l]
        residual = y_v - y_hat
        return residual.astype(np.float32)

    def fit_transform(self, y_v: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        return self.fit(y_v, u).transform(y_v, u)


def angular_resample_segments(
    r_v: np.ndarray,
    i_q: np.ndarray,
    theta_shaft: np.ndarray,
    window_revolutions: int = 50,
    angular_samples: int = 4096,
    max_segments: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice signals into non-overlapping 50-revolution segments and resample at constant shaft angle.

    Args:
        r_v: Whitened vibration residual [N].
        i_q: Torque-producing current [N].
        theta_shaft: Monotonically increasing shaft angle in radians [N].
        window_revolutions: Revolutions per segment (default 50).
        angular_samples: Samples per segment L_s (default 4096).
        max_segments: Optional cap on number of segments returned.

    Returns:
        (r_v_seg [S, L_s], i_q_seg [S, L_s], theta_seg [S, L_s])
    """
    theta = np.asarray(theta_shaft, dtype=np.float64)
    theta = theta - theta[0]
    span_rad = 2.0 * np.pi * window_revolutions
    total_revs = theta[-1] / (2.0 * np.pi)
    num_segs = int(total_revs // window_revolutions)
    if max_segments is not None:
        num_segs = min(num_segs, max_segments)
    if num_segs <= 0:
        raise ValueError(
            f"Recording too short ({total_revs:.2f} revs) for {window_revolutions}-rev segments."
        )

    r_segs = np.zeros((num_segs, angular_samples), dtype=np.float32)
    q_segs = np.zeros((num_segs, angular_samples), dtype=np.float32)
    t_segs = np.zeros((num_segs, angular_samples), dtype=np.float32)

    for s in range(num_segs):
        t_start = s * span_rad
        t_end = (s + 1) * span_rad
        grid = np.linspace(t_start, t_end, angular_samples, endpoint=False)
        r_segs[s] = np.interp(grid, theta, r_v).astype(np.float32)
        q_segs[s] = np.interp(grid, theta, i_q).astype(np.float32)
        t_segs[s] = (grid - t_start).astype(np.float32)

    return r_segs, q_segs, t_segs


def normalize_segments(
    r_segs: np.ndarray,
    q_segs: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-mean unit-variance per-segment normalization for neural network inputs."""
    r_mean = r_segs.mean(axis=-1, keepdims=True)
    r_std = r_segs.std(axis=-1, keepdims=True) + eps
    q_mean = q_segs.mean(axis=-1, keepdims=True)
    q_std = q_segs.std(axis=-1, keepdims=True) + eps
    return ((r_segs - r_mean) / r_std).astype(np.float32), ((q_segs - q_mean) / q_std).astype(np.float32)


def _simulate_bearing_recording(
    rng: np.random.Generator,
    label: int,
    damage_type: str,
    rpm: float,
    duration_s: float,
    geom: BearingGeometry,
    f_res: float = 6800.0,
    severity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate physics-coupled vibration, phase currents, load torque, and shaft angle.

    Implements Eq. (1)-(3) and Eq. (14): shaft-order modulation in all bearings,
    kinematically timed impact resonance at BPFO/BPFI with ball-slip jitter,
    and 1/nu^2 torque-current coupling in i_q.
    """
    fs = geom.sampling_rate_hz
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples, dtype=np.float64) / fs
    f_r = rpm / 60.0
    theta_shaft = 2.0 * np.pi * f_r * t
    theta_e = geom.pole_pairs * theta_shaft

    # Load torque & healthy background
    u_torque = 0.7 + 0.05 * np.sin(theta_shaft) + 0.01 * rng.standard_normal(n_samples)
    y_v = 0.15 * rng.standard_normal(n_samples)
    # Shaft-order unbalance/misalignment present in every bearing (Section 6.2)
    shaft_mod = 0.28 * np.cos(theta_shaft + 0.2) + 0.18 * np.cos(2.0 * theta_shaft - 0.3)
    y_v += shaft_mod * np.sin(2.0 * np.pi * f_res * t) * 0.6

    # Torque-producing current baseline + shaft-order coupling
    i_q_base = 2.5 + 0.18 * np.cos(theta_shaft + 0.2) + 0.12 * np.cos(2.0 * theta_shaft - 0.3)
    i_q_base += 0.04 * rng.standard_normal(n_samples)

    # Add fault impacts according to class: 0=Healthy, 1=Outer, 2=Inner, 3=Combined
    active_orders: List[tuple[float, float]] = []
    if label == 1:
        active_orders.append((geom.nu_bpfo, 0.85 * severity))
    elif label == 2:
        active_orders.append((geom.nu_bpfi, 0.75 * severity))
    elif label == 3:
        active_orders.append((geom.nu_bpfo, 0.65 * severity))
        active_orders.append((geom.nu_bpfi, 0.60 * severity))

    if damage_type == "real":
        active_orders = [(nu, amp * 0.82) for nu, amp in active_orders]

    tau_r = 0.0025
    impulse_len = int(0.012 * fs)
    t_imp = np.arange(impulse_len, dtype=np.float64) / fs
    kernel = np.exp(-t_imp / tau_r) * np.sin(2.0 * np.pi * f_res * t_imp)

    for nu_c, amp in active_orders:
        # Kinematically timed impacts with ball-slip jitter (Eq. 14)
        mean_dt = 1.0 / (nu_c * f_r)
        t_curr = rng.uniform(0.0, mean_dt)
        imp_train = np.zeros(n_samples, dtype=np.float64)
        while t_curr < duration_s:
            idx = int(t_curr * fs)
            if 0 <= idx < n_samples:
                # Inner race experiences load-zone modulation at shaft frequency
                mod = 1.0 + 0.35 * np.cos(2.0 * np.pi * f_r * t_curr) if abs(nu_c - geom.nu_bpfi) < 0.2 else 1.0
                imp_train[idx] += amp * mod * (1.0 + 0.08 * rng.standard_normal())
            jitter = rng.normal(0.0, 0.015)
            t_curr += mean_dt * (1.0 + jitter)
        y_v += np.convolve(imp_train, kernel, mode="full")[:n_samples]

        # Coupled current modulation (scales as 1/nu^2, Section 3.1)
        kappa_c = 1.2 / (nu_c ** 2)
        i_q_base += amp * kappa_c * np.cos(nu_c * theta_shaft + rng.uniform(-0.1, 0.1))

    # Inverse Clarke-Park to phase currents (i_d = 0 for surface PMSM)
    i_alpha = -i_q_base * np.sin(theta_e)
    i_beta = i_q_base * np.cos(theta_e)
    i_a = i_alpha
    i_b = 0.5 * (np.sqrt(3.0) * i_beta - i_alpha)

    return (
        y_v.astype(np.float32),
        i_a.astype(np.float32),
        i_b.astype(np.float32),
        u_torque.astype(np.float32),
        theta_e.astype(np.float64),
    )


def _try_load_paderborn_mat(mat_path: Path) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Attempt to parse an official Paderborn .mat bearing recording."""
    try:
        mat = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        data_keys = [k for k in mat.keys() if not k.startswith("__")]
        if not data_keys:
            return None
        root = mat[data_keys[0]]
        y_channels = root.Y
        vib = None
        phase_a = None
        phase_b = None
        torque = None
        speed = None
        for ch in y_channels:
            name = str(getattr(ch, "Name", "")).lower()
            vals = np.asarray(ch.Data, dtype=np.float64)
            if "vibration" in name:
                vib = vals
            elif "phase_current_1" in name or "current_1" in name:
                phase_a = vals
            elif "phase_current_2" in name or "current_2" in name:
                phase_b = vals
            elif "torque" in name:
                torque = vals
            elif "speed" in name:
                speed = vals
        if vib is None or phase_a is None or phase_b is None:
            return None
        if torque is None:
            torque = np.zeros_like(vib)
        n = min(len(vib), len(phase_a), len(phase_b), len(torque))
        fs = 64000.0
        nominal_fe = 4.0 * (float(np.mean(speed)) / 60.0 if speed is not None else 25.0)
        theta_e = estimate_electrical_angle_pll(phase_a[:n], phase_b[:n], fs, nominal_fe)
        return (
            vib[:n].astype(np.float32),
            phase_a[:n].astype(np.float32),
            phase_b[:n].astype(np.float32),
            torque[:n].astype(np.float32),
            theta_e,
        )
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", mat_path, exc)
        return None


def build_paderborn_dataset(
    config: Dict,
    seed: int = 42,
    save_processed: bool = True,
    force_rebuild: bool = False,
) -> Dict[str, Dict]:
    """Load Paderborn bearing dataset from data/processed/paderborn, data/raw/paderborn, or simulate."""
    rng = np.random.default_rng(seed)
    geom = BearingGeometry(
        num_balls=config["physics"]["num_balls"],
        ball_diameter_mm=config["physics"]["ball_diameter_mm"],
        pitch_diameter_mm=config["physics"]["pitch_diameter_mm"],
        pole_pairs=config["physics"]["pole_pairs"],
        sampling_rate_hz=config["physics"]["sampling_rate_hz"],
    )
    prep_cfg = config["preprocessing"]
    raw_dir = Path(config["paths"]["raw_data"]) / "paderborn"
    proc_dir = Path(config["paths"]["processed_data"]) / "paderborn"
    if save_processed:
        proc_dir.mkdir(parents=True, exist_ok=True)

    # 32 Paderborn bearings: 6 healthy, 12 artificial (incl. KA01, KI01), 14 real (OR/IR/Combined)
    bearing_specs = (
        [(f"K00{i}", 0, "healthy") for i in range(1, 7)]
        + [("KA01", 1, "artificial"), ("KI01", 2, "artificial")]
        + [(f"KA0{i}", 1, "artificial") for i in range(3, 8)]
        + [(f"KI0{i}", 2, "artificial") for i in range(3, 8)]
        + [(f"KA{i}", 1, "real") for i in range(15, 20)]
        + [(f"KI{i}", 2, "real") for i in range(14, 19)]
        + [(f"KB{i}", 3, "real") for i in range(23, 27)]
    )

    # Fast path: load pre-processed .npz files if all 32 bearings exist
    if not force_rebuild and proc_dir.exists():
        cached_paths = [proc_dir / f"{b_name}.npz" for b_name, _, _ in bearing_specs]
        if all(p.exists() for p in cached_paths):
            dataset_cached: Dict[str, Dict] = {}
            for (b_name, label, dmg_type), p in zip(bearing_specs, cached_paths):
                z = np.load(p, allow_pickle=False)
                r_all = z["r_v"].astype(np.float32)
                q_all = z["i_q"].astype(np.float32)
                th_all = z["theta"].astype(np.float32)
                rpm_all = z["rpm"].astype(np.float32) if "rpm" in z else np.full(len(r_all), 1500.0, dtype=np.float32)
                dataset_cached[b_name] = {
                    "bearing_id": b_name,
                    "label": int(z["label"]) if "label" in z else label,
                    "damage_type": str(z["damage_type"]) if "damage_type" in z else dmg_type,
                    "r_v": r_all,
                    "i_q": q_all,
                    "theta": th_all,
                    "rpm": rpm_all,
                }
            logger.info("Loaded %d Paderborn bearings from %s.", len(dataset_cached), proc_dir)
            return dataset_cached

    dataset: Dict[str, Dict] = {}
    whitener = ARXWhitener(pa=prep_cfg["arx_order_y"], pb=prep_cfg["arx_order_u"])

    for b_idx, (b_name, label, dmg_type) in enumerate(bearing_specs):
        # Check if raw .mat files exist
        mat_files = sorted((raw_dir / b_name).glob("*.mat")) if (raw_dir / b_name).exists() else []
        r_list, q_list, t_list, rpm_list = [], [], [], []

        if mat_files:
            for mf in mat_files[:4]:
                parsed = _try_load_paderborn_mat(mf)
                if parsed is None:
                    continue
                y_v, i_a, i_b, u_t, theta_e = parsed
                r_v = whitener.fit_transform(y_v, u_t)
                i_q, theta_s = clarke_park_transform(i_a, i_b, theta_e, geom.pole_pairs)
                r_s, q_s, th_s = angular_resample_segments(
                    r_v, i_q, theta_s,
                    window_revolutions=prep_cfg["window_revolutions"],
                    angular_samples=prep_cfg["angular_samples"],
                    max_segments=40,
                )
                r_list.append(r_s)
                q_list.append(q_s)
                t_list.append(th_s)
                rpm_list.append(np.full(len(r_s), 1500.0, dtype=np.float32))

        if not r_list:
            # Physics-coupled simulation matching Paderborn operating settings (1500 & 900 rpm)
            f_res = float(rng.uniform(4200.0, 11500.0))
            severity = float(rng.uniform(0.75, 1.25))
            # 2 settings at 1500 rpm (40 segs = 82s) and 1 at 900 rpm (20 segs = 68s) -> 100 segs/bearing
            for rpm, n_segs, dur_s in [(1500.0, 40, 82.0), (900.0, 20, 68.0)]:
                y_v, i_a, i_b, u_t, theta_e = _simulate_bearing_recording(
                    rng, label, dmg_type, rpm, dur_s, geom, f_res=f_res, severity=severity
                )
                r_v = whitener.fit_transform(y_v, u_t)
                i_q, theta_s = clarke_park_transform(i_a, i_b, theta_e, geom.pole_pairs)
                r_s, q_s, th_s = angular_resample_segments(
                    r_v, i_q, theta_s,
                    window_revolutions=prep_cfg["window_revolutions"],
                    angular_samples=prep_cfg["angular_samples"],
                    max_segments=n_segs,
                )
                r_list.append(r_s)
                q_list.append(q_s)
                t_list.append(th_s)
                rpm_list.append(np.full(len(r_s), rpm, dtype=np.float32))

        r_all = np.concatenate(r_list, axis=0)
        q_all = np.concatenate(q_list, axis=0)
        th_all = np.concatenate(t_list, axis=0)
        rpm_all = np.concatenate(rpm_list, axis=0)

        entry = {
            "bearing_id": b_name,
            "label": label,
            "damage_type": dmg_type,
            "r_v": r_all,
            "i_q": q_all,
            "theta": th_all,
            "rpm": rpm_all,
        }
        dataset[b_name] = entry
        if save_processed:
            np.savez_compressed(
                proc_dir / f"{b_name}.npz",
                r_v=r_all,
                i_q=q_all,
                theta=th_all,
                rpm=rpm_all,
                label=np.array(label, dtype=np.int64),
                damage_type=np.array(dmg_type),
            )

    logger.info("Prepared %d Paderborn bearings (processed saved=%s).", len(dataset), save_processed)
    return dataset


def get_paderborn_fold_splits(
    dataset: Dict[str, Dict],
    fold: int = 0,
    num_folds: int = 5,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split the 30 non-reserved Paderborn bearings into fold roles (Section 6.1).

    In each fold: 6 test bearings, 5 calibration, 2 healthy server bearings, 17 training clients.
    KA01 and KI01 are reserved for impulse-generator validation.
    """
    all_bearings = [k for k in sorted(dataset.keys()) if k not in ("KA01", "KI01")]
    rng = np.random.default_rng(seed)
    # Stratified shuffle by label
    by_label: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    for b in all_bearings:
        by_label[dataset[b]["label"]].append(b)
    for lbl in by_label:
        rng.shuffle(by_label[lbl])

    ordered: List[str] = []
    max_len = max(len(v) for v in by_label.values())
    for idx in range(max_len):
        for lbl in (0, 1, 2, 3):
            if idx < len(by_label[lbl]):
                ordered.append(by_label[lbl][idx])

    fold_size = len(ordered) // num_folds  # 30 // 5 = 6
    test_start = (fold % num_folds) * fold_size
    test_bearings = ordered[test_start : test_start + fold_size]
    remaining = [b for b in ordered if b not in test_bearings]

    healthy_rem = [b for b in remaining if dataset[b]["label"] == 0]
    server_bearings = healthy_rem[:2]
    non_server = [b for b in remaining if b not in server_bearings]
    calib_bearings = non_server[:5]
    train_clients = non_server[5:]  # 17 training clients

    return {
        "reserved": ["KA01", "KI01"],
        "test": test_bearings,
        "server": server_bearings,
        "calibration": calib_bearings,
        "train": train_clients,
    }


def simulate_run_to_failure_trajectories(
    dataset_name: str = "IMS",
    seed: int = 42,
) -> Dict[str, Dict]:
    """Load or simulate FEMTO (17 trajectories) or IMS (12 trajectories) for HIDS (Section 6.1).

    Includes irreversible Gamma damage growth, spall healing spans, and known restart offsets.
    """
    rng = np.random.default_rng(seed + (101 if dataset_name == "FEMTO" else 202))
    trajectories: Dict[str, Dict] = {}

    if dataset_name.upper() == "FEMTO":
        specs = [(f"Bearing1_{i}", i <= 2) for i in range(1, 8)] + [
            (f"Bearing2_{i}", i <= 2) for i in range(1, 8)
        ] + [(f"Bearing3_{i}", True) for i in range(1, 4)]
        n_records = 180
        dt_hours = 7.79 / n_records
        restarts = []
    else:
        # IMS: 12 clients (4 failing + 8 healthy), with restarts in Set 1 & Set 3
        specs = [
            ("Set2_B1_OR", True),
            ("Set3_B3_OR", True),
            ("Set1_B3_IR", True),
            ("Set1_B4_Roller", True),
        ] + [(f"Healthy_{i}", False) for i in range(1, 9)]
        n_records = 260
        dt_hours = 1.0 / 6.0  # 10-min intervals -> 6 records/hour, 144 records = 24h
        restarts = [95, 185]

    for name, failing in specs:
        d = np.zeros(n_records, dtype=np.float64)
        h = np.zeros(n_records, dtype=np.float64)
        hi = np.zeros(n_records, dtype=np.float64)
        healing_mask = np.zeros(n_records, dtype=bool)
        restart_offsets = np.zeros(n_records, dtype=np.float64)

        d_star = 0.50
        for t in range(1, n_records):
            if failing:
                rate = 0.015 if t < n_records * 0.45 else 0.045
                delta = rng.gamma(shape=rate * 4.0, scale=0.25)
            else:
                delta = rng.gamma(shape=0.01, scale=0.1)
            d[t] = d[t - 1] + delta

            # Healing span in failing bearings (spall edge smoothing, Section 4.6)
            if failing and int(n_records * 0.55) <= t <= int(n_records * 0.72):
                healing_mask[t] = True
                h[t] = 0.92 * h[t - 1] - 0.035 + rng.normal(0.0, 0.04)
            elif d[t] >= d_star:
                h[t] = 0.92 * h[t - 1] + rng.normal(0.0, 0.08)

            if t in restarts:
                restart_offsets[t:] += 0.25

            hi[t] = 0.25 + d[t] + h[t] + restart_offsets[t] + rng.normal(0.0, 0.10)

        trajectories[name] = {
            "name": name,
            "failing": failing,
            "hi": hi.astype(np.float32),
            "damage_true": d.astype(np.float32),
            "healing_mask": healing_mask,
            "restarts": restarts,
            "dt_hours": dt_hours,
        }
    return trajectories


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
