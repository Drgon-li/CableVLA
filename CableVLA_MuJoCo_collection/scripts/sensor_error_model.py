"""Seeded transducer model for resistive tactile arrays, including drift, hysteresis, noise and quantization."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


_EPS = 1.0e-12


# ── Config dataclass ──────────────────────────────────────────────────────────

@dataclass
class SensorErrorConfig:
    # ── Global ────────────────────────────────────────────────────────────────
    enabled: bool = True
    mode: str = "normal"              # normal | component
    scalar_source: str = "normal"     # normal (=fz) | magnitude (=|f|)
    full_scale: float = 50.0          # FS in force units (N)
    full_scale_by_sensor: dict[str, float] = field(default_factory=dict)
    carry_state_across_phases: bool = False

    # ── Per-operator enable switches ─────────────────────────────────────────
    enable_bandwidth: bool = True
    enable_nonlinearity: bool = True
    enable_hysteresis: bool = True
    enable_creep: bool = True
    enable_consistency: bool = True
    enable_crosstalk: bool = True
    enable_drift: bool = True
    enable_repeatability: bool = True
    enable_range: bool = True
    enable_noise: bool = True
    enable_quantization: bool = True

    # ── S0 response bandwidth ─────────────────────────────────────────────────
    bandwidth_tau: float = 0.010              # s
    bandwidth_tau_load: float = 0.0           # 0 -> use bandwidth_tau
    bandwidth_tau_unload: float = 0.0         # 0 -> use bandwidth_tau

    # ── S1 force->resistance nonlinearity ─────────────────────────────────────
    nl_model: str = "power"                   # power | saturating | poly | lut
    nl_gamma: float = 0.8
    nl_sat_a: float = 1.0
    nl_poly_coeffs: list[float] = field(default_factory=lambda: [0.0, 1.0])  # c0 + c1 u + ...
    nl_lut: list[list[float]] = field(default_factory=list)                  # [[u_in, v_out], ...]

    # ── S2 hysteresis (Prandtl-Ishlinskii) ────────────────────────────────────
    n_play: int = 5
    hysteresis_width_fs: float = 0.04         # 4% FS = 2.0 N @ 50 N
    hysteresis_mix: float = 1.0               # 0 -> identity, 1 -> full PI
    weight_profile: str = "decaying"          # uniform | decaying | custom
    weight_custom: list[float] = field(default_factory=list)

    # ── S3 creep (generalized viscoelastic / Prony) ───────────────────────────
    creep_modes: list[list[float]] = field(default_factory=lambda: [[0.03, 1.0], [0.02, 10.0]])
    creep_tau_recover_scale: float = 2.0

    # ── S4 device consistency ─────────────────────────────────────────────────
    gain_std: float = 0.05
    gain_clip: list[float] = field(default_factory=lambda: [0.5, 1.5])
    offset_std_fs: float = 0.004              # 0.20 N per-taxel offset @ 50 N
    dead_taxel_frac: float = 0.0
    dead_taxel_value: str = "zero"            # zero | saturate
    bad_row_frac: float = 0.0
    bad_col_frac: float = 0.0

    # ── S5 crosstalk (sneak-path residual) ────────────────────────────────────
    crosstalk_model: str = "rowcol"           # rowcol | neighbor
    crosstalk_row_coeff: float = 0.02         # total coupling (mean-based)
    crosstalk_col_coeff: float = 0.02
    crosstalk_neighbor_coeff: float = 0.02

    # ── S6 baseline drift (OU) ────────────────────────────────────────────────
    drift_std_fs: float = 0.003               # 0.15 N baseline drift @ 50 N
    drift_tau: float = 30.0                   # s
    drift_mode: str = "sensor"                # sensor | taxel | rowcol

    # ── S7 repeatability (run-level) ──────────────────────────────────────────
    repeatability_std: float = 0.01
    repeatability_offset_fs: float = 0.0
    repeatability_scope: str = "sensor"       # global | sensor

    # ── S8 range ──────────────────────────────────────────────────────────────
    deadzone_fs: float = 0.001                # activation threshold ~0.05 N (~5 gf) @ 50 N

    # ── S9 readout noise ──────────────────────────────────────────────────────
    noise_std_fs: float = 0.003               # 0.15 N readout RMS (0.3% FS) @ 50 N
    noise_floor_fs: float = 0.0
    noise_signal_sqrt_fs: float = 0.0

    # ── S10 ADC quantization ──────────────────────────────────────────────────
    adc_bits: int = 12

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SensorErrorConfig":
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, s: str) -> "SensorErrorConfig":
        return cls.from_dict(json.loads(s))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Per-sensor state ──────────────────────────────────────────────────────────

class _SensorState:
    """Holds geometry, static calibration and dynamic state for one sensor."""

    def __init__(self, name: str, rows: int, cols: int, n_channels: int, fs: float) -> None:
        self.name = name
        self.rows = int(rows)
        self.cols = int(cols)
        self.n = self.rows * self.cols
        self.k = int(n_channels)               # 1 (normal) or 3 (component)
        self.fs = float(fs)

        # taxel idx = col*rows + row  (matches tactile_sensor._build_sensor_grid)
        idx = np.arange(self.n)
        self.row_of = idx % self.rows          # (N,)
        self.col_of = idx // self.rows         # (N,)

        # static calibration (resampled on reset(resample_static=True))
        self.gain: np.ndarray | None = None        # (N, 1)
        self.offset: np.ndarray | None = None       # (N, K)
        self.dead_mask: np.ndarray | None = None    # (N,) bool
        self.rep_gain: float = 1.0
        self.rep_offset: float = 0.0

        # dynamic state (cleared on every reset)
        self.bw_y: np.ndarray | None = None         # (N, K)
        self.pi_z: np.ndarray | None = None         # (n_play, N, K)
        self.creep_c: np.ndarray | None = None      # (n_modes, N, K)
        self.drift_d: np.ndarray | None = None      # (N, 1)

    def clear_dynamic(self) -> None:
        self.bw_y = None
        self.pi_z = None
        self.creep_c = None
        self.drift_d = None


# ── Core model ────────────────────────────────────────────────────────────────

class TactileErrorModel:
    def __init__(
        self,
        sensor_specs: list[tuple[str, int, int]],
        cfg: SensorErrorConfig,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        self.k = 3 if cfg.mode == "component" else 1
        if cfg.mode not in {"normal", "component"}:
            raise ValueError(f"mode must be normal|component, got {cfg.mode!r}")
        if cfg.scalar_source not in {"normal", "magnitude"}:
            raise ValueError(f"scalar_source must be normal|magnitude, got {cfg.scalar_source!r}")

        self.states: list[_SensorState] = []
        self._by_name: dict[str, _SensorState] = {}
        for name, rows, cols in sensor_specs:
            fs = float(cfg.full_scale_by_sensor.get(name, cfg.full_scale))
            st = _SensorState(name, rows, cols, self.k, fs)
            self.states.append(st)
            self._by_name[name] = st

        # PI play-operator weights (shared across sensors)
        self._pi_weights = self._build_pi_weights()
        # global repeatability draw (used when scope == 'global')
        self._global_rep_gain = 1.0
        self._global_rep_offset = 0.0
        # per-channel range bounds & quantization lsb scale
        self._chan_lower, self._chan_upper, self._lsb_span = self._build_channel_bounds()

        self.reset(resample_static=True)

    # ── construction helpers ─────────────────────────────────────────────────
    def _build_pi_weights(self) -> np.ndarray:
        n = max(1, int(self.cfg.n_play))
        prof = self.cfg.weight_profile
        if prof == "custom" and self.cfg.weight_custom:
            w = np.asarray(self.cfg.weight_custom, dtype=np.float64)
            if w.size != n:
                raise ValueError(f"weight_custom length {w.size} != n_play {n}")
        elif prof == "uniform":
            w = np.ones(n, dtype=np.float64)
        else:  # decaying
            w = 1.0 / (np.arange(1, n + 1, dtype=np.float64))
        total = float(np.sum(w))
        return w / total if total > _EPS else np.full(n, 1.0 / n)

    def _build_channel_bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-channel [lower, upper] in FS units and the LSB span multiplier.

        normal mode (K=1): single channel is unipolar [0, 1].
        component mode (K=3): channels 0,1 (shear) bipolar [-1, 1]; channel 2
        (normal) unipolar [0, 1]. Bipolar channels quantize with span 2.
        """
        if self.k == 1:
            return np.array([0.0]), np.array([1.0]), np.array([1.0])
        lower = np.array([-1.0, -1.0, 0.0])
        upper = np.array([1.0, 1.0, 1.0])
        span = np.array([2.0, 2.0, 1.0])
        return lower, upper, span

    # ── reset ────────────────────────────────────────────────────────────────
    def reset(self, resample_static: bool = False) -> None:
        """Clear dynamic state; optionally resample static calibration (S4/S7)."""
        for st in self.states:
            st.clear_dynamic()
        if resample_static:
            self._resample_static()

    def _resample_static(self) -> None:
        cfg = self.cfg
        rng = self.rng
        if cfg.repeatability_scope == "global":
            self._global_rep_gain = float(rng.normal(1.0, cfg.repeatability_std))
            self._global_rep_offset = float(rng.normal(0.0, cfg.repeatability_offset_fs))
        for st in self.states:
            n = st.n
            # S4 per-taxel gain (shared across channels) + offset (per channel)
            g = rng.normal(1.0, cfg.gain_std, size=n)
            g = np.clip(g, cfg.gain_clip[0], cfg.gain_clip[1])
            st.gain = g.reshape(n, 1)
            st.offset = rng.normal(0.0, cfg.offset_std_fs * st.fs, size=(n, st.k))

            # S4 dead taxels + bad rows/cols (stuck) -> dead_mask
            dead = np.zeros(n, dtype=bool)
            n_dead = int(round(cfg.dead_taxel_frac * n))
            if n_dead > 0:
                dead[rng.choice(n, size=n_dead, replace=False)] = True
            n_bad_row = int(round(cfg.bad_row_frac * st.rows))
            if n_bad_row > 0:
                bad_rows = rng.choice(st.rows, size=n_bad_row, replace=False)
                dead |= np.isin(st.row_of, bad_rows)
            n_bad_col = int(round(cfg.bad_col_frac * st.cols))
            if n_bad_col > 0:
                bad_cols = rng.choice(st.cols, size=n_bad_col, replace=False)
                dead |= np.isin(st.col_of, bad_cols)
            st.dead_mask = dead

            # S7 repeatability (per-sensor or shared global)
            if cfg.repeatability_scope == "global":
                st.rep_gain = self._global_rep_gain
                st.rep_offset = self._global_rep_offset
            else:
                st.rep_gain = float(rng.normal(1.0, cfg.repeatability_std))
                st.rep_offset = float(rng.normal(0.0, cfg.repeatability_offset_fs * st.fs))

    # ── public: inline per-frame ─────────────────────────────────────────────
    def apply_frame(self, force_vectors: list[np.ndarray], dt: float) -> list[np.ndarray]:
        """Apply the error chain to one frame.

        force_vectors: list aligned to sensor_specs order, each (N, 3) clean force.
        Returns a list of (N, 3) noisy force vectors (clean is never mutated).
        """
        if not self.cfg.enabled:
            return [np.asarray(v, dtype=np.float64).copy() for v in force_vectors]
        out: list[np.ndarray] = []
        for st, vec in zip(self.states, force_vectors, strict=True):
            out.append(self._process_frame(st, np.asarray(vec, dtype=np.float64), float(dt)))
        return out

    # ── public: offline whole series ─────────────────────────────────────────
    def apply_series(
        self,
        arrays_by_sensor: dict[str, np.ndarray],
        timestamps: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Apply the chain to full (T, N, 3) time series, one entry per sensor.

        Sensors are independent (crosstalk is intra-array), so each is processed
        across its whole series. dt is derived from timestamps (first frame uses
        the second interval as fallback).
        """
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        dts = self._timestamps_to_dt(ts)
        if not self.cfg.enabled:
            return {k: np.asarray(v, dtype=np.float64).copy() for k, v in arrays_by_sensor.items()}
        if not self.cfg.carry_state_across_phases:
            self.reset(resample_static=False)

        result: dict[str, np.ndarray] = {}
        for name, arr in arrays_by_sensor.items():
            st = self._by_name.get(name)
            if st is None:
                result[name] = np.asarray(arr, dtype=np.float64).copy()
                continue
            a = np.asarray(arr, dtype=np.float64)
            T = a.shape[0]
            noisy = np.empty_like(a)
            for t in range(T):
                noisy[t] = self._process_frame(st, a[t], float(dts[t] if t < dts.size else dts[-1]))
            result[name] = noisy
        return result

    @staticmethod
    def _timestamps_to_dt(ts: np.ndarray) -> np.ndarray:
        if ts.size <= 1:
            return np.array([1.0e-3])
        d = np.diff(ts)
        d = np.concatenate([[d[0]], d])           # first frame uses 2nd interval
        d[d <= 0.0] = float(np.median(d[d > 0.0])) if np.any(d > 0.0) else 1.0e-3
        return d

    # ── per-frame chain ──────────────────────────────────────────────────────
    def _process_frame(self, st: _SensorState, vec: np.ndarray, dt: float) -> np.ndarray:
        """vec: (N, 3) clean. Returns (N, 3) noisy."""
        cfg = self.cfg
        fs = st.fs
        n = st.n

        # ── reduce to chain input x of shape (N, K) ──────────────────────────
        if self.k == 1:
            if cfg.scalar_source == "magnitude":
                s_raw = np.linalg.norm(vec, axis=1)            # (N,) >= 0
            else:
                s_raw = vec[:, 2].copy()                        # fz
            s_in = np.maximum(s_raw, 0.0)                       # clamp negatives pre-chain
            x = s_in.reshape(n, 1)
        else:
            x = vec.copy()                                      # (N, 3) component-wise

        # ── S0 bandwidth (first-order LPF) ───────────────────────────────────
        if cfg.enable_bandwidth:
            x = self._op_bandwidth(st, x, dt)

        # ── S1 nonlinearity ──────────────────────────────────────────────────
        if cfg.enable_nonlinearity:
            x = self._op_nonlinearity(x, fs)

        # ── S2 hysteresis (Prandtl-Ishlinskii) ───────────────────────────────
        if cfg.enable_hysteresis:
            x = self._op_hysteresis(st, x, fs)

        # ── S3 creep (Prony) ─────────────────────────────────────────────────
        if cfg.enable_creep:
            x = self._op_creep(st, x, dt)

        # ── S4 device consistency ────────────────────────────────────────────
        if cfg.enable_consistency:
            x = self._op_consistency(st, x, fs)

        # ── S5 crosstalk (array-level) ───────────────────────────────────────
        if cfg.enable_crosstalk:
            x = self._op_crosstalk(st, x)

        # ── S6 baseline drift (OU) ───────────────────────────────────────────
        if cfg.enable_drift:
            x = self._op_drift(st, x, dt, fs)

        # ── S7 repeatability ─────────────────────────────────────────────────
        if cfg.enable_repeatability:
            x = st.rep_gain * x + st.rep_offset

        # ── S8 range (deadzone + saturation) ─────────────────────────────────
        if cfg.enable_range:
            x = self._op_range(x, fs)

        # ── S9 readout noise ─────────────────────────────────────────────────
        if cfg.enable_noise:
            x = self._op_noise(x, fs)

        # ── S10 quantization (ADC, last) ─────────────────────────────────────
        if cfg.enable_quantization:
            x = self._op_quantize(x, fs)

        # ── reconstruct (N, 3) ───────────────────────────────────────────────
        if self.k == 3:
            return x
        return self._reconstruct_normal(vec, s_in, x.reshape(n), fs)

    # ── operators ────────────────────────────────────────────────────────────
    def _op_bandwidth(self, st: _SensorState, x: np.ndarray, dt: float) -> np.ndarray:
        cfg = self.cfg
        if st.bw_y is None:
            st.bw_y = x.copy()                                  # init = first frame
            return x
        y_prev = st.bw_y
        tau_l = cfg.bandwidth_tau_load or cfg.bandwidth_tau
        tau_u = cfg.bandwidth_tau_unload or cfg.bandwidth_tau
        if tau_l == tau_u:
            alpha = 1.0 - np.exp(-dt / max(tau_l, _EPS))
        else:
            loading = x >= y_prev
            tau = np.where(loading, tau_l, tau_u)
            alpha = 1.0 - np.exp(-dt / np.maximum(tau, _EPS))
        y = y_prev + alpha * (x - y_prev)
        st.bw_y = y
        return y

    def _op_nonlinearity(self, x: np.ndarray, fs: float) -> np.ndarray:
        cfg = self.cfg
        sign = np.sign(x)
        u = np.abs(x) / max(fs, _EPS)
        if cfg.nl_model == "power":
            v = np.power(np.maximum(u, 0.0), cfg.nl_gamma)
        elif cfg.nl_model == "saturating":
            v = u / (1.0 + cfg.nl_sat_a * u)
        elif cfg.nl_model == "poly":
            c = np.asarray(cfg.nl_poly_coeffs, dtype=np.float64)
            v = np.polynomial.polynomial.polyval(u, c)
        elif cfg.nl_model == "lut":
            lut = np.asarray(cfg.nl_lut, dtype=np.float64)
            if lut.ndim != 2 or lut.shape[1] != 2 or lut.shape[0] < 2:
                raise ValueError("nl_lut must be [[u_in, v_out], ...] with >=2 rows")
            order = np.argsort(lut[:, 0])
            v = np.interp(u, lut[order, 0], lut[order, 1])
        else:
            raise ValueError(f"nl_model must be power|saturating|poly|lut, got {cfg.nl_model!r}")
        return sign * v * fs

    def _op_hysteresis(self, st: _SensorState, x: np.ndarray, fs: float) -> np.ndarray:
        cfg = self.cfg
        n_play = max(1, int(cfg.n_play))
        r_max = cfg.hysteresis_width_fs * fs
        j = np.arange(1, n_play + 1, dtype=np.float64)
        r = (j / n_play) * r_max                               # (n_play,)
        if st.pi_z is None:
            st.pi_z = np.repeat(x[None, ...], n_play, axis=0)  # (n_play, N, K)
        z = st.pi_z
        r_b = r.reshape(n_play, 1, 1)
        z = np.maximum(x[None, ...] - r_b, np.minimum(x[None, ...] + r_b, z))
        st.pi_z = z
        w = self._pi_weights.reshape(n_play, 1, 1)
        pi = np.sum(w * z, axis=0)                              # (N, K)
        return (1.0 - cfg.hysteresis_mix) * x + cfg.hysteresis_mix * pi

    def _op_creep(self, st: _SensorState, x: np.ndarray, dt: float) -> np.ndarray:
        cfg = self.cfg
        modes = np.asarray(cfg.creep_modes, dtype=np.float64).reshape(-1, 2)
        m = modes.shape[0]
        if m == 0:
            return x
        if st.creep_c is None:
            st.creep_c = np.zeros((m, st.n, st.k), dtype=np.float64)
        c = st.creep_c
        A = modes[:, 0].reshape(m, 1, 1)
        tau = modes[:, 1].reshape(m, 1, 1)
        tau_rec = tau * cfg.creep_tau_recover_scale
        target = A * x[None, ...]                              # (m, N, K)
        # use recovery tau where relaxing toward a smaller magnitude target
        loading = np.abs(target) >= np.abs(c)
        tau_eff = np.where(loading, tau, tau_rec)
        alpha = 1.0 - np.exp(-dt / np.maximum(tau_eff, _EPS))
        c = c + alpha * (target - c)
        st.creep_c = c
        return x + np.sum(c, axis=0)

    def _op_consistency(self, st: _SensorState, x: np.ndarray, fs: float) -> np.ndarray:
        out = st.gain * x + st.offset
        if st.dead_mask is not None and np.any(st.dead_mask):
            fill = fs if self.cfg.dead_taxel_value == "saturate" else 0.0
            out[st.dead_mask, :] = fill
        return out

    def _op_crosstalk(self, st: _SensorState, x: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if cfg.crosstalk_model == "neighbor":
            return self._crosstalk_neighbor(st, x, cfg.crosstalk_neighbor_coeff)
        # rowcol: mean of *other* taxels in the same row / column (total coupling)
        out = x.copy()
        R, C = st.rows, st.cols
        for ch in range(st.k):
            col = x[:, ch]
            row_sum = np.bincount(st.row_of, weights=col, minlength=R)      # per row
            col_sum = np.bincount(st.col_of, weights=col, minlength=C)      # per col
            row_other = (row_sum[st.row_of] - col) / max(C - 1, 1)
            col_other = (col_sum[st.col_of] - col) / max(R - 1, 1)
            out[:, ch] = col + cfg.crosstalk_row_coeff * row_other + cfg.crosstalk_col_coeff * col_other
        return out

    def _crosstalk_neighbor(self, st: _SensorState, x: np.ndarray, k_nn: float) -> np.ndarray:
        R, C = st.rows, st.cols
        out = x.copy()
        for ch in range(st.k):
            grid = np.zeros((R, C), dtype=np.float64)
            grid[st.row_of, st.col_of] = x[:, ch]
            acc = np.zeros_like(grid)
            cnt = np.zeros_like(grid)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                shifted = np.roll(grid, (dr, dc), axis=(0, 1))
                valid = np.ones((R, C), dtype=bool)
                if dr == 1:   valid[0, :] = False
                if dr == -1:  valid[-1, :] = False
                if dc == 1:   valid[:, 0] = False
                if dc == -1:  valid[:, -1] = False
                acc += np.where(valid, shifted, 0.0)
                cnt += valid
            nb_mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
            res = grid + k_nn * nb_mean
            out[:, ch] = res[st.row_of, st.col_of]
        return out

    def _op_drift(self, st: _SensorState, x: np.ndarray, dt: float, fs: float) -> np.ndarray:
        cfg = self.cfg
        sigma = cfg.drift_std_fs * fs
        tau = max(cfg.drift_tau, _EPS)
        decay = np.exp(-dt / tau)
        innov = sigma * np.sqrt(max(1.0 - decay * decay, 0.0))
        if st.drift_d is None:
            st.drift_d = self._init_drift(st)
        d = st.drift_d
        if cfg.drift_mode == "taxel":
            d = decay * d + self.rng.normal(0.0, innov, size=(st.n, 1))
        elif cfg.drift_mode == "rowcol":
            # one drift per row + per col, expanded to taxels
            dr = decay * d[: st.rows] + self.rng.normal(0.0, innov, size=(st.rows, 1))
            dc = decay * d[st.rows : st.rows + st.cols] + self.rng.normal(0.0, innov, size=(st.cols, 1))
            d = np.concatenate([dr, dc], axis=0)
            st.drift_d = d
            expanded = (dr[st.row_of, 0] + dc[st.col_of, 0]).reshape(st.n, 1)
            return x + expanded
        else:  # sensor scalar
            d = decay * d + self.rng.normal(0.0, innov, size=(1, 1))
        st.drift_d = d
        return x + d

    def _init_drift(self, st: _SensorState) -> np.ndarray:
        mode = self.cfg.drift_mode
        if mode == "taxel":
            return np.zeros((st.n, 1))
        if mode == "rowcol":
            return np.zeros((st.rows + st.cols, 1))
        return np.zeros((1, 1))

    def _op_range(self, x: np.ndarray, fs: float) -> np.ndarray:
        cfg = self.cfg
        dz = cfg.deadzone_fs * fs
        out = np.where(np.abs(x) < dz, 0.0, x)
        lower = self._chan_lower * fs
        upper = self._chan_upper * fs
        return np.clip(out, lower, upper)

    def _op_noise(self, x: np.ndarray, fs: float) -> np.ndarray:
        cfg = self.cfg
        std = np.sqrt(
            (cfg.noise_std_fs * fs) ** 2
            + (cfg.noise_floor_fs * fs) ** 2
            + (cfg.noise_signal_sqrt_fs * fs) * np.abs(x)
        )
        return x + self.rng.normal(0.0, 1.0, size=x.shape) * std

    def _op_quantize(self, x: np.ndarray, fs: float) -> np.ndarray:
        cfg = self.cfg
        levels = max(2 ** int(cfg.adc_bits) - 1, 1)
        lsb = (self._lsb_span * fs) / levels                  # (K,)
        lsb = np.maximum(lsb, _EPS)
        q = np.round(x / lsb) * lsb
        lower = self._chan_lower * fs
        upper = self._chan_upper * fs
        return np.clip(q, lower, upper)

    def _reconstruct_normal(self, vec: np.ndarray, s_in: np.ndarray, q: np.ndarray, fs: float) -> np.ndarray:
        """normal mode: normal channel = q; tangential channels keep the clean
        direction via the per-taxel gain q/s. Inactive taxels -> pure normal
        [0,0,q]. When range is enabled the tangential channels saturate at the
        sensor full scale +-FS (genuine quantity-range behaviour, same as S8),
        which is what a real saturating sensor would read out."""
        out = np.zeros_like(vec)
        active = s_in > _EPS
        out[:, 2] = q                                          # processed normal reading
        ratio = np.zeros_like(s_in)
        ratio[active] = q[active] / s_in[active]
        out[:, 0] = vec[:, 0] * ratio
        out[:, 1] = vec[:, 1] * ratio
        if self.cfg.enable_range:
            np.clip(out[:, 0], -fs, fs, out=out[:, 0])
            np.clip(out[:, 1], -fs, fs, out=out[:, 1])
        return out

    # ── reporting ────────────────────────────────────────────────────────────
    def sampled_params(self) -> dict[str, Any]:
        sensors: dict[str, Any] = {}
        for st in self.states:
            g = st.gain.reshape(-1) if st.gain is not None else np.array([])
            off = st.offset.reshape(-1) if st.offset is not None else np.array([])
            dead_idx = np.nonzero(st.dead_mask)[0].tolist() if st.dead_mask is not None else []
            sensors[st.name] = {
                "rows": st.rows,
                "cols": st.cols,
                "full_scale": st.fs,
                "gain_mean": float(np.mean(g)) if g.size else None,
                "gain_std": float(np.std(g)) if g.size else None,
                "offset_std": float(np.std(off)) if off.size else None,
                "rep_gain": st.rep_gain,
                "rep_offset": st.rep_offset,
                "dead_taxels": dead_idx,
                "n_dead_taxels": len(dead_idx),
            }
        return {
            "config": self.cfg.to_dict(),
            "mode": self.cfg.mode,
            "scalar_source": self.cfg.scalar_source,
            "sensors": sensors,
        }
