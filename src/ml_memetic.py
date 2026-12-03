"""Modul Machine Learning Memetic Spectral Refinement (ML-SwapNet) untuk S-Box 8-bit.

Pemilik modul: Rozi (Machine Learning & Evolutionary Optimization).

Prinsip desain (100% Non-Aljabar & Berbasis Machine Learning):
1. TIDAK menggunakan polinomial ireduksibel GF(2^8), invers perkalian lapangan hingga,
   matriks affine, maupun seeding/variasi AES S-Box. Seluruh transisi berupa pertukaran
   elemen permutasi murni (2-swap) yang menjaga sifat bijective & balanced 100%.
2. Mengakselerasi evaluasi kriptografi secara eksak menggunakan:
   - Exact Incremental Rank-1 Walsh-Hadamard Transform (WHT): ΔW_b(a) ∈ {-4, 0, +4}
     pada submatriks aktif 128x128 (hanya menyentuh baris b dengan parity(b&(u^v))=1
     dan kolom a dengan parity(a&(i^j))=1).
   - Exact Incremental O(254) Difference Distribution Table (DDT) update.
   - Smooth Walsh Cost Function (WCF) + Smooth Differential Cost Function (DCF)
     + SAC MAE + BIC-SAC MAE + penalti Fixed Point / Opposite Fixed Point.
3. Model Machine Learning nyata (`scikit-learn` — `Ridge`, `ExtraTreesRegressor`, atau
   `MLPRegressor` dengan transformasi target `signed_log1p`) dilatih secara online pada
   10 fitur swap spektral & struktural untuk menyaring batch kandidat swap (`batch_size=48`)
   dan memilih swap paling menjanjikan sebelum evaluasi eksak.
4. Fase 2B menerapkan Teorema Kunci-NL Eksak O(cnt_M): karena |ΔW| <= 4 pada satu 2-swap,
   suatu swap menjaga NL >= 128 - M/2 JIKA DAN HANYA JIKA seluruh entri puncak |W| == M
   tetap <= M. Ini memungkinkan pemolesan DU, SAC, BIC-SAC, BIC-NL, dan FP/OFP=0/0
   tanpa pernah menurunkan Nonlinearity & LAP.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.fitness import compute_fitness
from src.sbox_core import ensure_valid_sbox
from src.sbox_metrics import (
    _BIC_J_IDX,
    _BIC_K_IDX,
    _BIC_MASK_IDX,
    _HADAMARD_256_F32,
    _INPUT_FLIP_LSB,
    _PARITY_TABLE_F32,
    _SHIFT_MSB,
    compute_ddt,
    evaluate_sbox,
)

# --- Precomputed exact lookup tables untuk pembaruan inkremental WHT & DDT ---

_VALS = np.arange(256, dtype=np.uint16)
_MASKS = np.arange(1, 256, dtype=np.uint16)
_POP_PARITY = np.array([i.bit_count() & 1 for i in range(256)], dtype=np.uint8)
_POPCOUNT_F32 = np.array([i.bit_count() for i in range(256)], dtype=np.float32)

_PARITY_I16: np.ndarray = np.where(
    _POP_PARITY[_MASKS[:, None] & _VALS[None, :]] == 0, 1, -1
).astype(np.int16)
_PARITY_NEG4: np.ndarray = (_PARITY_I16 * np.int16(-4)).astype(np.int16)
_H_I16: np.ndarray = np.where(
    _POP_PARITY[_VALS[:, None] & _VALS[None, :]] == 0, 1, -1
).astype(np.int16)

_ROW_ACTIVE: list[np.ndarray] = [
    np.flatnonzero(_POP_PARITY[_MASKS & d] == 1).astype(np.int32) for d in range(256)
]
_COL_ACTIVE: list[np.ndarray] = [
    np.flatnonzero(_POP_PARITY[_VALS & d] == 1).astype(np.int32) for d in range(256)
]

_DX_ALL = np.arange(1, 256, dtype=np.uint8)
_ROW_ALL = np.arange(255, dtype=np.int32)
_DDT_ROWS_EX: list[np.ndarray] = [np.delete(_ROW_ALL, d - 1) for d in range(1, 256)]
_DDT_DX_EX: list[np.ndarray] = [np.delete(_DX_ALL, d - 1) for d in range(1, 256)]

_X_U8 = np.arange(256, dtype=np.uint8)
_OX_U8 = (255 - _X_U8).astype(np.uint8)

SWAP_FEATURE_NAMES: tuple[str, ...] = (
    "peak_tier1_delta_wcf",
    "peak_tier2_delta_wcf",
    "peak_tier1_reduced_count",
    "peak_tier1_increased_count",
    "peak_tier1_max_after",
    "peaks_all_reduced_count",
    "swap_input_hamming",
    "swap_output_hamming",
    "delta_fixed_points",
    "delta_opposite_fixed_points",
)


def _compute_wht_i16(s: np.ndarray) -> np.ndarray:
    """Menghitung matriks Walsh-Hadamard 255x256 integer eksak (int16)."""
    return np.rint(_PARITY_TABLE_F32[:, s] @ _HADAMARD_256_F32).astype(np.int16)


def _signed_log1p(y: np.ndarray) -> np.ndarray:
    """Transformasi target mononton tahan outlier: sign(y) * log(1 + |y|)."""
    return np.sign(y) * np.log1p(np.abs(y))


def _calc_sac_bicsac_fp(s: np.ndarray) -> tuple[float, float, int, int]:
    """Menghitung SAC MAE, BIC-SAC MAE, Fixed Points, dan Opposite Fixed Points."""
    diffs = s[None, :] ^ s[_INPUT_FLIP_LSB]
    bdiffs = (diffs[:, :, None] >> _SHIFT_MSB[None, None, :]) & 1
    sac_mae = float(np.abs(bdiffs.mean(axis=1) - 0.5).mean())
    pair_flips = bdiffs[:, :, _BIC_J_IDX] ^ bdiffs[:, :, _BIC_K_IDX]
    bic_sac_mae = float(np.abs(pair_flips.mean(axis=(0, 1)) - 0.5).mean())
    fp = int(np.sum(s == _X_U8))
    ofp = int(np.sum(s == _OX_U8))
    return sac_mae, bic_sac_mae, fp, ofp


class MLSwapRegressor:
    """Model regresi Machine Learning (`scikit-learn`) untuk memprediksi ΔCost kandidat 2-swap."""

    SUPPORTED_MODELS: tuple[str, ...] = ("ridge", "extra_trees", "mlp")

    def __init__(self, model_type: str = "ridge", random_state: int = 42) -> None:
        mtype = model_type.lower().strip()
        if mtype not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type MLSwapRegressor tidak dikenal: {model_type!r}. Pilih: {self.SUPPORTED_MODELS}."
            )
        self.model_type = mtype
        self.random_state = int(random_state)
        self.model: Any = None
        self.is_fitted: bool = False
        self.last_validation: dict[str, Any] = {
            "val_r2": None,
            "val_mae": None,
            "val_spearman": None,
            "train_size": 0,
            "val_size": 0,
        }
        self.retrain_count: int = 0

    def _build(self, step: int = 0) -> Any:
        seed = self.random_state + step
        if self.model_type == "ridge":
            return Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=2.0))])
        if self.model_type == "extra_trees":
            return ExtraTreesRegressor(
                n_estimators=32,
                max_depth=10,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=1,
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="relu",
                        alpha=1e-2,
                        learning_rate_init=5e-3,
                        early_stopping=True,
                        max_iter=120,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y_raw: np.ndarray) -> dict[str, Any]:
        """Melatih model ML dengan validasi hold-out 80/20 pada target signed-log lalu refit penuh."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_t = _signed_log1p(np.asarray(y_raw, dtype=np.float64))
        n = len(y_t)
        if n < 40:
            raise ValueError(f"Minimal 40 sampel swap untuk melatih MLSwapRegressor, diterima {n}.")

        n_val = max(20, n // 5)
        X_tr, y_tr = X_arr[:-n_val], y_t[:-n_val]
        X_va, y_va = X_arr[-n_val:], y_t[-n_val:]

        val_model = self._build(self.retrain_count)
        val_model.fit(X_tr, y_tr)
        y_pred = val_model.predict(X_va)

        if float(np.std(y_va)) > 1e-10:
            r2 = round(float(r2_score(y_va, y_pred)), 5)
            mae = round(float(mean_absolute_error(y_va, y_pred)), 5)
            sp = spearmanr(y_va, y_pred).statistic
            sp_val = round(float(sp), 5) if np.isfinite(sp) else 0.0
        else:
            r2, mae, sp_val = 0.0, 0.0, 0.0

        full_model = self._build(1000 + self.retrain_count)
        full_model.fit(X_arr, y_t)
        self.model = full_model
        self.is_fitted = True
        self.retrain_count += 1
        self.last_validation = {
            "train_size": int(len(y_tr)),
            "val_size": int(len(y_va)),
            "val_r2": r2,
            "val_mae": mae,
            "val_spearman": sp_val,
        }
        return self.last_validation

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("MLSwapRegressor belum dilatih.")
        return np.asarray(self.model.predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


@dataclass
class MLMemeticResult:
    """Keluaran terstruktur dari tahap pemolesan Machine Learning Memetic (ML-SwapNet)."""

    best_sbox: list[int]
    best_fitness: float
    best_metrics: dict[str, Any]
    best_scores: dict[str, float]
    initial_fitness: float
    initial_nl: int
    final_nl: int
    candidates_screened: int
    exact_swap_evals: int
    accepted_swaps: int
    elapsed_seconds: float
    ml_swap_summary: dict[str, Any] = field(default_factory=dict)


def extract_swap_features_batch(
    s: np.ndarray,
    i_arr: np.ndarray,
    j_arr: np.ndarray,
    P_top: np.ndarray,
    H_top: np.ndarray,
    W_top: np.ndarray,
    w_lut: np.ndarray,
    n_tier1: int,
) -> np.ndarray:
    """Mengekstrak 10 fitur spektral & struktural secara vektorisasi untuk batch kandidat swap (B, 10)."""
    u_arr = s[i_arr]
    v_arr = s[j_arr]

    dw = (P_top[:, j_arr] - P_top[:, i_arr]) * (H_top[:, i_arr] - H_top[:, j_arr])
    old_abs = np.abs(W_top)[:, None]
    new_abs = np.abs(W_top[:, None] + dw)
    dc_k = w_lut[new_abs] - w_lut[old_abs]

    dc_t1 = dc_k[:n_tier1].sum(axis=0)
    dc_t2 = dc_k[n_tier1:].sum(axis=0) if n_tier1 < len(W_top) else np.zeros(len(i_arr), dtype=np.float32)
    n_red_t1 = np.sum(new_abs[:n_tier1] < old_abs[:n_tier1], axis=0).astype(np.float32)
    n_inc_t1 = np.sum(new_abs[:n_tier1] > old_abs[:n_tier1], axis=0).astype(np.float32)
    max_new_t1 = new_abs[:n_tier1].max(axis=0).astype(np.float32)
    n_red_all = np.sum(new_abs < old_abs, axis=0).astype(np.float32)

    fp_delta = (
        (v_arr == i_arr).astype(np.float32)
        + (u_arr == j_arr).astype(np.float32)
        - (u_arr == i_arr).astype(np.float32)
        - (v_arr == j_arr).astype(np.float32)
    )
    ofp_delta = (
        (v_arr == (255 - i_arr)).astype(np.float32)
        + (u_arr == (255 - j_arr)).astype(np.float32)
        - (u_arr == (255 - i_arr)).astype(np.float32)
        - (v_arr == (255 - j_arr)).astype(np.float32)
    )

    return np.column_stack(
        [
            dc_t1,
            dc_t2,
            n_red_t1,
            n_inc_t1,
            max_new_t1,
            n_red_all,
            _POPCOUNT_F32[i_arr ^ j_arr],
            _POPCOUNT_F32[u_arr ^ v_arr],
            fp_delta,
            ofp_delta,
        ]
    ).astype(np.float32)


def run_ml_memetic_refinement(
    initial_sbox: Sequence[int],
    *,
    seed: int = 42,
    fitness_cfg: dict[str, Any] | None = None,
    phase_a_evals: int = 18000,
    phase_b_evals: int = 2500,
    batch_size: int = 48,
    swap_model_type: str = "ridge",
    prefer_zero_fp: bool = True,
    progress_callback: Callable[[str, float, dict[str, Any]], None] | None = None,
) -> MLMemeticResult:
    """Menjalankan pemolesan ML-Guided Memetic 2-Fase (100% non-aljabar, berbasis 2-swap).

    Fase 2A (Joint Multi-Objective ML-SwapNet):
        Mengoptimalkan WCF + DCF (DDT) + SAC MAE + BIC-SAC MAE + FP/OFP secara serentak
        dengan screening batch oleh model ML (`scikit-learn`) dan annealing siklus lembut.
    Fase 2B (Locked-NL Exact-Guard Polish):
        Mengunci Nonlinearity terbaik menggunakan Teorema O(cnt_M) (|ΔW| <= 4) lalu memoles
        DU, SAC MAE, BIC-SAC MAE, BIC-NL, dan mengeliminasi FP/OFP menjadi 0/0.
    """
    init_valid = ensure_valid_sbox(initial_sbox)
    init_metrics = evaluate_sbox(init_valid, include_matrices=False, validate=False)
    init_fit_res = compute_fitness(init_metrics, fitness_cfg)

    rng = np.random.default_rng(int(seed) + 1337)
    s = np.asarray(init_valid, dtype=np.uint8)
    W = _compute_wht_i16(s)
    ddt = compute_ddt(init_valid)[1:, :].astype(np.int16)

    # Lookup table WCF (Walsh Cost Function): 0 untuk |W|<40, eksponensial 4^((|W|-40)/4) untuk >=40
    w_grid = np.arange(257, dtype=np.float64)
    w_lut = np.where(w_grid >= 40, 4.0 ** ((w_grid - 40.0) / 4.0), 0.0).astype(np.float32)

    # Lookup table DCF (Smooth Differential Cost Function) selaras dengan skala WCF
    d_lut = np.zeros(257, dtype=np.float64)
    d_lut[6] = 0.04
    d_lut[8] = 1.2
    d_lut[10] = 38.0
    d_lut[12] = 400.0
    d_lut[14:] = 3000.0

    # Bobot sekunder selaras WCF (mendorong SAC rapat, BIC-SAC rapat, dan FP/OFP -> 0)
    w_sac = 3600.0
    w_bsac = 3200.0
    w_fp = 36.0 if prefer_zero_fp else 8.0

    cur_wcf = float(w_lut[np.abs(W)].sum())
    cur_dcf = float(d_lut[ddt].sum())
    cur_sac, cur_bsac, cur_fp, cur_ofp = _calc_sac_bicsac_fp(s)

    ml_swap = MLSwapRegressor(model_type=swap_model_type, random_state=seed)
    X_buf: list[np.ndarray] = []
    y_buf: list[float] = []
    ml_val_history: list[dict[str, Any]] = []

    best_s = s.copy()
    best_fit = float(init_fit_res.fitness)
    best_fp0_s: np.ndarray | None = (
        s.copy() if (init_metrics["fixed_points"] == 0 and init_metrics["opposite_fixed_points"] == 0) else None
    )
    best_fp0_fit = best_fit if best_fp0_s is not None else -1.0

    t0 = time.perf_counter()
    candidates_screened = 0
    exact_evals = 0
    accepted_swaps = 0

    def _get_peak_cache() -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int]:
        ab = np.abs(W)
        mw = int(ab.max())
        t1 = np.argwhere(ab == mw)
        t2 = np.argwhere(ab == (mw - 4))
        t1_s = t1 if len(t1) <= 64 else t1[rng.choice(len(t1), 64, replace=False)]
        t2_s = t2 if len(t2) <= 64 else t2[rng.choice(len(t2), 64, replace=False)]
        coords = np.vstack([t1_s, t2_s]) if len(t2_s) > 0 else t1_s
        b_idx, a_idx = coords[:, 0], coords[:, 1]
        return mw, len(t1), _PARITY_I16[b_idx][:, s], _H_I16[:, a_idx].T, W[b_idx, a_idx], len(t1_s)

    def _check_and_record_elite(cand_arr: np.ndarray) -> None:
        nonlocal best_s, best_fit, best_fp0_s, best_fp0_fit
        m_now = evaluate_sbox(cand_arr.tolist(), include_matrices=False, validate=False)
        f_now = compute_fitness(m_now, fitness_cfg).fitness
        if f_now > best_fit:
            best_fit = float(f_now)
            best_s = cand_arr.copy()
        if m_now["fixed_points"] == 0 and m_now["opposite_fixed_points"] == 0 and f_now > best_fp0_fit:
            best_fp0_fit = float(f_now)
            best_fp0_s = cand_arr.copy()

    # ==================== FASE 2A: JOINT MULTI-OBJECTIVE ML-SWAPNET ====================
    mw, cnt_mw, P_top, H_top, W_top, n_t1 = _get_peak_cache()
    since_refresh = 0
    best_mw_seen = mw
    eff_batch = max(16, int(batch_size))

    while exact_evals < phase_a_evals:
        if since_refresh >= 20:
            mw, cnt_mw, P_top, H_top, W_top, n_t1 = _get_peak_cache()
            since_refresh = 0
            if mw <= 48 or mw < best_mw_seen:
                best_mw_seen = min(best_mw_seen, mw)
                _check_and_record_elite(s)

        i_arr = rng.integers(0, 256, size=eff_batch, dtype=np.int32)
        j_arr = rng.integers(0, 255, size=eff_batch, dtype=np.int32)
        j_arr = np.where(j_arr >= i_arr, j_arr + 1, j_arr)

        # Jika ada FP/OFP, arahkan sebagian kecil batch agar ML bisa menilai swap penghapus FP/OFP
        if prefer_zero_fp and (cur_fp + cur_ofp > 0):
            bad = np.flatnonzero((s == _X_U8) | (s == _OX_U8))
            if len(bad) > 0:
                nf = max(2, eff_batch // 8)
                i_arr[:nf] = bad[rng.integers(len(bad), size=nf)]
                j_arr[:nf] = rng.integers(0, 255, size=nf, dtype=np.int32)
                j_arr[:nf] = np.where(j_arr[:nf] >= i_arr[:nf], j_arr[:nf] + 1, j_arr[:nf])

        feats = extract_swap_features_batch(s, i_arr, j_arr, P_top, H_top, W_top, w_lut, n_t1)
        candidates_screened += eff_batch

        if ml_swap.is_fitted:
            pred = ml_swap.predict(feats)
            order = np.argsort(pred)
            if rng.random() < 0.12:
                picks = [int(order[0]), int(rng.integers(eff_batch))]
            else:
                picks = [int(order[0]), int(order[1])]
        else:
            order = np.argsort(feats[:, 0])
            picks = [int(order[0]), int(rng.integers(eff_batch))]

        cyc = (exact_evals % 3500) / 3500.0
        temp = 10.0 * ((0.4 / 10.0) ** (cyc / 0.7)) if cyc < 0.7 else 0.0

        for pk in picks:
            i, j = int(i_arr[pk]), int(j_arr[pk])
            u, v = int(s[i]), int(s[j])
            r_idx, c_idx = _ROW_ACTIVE[u ^ v], _COL_ACTIVE[i ^ j]

            W_r = W[r_idx]
            sub_old = W_r[:, c_idx]
            sub_new = sub_old + _PARITY_NEG4[r_idx, u][:, None] * _H_I16[i, c_idx][None, :]
            d_wcf = float(w_lut[np.abs(sub_new)].sum()) - float(w_lut[np.abs(sub_old)].sum())

            # Pemangkasan cepat jika WCF melonjak tajam saat suhu dingin
            if d_wcf > 180.0 and temp < 5.0:
                exact_evals += 1
                since_refresh += 1
                X_buf.append(feats[pk])
                y_buf.append(d_wcf)
                if len(X_buf) > 2000:
                    X_buf.pop(0)
                    y_buf.pop(0)
                continue

            # Exact incremental DDT update (4 pass vektorisasi, akurat 100% termasuk duplikat)
            ex_idx = (i ^ j) - 1
            rows, dxs = _DDT_ROWS_EX[ex_idx], _DDT_DX_EX[ex_idx]
            si_nb, sj_nb = s[i ^ dxs], s[j ^ dxs]
            dy_d1, dy_d2 = u ^ si_nb, v ^ sj_nb
            dy_i1, dy_i2 = v ^ si_nb, u ^ sj_nb

            d_dcf = 0.0
            ov = ddt[rows, dy_d1]; nv = ov - 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_d1] = nv
            ov = ddt[rows, dy_d2]; nv = ov - 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_d2] = nv
            ov = ddt[rows, dy_i1]; nv = ov + 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_i1] = nv
            ov = ddt[rows, dy_i2]; nv = ov + 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_i2] = nv

            s[i], s[j] = v, u
            new_sac, new_bsac, new_fp, new_ofp = _calc_sac_bicsac_fp(s)
            d_tot = (
                d_wcf
                + d_dcf
                + w_sac * (new_sac - cur_sac)
                + w_bsac * (new_bsac - cur_bsac)
                + w_fp * ((new_fp + new_ofp) - (cur_fp + cur_ofp))
            )
            exact_evals += 1
            since_refresh += 1

            X_buf.append(feats[pk])
            y_buf.append(d_tot)
            if len(X_buf) > 2000:
                X_buf.pop(0)
                y_buf.pop(0)

            if d_tot <= 0.0 or (temp > 0.0 and d_tot < temp * 4.5 and rng.random() < np.exp(-d_tot / temp)):
                W_r[:, c_idx] = sub_new
                W[r_idx] = W_r
                cur_wcf += d_wcf
                cur_dcf += d_dcf
                cur_sac, cur_bsac, cur_fp, cur_ofp = new_sac, new_bsac, new_fp, new_ofp
                accepted_swaps += 1
                since_refresh = 999
                if int(np.abs(W).max()) <= 48:
                    _check_and_record_elite(s)
                break
            else:
                s[i], s[j] = u, v
                ddt[rows, dy_i2] -= 2
                ddt[rows, dy_i1] -= 2
                ddt[rows, dy_d2] += 2
                ddt[rows, dy_d1] += 2

        # Latih ulang online MLSwapRegressor secara berkala
        if len(X_buf) >= 240 and (exact_evals % 600 < 2):
            val = ml_swap.fit(np.asarray(X_buf, dtype=np.float32), np.asarray(y_buf, dtype=np.float64))
            ml_val_history.append({"exact_eval": exact_evals, **val})
            if progress_callback is not None:
                progress_callback(
                    "phase_2a",
                    min(0.85, 0.85 * exact_evals / max(1, phase_a_evals)),
                    {
                        "best_fitness": best_fit,
                        "best_fp0_fitness": best_fp0_fit,
                        "cur_nl": 128 - int(np.abs(W).max()) // 2,
                        "ml_val_spearman": val.get("val_spearman"),
                    },
                )

    _check_and_record_elite(s)

    # Pilih kandidat awal terbaik untuk Fase 2B (prioritaskan FP=0/OFP=0 bila fitness sangat dekat)
    if prefer_zero_fp and best_fp0_s is not None and best_fp0_fit >= best_fit - 0.006:
        s = best_fp0_s.copy()
    else:
        s = best_s.copy()

    # ==================== FASE 2B: LOCKED-NL EXACT-GUARD POLISH ====================
    W = _compute_wht_i16(s)
    ddt = compute_ddt(s.tolist())[1:, :].astype(np.int16)
    cap_w = int(np.abs(W).max())

    def _get_exact_guard() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coords = np.argwhere(np.abs(W) == cap_w)
        b_idx, a_idx = coords[:, 0], coords[:, 1]
        return _PARITY_I16[b_idx][:, s], _H_I16[:, a_idx].T, W[b_idx, a_idx]

    Pg, Hg, Wg = _get_exact_guard()
    cur_dcf = float(d_lut[ddt].sum())
    cur_sac, cur_bsac, cur_fp, cur_ofp = _calc_sac_bicsac_fp(s)
    cur_bnl = 128 - int(np.abs(W[_BIC_MASK_IDX]).max()) // 2

    def _polish_obj(dcf: float, sac: float, bsac: float, fp: int, ofp: int, bnl: int) -> float:
        fp_pen = 600.0 if prefer_zero_fp else 100.0
        return dcf * 8.0 + 9000.0 * sac + 8000.0 * bsac + fp_pen * (fp + ofp) - 180.0 * bnl

    cur_pobj = _polish_obj(cur_dcf, cur_sac, cur_bsac, cur_fp, cur_ofp, cur_bnl)
    b_evals = 0
    b_batch = max(128, eff_batch * 4)

    while b_evals < phase_b_evals:
        i_arr = rng.integers(0, 256, size=b_batch, dtype=np.int32)
        j_arr = rng.integers(0, 255, size=b_batch, dtype=np.int32)
        j_arr = np.where(j_arr >= i_arr, j_arr + 1, j_arr)

        if prefer_zero_fp and (cur_fp + cur_ofp > 0):
            bad = np.flatnonzero((s == _X_U8) | (s == _OX_U8))
            if len(bad) > 0:
                nf = b_batch // 3
                i_arr[:nf] = bad[rng.integers(len(bad), size=nf)]
                j_arr[:nf] = rng.integers(0, 255, size=nf, dtype=np.int32)
                j_arr[:nf] = np.where(j_arr[:nf] >= i_arr[:nf], j_arr[:nf] + 1, j_arr[:nf])

        candidates_screened += b_batch
        # Teorema O(cnt_M): 100% eksak menyaring swap yang menjaga max|W| <= cap_w
        dw = (Pg[:, j_arr] - Pg[:, i_arr]) * (Hg[:, i_arr] - Hg[:, j_arr])
        valid_idx = np.flatnonzero(np.abs(Wg[:, None] + dw).max(axis=0) <= cap_w)
        if len(valid_idx) == 0:
            b_evals += 1
            continue

        for pk in valid_idx[:6]:
            i, j = int(i_arr[pk]), int(j_arr[pk])
            u, v = int(s[i]), int(s[j])
            b_evals += 1
            exact_evals += 1

            ex_idx = (i ^ j) - 1
            rows, dxs = _DDT_ROWS_EX[ex_idx], _DDT_DX_EX[ex_idx]
            si_nb, sj_nb = s[i ^ dxs], s[j ^ dxs]
            dy_d1, dy_d2 = u ^ si_nb, v ^ sj_nb
            dy_i1, dy_i2 = v ^ si_nb, u ^ sj_nb

            d_dcf = 0.0
            ov = ddt[rows, dy_d1]; nv = ov - 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_d1] = nv
            ov = ddt[rows, dy_d2]; nv = ov - 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_d2] = nv
            ov = ddt[rows, dy_i1]; nv = ov + 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_i1] = nv
            ov = ddt[rows, dy_i2]; nv = ov + 2; d_dcf += float((d_lut[nv] - d_lut[ov]).sum()); ddt[rows, dy_i2] = nv

            new_dcf = cur_dcf + d_dcf
            s[i], s[j] = v, u
            new_sac, new_bsac, new_fp, new_ofp = _calc_sac_bicsac_fp(s)
            est_pobj = _polish_obj(new_dcf, new_sac, new_bsac, new_fp, new_ofp, cur_bnl)

            if est_pobj <= cur_pobj:
                r_idx, c_idx = _ROW_ACTIVE[u ^ v], _COL_ACTIVE[i ^ j]
                W_r = W[r_idx]
                W_r[:, c_idx] = W_r[:, c_idx] + _PARITY_NEG4[r_idx, u][:, None] * _H_I16[i, c_idx][None, :]
                W[r_idx] = W_r
                new_bnl = 128 - int(np.abs(W[_BIC_MASK_IDX]).max()) // 2
                cur_dcf, cur_sac, cur_bsac, cur_fp, cur_ofp, cur_bnl = (
                    new_dcf, new_sac, new_bsac, new_fp, new_ofp, new_bnl
                )
                cur_pobj = _polish_obj(cur_dcf, cur_sac, cur_bsac, cur_fp, cur_ofp, cur_bnl)
                accepted_swaps += 1
                new_cap = int(np.abs(W).max())
                if new_cap < cap_w:
                    cap_w = new_cap
                Pg, Hg, Wg = _get_exact_guard()
                _check_and_record_elite(s)
                break
            else:
                s[i], s[j] = u, v
                ddt[rows, dy_i2] -= 2
                ddt[rows, dy_i1] -= 2
                ddt[rows, dy_d2] += 2
                ddt[rows, dy_d1] += 2

    _check_and_record_elite(s)

    # Pilih hasil terbaik final (utamakan FP=0/OFP=0 bila fitness kompetitif)
    if prefer_zero_fp and best_fp0_s is not None and best_fp0_fit >= best_fit - 0.005:
        final_s = best_fp0_s.tolist()
    else:
        final_s = best_s.tolist()

    ensure_valid_sbox(final_s)
    final_metrics = evaluate_sbox(final_s, include_matrices=True, validate=True)
    final_fit_res = compute_fitness(final_metrics, fitness_cfg)
    elapsed = time.perf_counter() - t0

    if progress_callback is not None:
        progress_callback("done", 1.0, {"best_fitness": final_fit_res.fitness, "nl": final_metrics["nl_vectorial"]})

    return MLMemeticResult(
        best_sbox=final_s,
        best_fitness=float(final_fit_res.fitness),
        best_metrics=final_metrics,
        best_scores=final_fit_res.scores_dict,
        initial_fitness=float(init_fit_res.fitness),
        initial_nl=int(init_metrics["nl_vectorial"]),
        final_nl=int(final_metrics["nl_vectorial"]),
        candidates_screened=candidates_screened,
        exact_swap_evals=exact_evals,
        accepted_swaps=accepted_swaps,
        elapsed_seconds=round(elapsed, 3),
        ml_swap_summary={
            "enabled": True,
            "swap_model_type": swap_model_type,
            "num_swap_features": len(SWAP_FEATURE_NAMES),
            "retrain_count": ml_swap.retrain_count,
            "final_validation": ml_swap.last_validation,
            "candidates_screened": candidates_screened,
            "exact_swap_evals": exact_evals,
            "accepted_swaps": accepted_swaps,
            "initial_fitness": round(float(init_fit_res.fitness), 6),
            "final_fitness": round(float(final_fit_res.fitness), 6),
            "initial_nl": int(init_metrics["nl_vectorial"]),
            "final_nl": int(final_metrics["nl_vectorial"]),
            "elapsed_seconds": round(elapsed, 3),
        },
    )
