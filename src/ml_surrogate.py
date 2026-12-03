"""Modul Machine Learning Surrogate untuk Konstruksi S-Box 8-bit (Surrogate-Assisted Optimization).

Pemilik modul: Rozi (Machine Learning & Evolutionary Optimization).

Prinsip desain:
1. 100% non-aljabar & from-scratch: TIDAK memakai polinomial ireduksibel GF(2^8),
   matriks affine, maupun seeding AES S-Box.
2. Ekstraksi 28 fitur struktural & proksi kriptografi ringan (`extract_sbox_features_batch`)
   berbasis 64-mask WHT (8 koordinat + 28 BIC + 28 sampel), 8-flip SAC/BIC-SAC, dan
   32-baris DDT terstratifikasi — ~4x lebih hemat dibanding evaluasi eksak penuh 255x256.
3. Mendukung 3 model Machine Learning nyata dari `scikit-learn`:
   - `extra_trees`: ExtraTreesRegressor (default; cepat, R^2 & Spearman tinggi, menyediakan
     estimasi ketidakpastian antar-pohon untuk akuisisi Upper Confidence Bound / UCB).
   - `random_forest`: RandomForestRegressor (ensemble pohon dengan ketidakpastian UCB).
   - `mlp`: TransformedTargetRegressor(StandardScaler + MLPRegressor) (jaringan saraf tiruan).
4. Evaluasi validasi out-of-sample (80/20 split: R^2, MAE, RMSE, Spearman) dicatat secara
   jujur di setiap pelatihan ulang online.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.sbox_metrics import (
    _HADAMARD_256_F32,
    _PARITY_TABLE_F32,
    _XORS_HALF,
    _XS_HALF,
)

# --- Precomputed lookup tables ringan untuk ekstraksi fitur ML ---

_X_U8 = np.arange(256, dtype=np.uint8)
_POPCOUNT_U8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

# 64 mask terpilih (8 koordinat + 28 pasangan BIC + 28 mask tersebar) -> 4x lebih ringan dari 255 mask
_COORD_IDX = [(1 << b) - 1 for b in range(8)]
_BIC_IDX = [((1 << j) | (1 << k)) - 1 for j in range(8) for k in range(j + 1, 8)]
_USED_MASK_SET = set(_COORD_IDX) | set(_BIC_IDX)
_REMAINING_MASKS = [m for m in range(255) if m not in _USED_MASK_SET]
_EXTRA_IDX = [_REMAINING_MASKS[int(i)] for i in np.linspace(0, len(_REMAINING_MASKS) - 1, 28, dtype=np.int32)]
_MASK64_IDX = np.array(_COORD_IDX + _BIC_IDX + _EXTRA_IDX, dtype=np.int32)
_N_MASKS = int(len(_MASK64_IDX))
_PARITY_64_F32: np.ndarray = _PARITY_TABLE_F32[_MASK64_IDX]  # shape (64, 256)

# 32 baris DDT terstratifikasi (8x lebih ringan dari 255 baris DDT penuh)
_DX32_IDX = np.linspace(0, 254, 32, dtype=np.int32)
_XS32 = _XS_HALF[_DX32_IDX]       # shape (32, 128)
_XORS32 = _XORS_HALF[_DX32_IDX]   # shape (32, 128)
_OFF32 = (np.arange(32, dtype=np.int32) << 8)[:, None]

# 8 flip bit input untuk SAC/BIC-SAC ringan
_UNIT_FLIPS = np.array([_X_U8 ^ np.uint8(1 << b) for b in range(8)], dtype=np.uint8)
_SHIFTS_U8 = np.arange(8, dtype=np.uint8)
_BIC_J = np.array([j for j in range(8) for k in range(j + 1, 8)], dtype=np.int32)
_BIC_K = np.array([k for j in range(8) for k in range(j + 1, 8)], dtype=np.int32)

FEATURE_NAMES: tuple[str, ...] = (
    "coord_nl_min",
    "coord_nl_mean",
    "coord_nl_std",
    "bic_nl_min_proxy",
    "bic_nl_mean_proxy",
    "bic_nl_std_proxy",
    "sample_nl_min",
    "sample_nl_mean",
    "mask64_nl_min",
    "mask64_nl_p05",
    "mask64_lap_proxy",
    "mask64_wht_l4",
    "mask64_wht_ge28_count",
    "mask64_wht_ge24_count",
    "fast_sac_mean",
    "fast_sac_abs_dev",
    "fast_sac_mae",
    "fast_sac_max_dev",
    "fast_bic_sac_mean",
    "fast_bic_sac_abs_dev",
    "fast_bic_sac_mae",
    "fast_bic_sac_max_dev",
    "ddt32_max",
    "ddt32_mean_row_max",
    "ddt32_p90_row_max",
    "ddt32_count_ge8",
    "ddt32_count_ge10",
    "fixed_points",
    "io_hamming_mean",
    "io_hamming_std",
)


def extract_sbox_features(sbox: Sequence[int]) -> np.ndarray:
    """Mengekstrak 28 fitur ringan dari satu kandidat S-Box."""
    return extract_sbox_features_batch([sbox])[0]


def extract_sbox_features_batch(sboxes: Sequence[Sequence[int]]) -> np.ndarray:
    """Mengekstrak matriks fitur (N, 28) dari sekumpulan kandidat S-Box dengan batched BLAS GEMM."""
    n = len(sboxes)
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    s_mat = np.asarray(sboxes, dtype=np.uint8)  # shape (N, 256)

    # 1. Batched WHT 64-mask untuk seluruh N kandidat sekaligus: (N*64, 256) @ (256, 256)
    truth_batch = _PARITY_64_F32[:, s_mat]  # shape (64, N, 256)
    truth_batch = np.transpose(truth_batch, (1, 0, 2)).reshape(n * _N_MASKS, 256)
    abs_w = np.abs(truth_batch @ _HADAMARD_256_F32).reshape(n, _N_MASKS, 256)
    max_w = np.rint(abs_w.max(axis=2))  # shape (N, 64)
    nls = 128.0 - 0.5 * max_w  # shape (N, 64)

    c_nls = nls[:, :8]
    b_nls = nls[:, 8:36]
    e_nls = nls[:, 36:]
    wht_l4 = np.mean((abs_w / 256.0) ** 4, axis=(1, 2))
    wht_ge28 = np.sum(abs_w >= 27.5, axis=(1, 2)).astype(np.float32)
    wht_ge24 = np.sum(abs_w >= 23.5, axis=(1, 2)).astype(np.float32)

    # 2. Fitur per kandidat untuk SAC/BIC-SAC ringan, 32-row DDT proxy, & fitur struktural
    out = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        s = s_mat[i]
        diffs = s[None, :] ^ s[_UNIT_FLIPS]  # (8, 256)
        bdiffs = (diffs[:, :, None] >> _SHIFTS_U8[None, None, :]) & 1  # (8, 256, 8)
        sac_mat = bdiffs.mean(axis=1)  # (8, 8)
        sac_mean = float(sac_mat.mean())
        sac_devs = np.abs(sac_mat - 0.5)

        pair_flips = bdiffs[:, :, _BIC_J] ^ bdiffs[:, :, _BIC_K]
        bic_pairs = pair_flips.mean(axis=(0, 1))
        bic_mean = float(bic_pairs.mean())
        bic_devs = np.abs(bic_pairs - 0.5)

        dy = s[_XS32] ^ s[_XORS32]
        cnt = np.bincount((dy.astype(np.int32) + _OFF32).ravel(), minlength=32 * 256).reshape(32, 256) * 2
        rmax = cnt.max(axis=1)

        fp = float(np.sum(s == _X_U8))
        io_hw = _POPCOUNT_U8[s ^ _X_U8]

        out[i] = (
            float(c_nls[i].min()),
            float(c_nls[i].mean()),
            float(c_nls[i].std()),
            float(b_nls[i].min()),
            float(b_nls[i].mean()),
            float(b_nls[i].std()),
            float(e_nls[i].min()),
            float(e_nls[i].mean()),
            float(nls[i].min()),
            float(np.percentile(nls[i], 5)),
            float(max_w[i].max()) / 512.0,
            float(wht_l4[i]),
            float(wht_ge28[i]),
            float(wht_ge24[i]),
            sac_mean,
            abs(0.5 - sac_mean),
            float(sac_devs.mean()),
            float(sac_devs.max()),
            bic_mean,
            abs(0.5 - bic_mean),
            float(bic_devs.mean()),
            float(bic_devs.max()),
            float(rmax.max()),
            float(rmax.mean()),
            float(np.percentile(rmax, 90)),
            float(np.sum(cnt >= 8)),
            float(np.sum(cnt >= 10)),
            fp,
            float(io_hw.mean()),
            float(io_hw.std()),
        )

    return out


class SBoxSurrogateModel:
    """Model regresi Machine Learning (`scikit-learn`) untuk memprediksi kualitas kriptografi S-Box."""

    SUPPORTED_MODELS: tuple[str, ...] = ("extra_trees", "random_forest", "mlp")

    def __init__(
        self,
        model_type: str = "extra_trees",
        n_estimators: int = 80,
        max_depth: int | None = None,
        random_state: int = 42,
    ) -> None:
        mtype = model_type.lower().strip()
        if mtype not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type ML tidak dikenal: {model_type!r}. Pilih: {self.SUPPORTED_MODELS}."
            )
        self.model_type = mtype
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.random_state = int(random_state)
        self.model: Any = None
        self.is_fitted: bool = False
        self.last_validation: dict[str, Any] = {}
        self.feature_importances: dict[str, float] = {}
        self.val_predictions_sample: list[dict[str, float]] = []

    def _build_estimator(self, seed_offset: int = 0) -> Any:
        seed = self.random_state + seed_offset
        if self.model_type == "extra_trees":
            return ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=1,
            )
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=2,
                random_state=seed,
                n_jobs=1,
            )
        return TransformedTargetRegressor(
            regressor=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPRegressor(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            alpha=1e-2,
                            learning_rate_init=5e-3,
                            early_stopping=True,
                            n_iter_no_change=15,
                            max_iter=300,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            transformer=StandardScaler(),
        )

    def fit(self, X: np.ndarray, y: np.ndarray, retrain_step: int = 0) -> dict[str, Any]:
        """Melatih model ML dengan validasi hold-out 80/20 lalu refit pada seluruh arsip."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(y_arr)
        if n < 10:
            raise ValueError(f"Minimal 10 sampel untuk melatih ML surrogate, diterima {n}.")

        val_metrics: dict[str, Any] = {
            "train_size": n,
            "val_size": 0,
            "val_r2": None,
            "val_mae": None,
            "val_rmse": None,
            "val_spearman": None,
        }

        if n >= 30 and float(np.std(y_arr)) > 1e-12:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_arr, y_arr, test_size=0.2, random_state=self.random_state + retrain_step
            )
            eval_model = self._build_estimator(seed_offset=retrain_step)
            eval_model.fit(X_tr, y_tr)
            y_pred = eval_model.predict(X_val)

            sp_res = spearmanr(y_val, y_pred)
            sp_val = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
            val_metrics = {
                "train_size": int(len(y_tr)),
                "val_size": int(len(y_val)),
                "val_r2": round(float(r2_score(y_val, y_pred)), 5),
                "val_mae": round(float(mean_absolute_error(y_val, y_pred)), 6),
                "val_rmse": round(float(root_mean_squared_error(y_val, y_pred)), 6),
                "val_spearman": round(sp_val, 5),
            }
            step = max(1, len(y_val) // 120)
            self.val_predictions_sample = [
                {"actual": round(float(a), 6), "predicted": round(float(p), 6)}
                for a, p in list(zip(y_val, y_pred))[::step][:120]
            ]

        full_model = self._build_estimator(seed_offset=1000 + retrain_step)
        full_model.fit(X_arr, y_arr)
        self.model = full_model
        self.is_fitted = True
        self.last_validation = val_metrics

        if hasattr(full_model, "feature_importances_"):
            imp = full_model.feature_importances_
            self.feature_importances = {
                name: round(float(val), 5) for name, val in zip(FEATURE_NAMES, imp)
            }
        elif self.model_type == "mlp":
            mlp_est = full_model.regressor_.named_steps["mlp"]
            w0 = np.abs(mlp_est.coefs_[0]).sum(axis=1)
            w0 = w0 / (w0.sum() + 1e-12)
            self.feature_importances = {
                name: round(float(val), 5) for name, val in zip(FEATURE_NAMES, w0)
            }

        return val_metrics

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Memprediksi mean & standar deviasi ketidakpastian (UCB) untuk batch fitur (N, 28)."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("SBoxSurrogateModel belum dilatih. Panggil fit() terlebih dahulu.")
        X_arr = np.asarray(X, dtype=np.float32)

        if hasattr(self.model, "estimators_"):
            tree_preds = np.array([est.predict(X_arr) for est in self.model.estimators_], dtype=np.float64)
            return tree_preds.mean(axis=0), tree_preds.std(axis=0)

        preds = np.asarray(self.model.predict(X_arr), dtype=np.float64)
        return preds, np.zeros_like(preds)

    def score_candidates(
        self,
        X: np.ndarray,
        ucb_beta: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Menghitung skor akuisisi UCB = pred_mean + ucb_beta * pred_std untuk menyaring kandidat."""
        mean_pred, std_pred = self.predict_with_uncertainty(X)
        ucb = mean_pred + float(ucb_beta) * std_pred
        return ucb, mean_pred, std_pred
