"""Normalisasi enam metrik S-Box dan perhitungan fitness gabungan untuk Genetic Algorithm.

Pemilik modul: Rozi (Genetic Algorithm).
Mengikuti Bab 5.2 Dokumen Rancangan Proyek:
- Tidak menjumlahkan nilai mentah antar-metrik yang skalanya berbeda.
- Keenam metrik dikonversi ke skor kualitas Q1..Q6 pada [0, 1] searah (semakin tinggi semakin baik).
- Formula utama: Geometric Mean (penalti tajam terhadap satu skor yang timpang), dengan opsi
  pembanding Arithmetic Mean dan Penalized Arithmetic Mean yang tercatat pada konfigurasi.
- Normalisasi DAP default (disetujui tim): Q6 = min(1.0, 4.0 / DU) agar perbedaan DU=4 vs DU=12 tajam.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_FITNESS_CONFIG: dict[str, Any] = {
    "aggregation": "geometric",
    "epsilon": 1.0e-6,
    "penalty_lambda": 0.5,
    "nl_reference": 112.0,
    "bic_nl_metric": "bic_nl_min",
    "sac_metric": "sac_mae",
    "bic_sac_metric": "bic_sac_mae",
    "dap_normalization": "du_inverse",
    "weights": {
        "nl": 1.0,
        "sac": 1.0,
        "bic_nl": 1.0,
        "bic_sac": 1.0,
        "lap": 1.0,
        "dap": 1.0,
    },
}


@dataclass(frozen=True)
class FitnessResult:
    """Keluaran evaluasi fitness gabungan beserta enam skor kualitas ternormalisasi."""

    fitness: float
    q_nl: float
    q_sac: float
    q_bic_nl: float
    q_bic_sac: float
    q_lap: float
    q_dap: float
    aggregation: str

    @property
    def scores_dict(self) -> dict[str, float]:
        return {
            "nl": self.q_nl,
            "sac": self.q_sac,
            "bic_nl": self.q_bic_nl,
            "bic_sac": self.q_bic_sac,
            "lap": self.q_lap,
            "dap": self.q_dap,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _merge_fitness_config(fitness_cfg: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_FITNESS_CONFIG)
    merged["weights"] = dict(DEFAULT_FITNESS_CONFIG["weights"])
    if fitness_cfg:
        for k, v in fitness_cfg.items():
            if k == "weights" and isinstance(v, dict):
                merged["weights"].update(v)
            else:
                merged[k] = v
    return merged


def normalize_metrics(
    metrics: dict[str, Any],
    fitness_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Mengonversi enam metrik mentah dari evaluate_sbox() menjadi skor kualitas Q1..Q6 di [0, 1]."""
    cfg = _merge_fitness_config(fitness_cfg)
    nl_ref = float(cfg["nl_reference"])
    if nl_ref <= 0:
        raise ValueError(f"nl_reference harus > 0, diterima {nl_ref}.")

    # Q1: Vectorial Nonlinearity (semakin tinggi semakin baik, skala referensi AES = 112)
    q_nl = _clamp01(float(metrics["nl_vectorial"]) / nl_ref)

    # Q2: SAC berbasis deviasi terhadap ideal 0.5 (default: sac_mae atas 64 sel)
    sac_key = str(cfg["sac_metric"])
    if sac_key not in ("sac_mae", "sac_abs_dev", "sac_max_dev"):
        raise ValueError(f"sac_metric tidak dikenal: {sac_key}")
    q_sac = _clamp01(1.0 - 2.0 * float(metrics[sac_key]))

    # Q3: BIC-NL (default: bic_nl_min dari 28 pasangan)
    bic_nl_key = str(cfg["bic_nl_metric"])
    if bic_nl_key not in ("bic_nl_min", "bic_nl_mean"):
        raise ValueError(f"bic_nl_metric tidak dikenal: {bic_nl_key}")
    q_bic_nl = _clamp01(float(metrics[bic_nl_key]) / nl_ref)

    # Q4: BIC-SAC berbasis deviasi terhadap ideal 0.5 (default: bic_sac_mae atas 28 pasangan)
    bic_sac_key = str(cfg["bic_sac_metric"])
    if bic_sac_key not in ("bic_sac_mae", "bic_sac_abs_dev", "bic_sac_max_dev"):
        raise ValueError(f"bic_sac_metric tidak dikenal: {bic_sac_key}")
    q_bic_sac = _clamp01(1.0 - 2.0 * float(metrics[bic_sac_key]))

    # Q5: LAP (maximum absolute bias in [0, 0.5], semakin rendah semakin baik)
    q_lap = _clamp01(1.0 - 2.0 * float(metrics["lap"]))

    # Q6: DAP / Differential Uniformity
    dap_mode = str(cfg["dap_normalization"])
    if dap_mode == "du_inverse":
        du = float(metrics["du"])
        q_dap = _clamp01(4.0 / du) if du > 0 else 0.0
    elif dap_mode == "linear":
        q_dap = _clamp01(1.0 - float(metrics["dap"]))
    else:
        raise ValueError(f"dap_normalization tidak dikenal: {dap_mode}")

    return {
        "nl": q_nl,
        "sac": q_sac,
        "bic_nl": q_bic_nl,
        "bic_sac": q_bic_sac,
        "lap": q_lap,
        "dap": q_dap,
    }


def compute_fitness(
    metrics: dict[str, Any],
    fitness_cfg: dict[str, Any] | None = None,
) -> FitnessResult:
    """Menghitung satu nilai fitness gabungan dari keenam metrik S-Box."""
    cfg = _merge_fitness_config(fitness_cfg)
    scores = normalize_metrics(metrics, cfg)
    weights: dict[str, float] = {k: float(cfg["weights"][k]) for k in scores}

    if any(w < 0 for w in weights.values()):
        raise ValueError("Seluruh bobot fitness harus >= 0.")
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("Jumlah bobot fitness harus > 0.")

    agg = str(cfg["aggregation"])
    eps = float(cfg["epsilon"])

    if agg == "geometric":
        # Weighted geometric mean: exp(sum(w_i * ln(max(q_i, eps))) / sum(w_i))
        log_sum = sum(w * math.log(max(scores[k], eps)) for k, w in weights.items())
        fitness = math.exp(log_sum / total_w)
    elif agg == "arithmetic":
        fitness = sum(w * scores[k] for k, w in weights.items()) / total_w
    elif agg == "penalized_arithmetic":
        mean_q = sum(w * scores[k] for k, w in weights.items()) / total_w
        variance = sum(w * ((scores[k] - mean_q) ** 2) for k, w in weights.items()) / total_w
        lam = float(cfg["penalty_lambda"])
        fitness = _clamp01(mean_q - lam * math.sqrt(variance))
    else:
        raise ValueError(
            f"Aggregation fitness tidak dikenal: {agg!r}. "
            "Pilih: 'geometric', 'arithmetic', atau 'penalized_arithmetic'."
        )

    return FitnessResult(
        fitness=float(fitness),
        q_nl=scores["nl"],
        q_sac=scores["sac"],
        q_bic_nl=scores["bic_nl"],
        q_bic_sac=scores["bic_sac"],
        q_lap=scores["lap"],
        q_dap=scores["dap"],
        aggregation=agg,
    )
