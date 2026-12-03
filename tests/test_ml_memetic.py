"""Unit tests untuk src/ml_memetic.py (Pemilik: Rozi — ML-Guided Memetic Spectral Refinement)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from src.ga_operators import create_random_sbox
from src.ga_optimizer import run_ga
from src.ml_memetic import (
    MLSwapRegressor,
    SWAP_FEATURE_NAMES,
    _compute_wht_i16,
    run_ml_memetic_refinement,
)
from src.sbox_core import get_aes_sbox, hamming_distance_sbox, validate_sbox
from src.sbox_metrics import evaluate_sbox


@pytest.mark.parametrize("model_type", ["ridge", "extra_trees", "mlp"])
def test_ml_swap_regressor_fit_and_predict(model_type: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, len(SWAP_FEATURE_NAMES))).astype(np.float32)
    w = np.linspace(1.0, -1.0, len(SWAP_FEATURE_NAMES))
    y = (X @ w + rng.normal(scale=0.1, size=120)) * 50.0

    reg = MLSwapRegressor(model_type=model_type, random_state=42)
    val = reg.fit(X, y)

    assert reg.is_fitted is True
    assert val["train_size"] > 0 and val["val_size"] > 0
    assert val["val_spearman"] is not None
    preds = reg.predict(X[:10])
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))


def test_ml_memetic_refinement_is_deterministic_valid_and_improves_nl() -> None:
    rng = random.Random(99)
    init_sb = create_random_sbox(rng)

    res1 = run_ml_memetic_refinement(
        init_sb,
        seed=42,
        phase_a_evals=700,
        phase_b_evals=200,
        batch_size=32,
        swap_model_type="ridge",
    )
    res2 = run_ml_memetic_refinement(
        init_sb,
        seed=42,
        phase_a_evals=700,
        phase_b_evals=200,
        batch_size=32,
        swap_model_type="ridge",
    )

    assert validate_sbox(res1.best_sbox).is_valid is True
    assert res1.best_sbox == res2.best_sbox
    assert res1.best_fitness == res2.best_fitness
    assert res1.final_nl >= res1.initial_nl
    assert res1.final_nl >= 100
    assert res1.candidates_screened > 5000
    assert res1.ml_swap_summary["retrain_count"] >= 1
    assert int(hamming_distance_sbox(res1.best_sbox, get_aes_sbox())["byte_diff_count"]) > 230

    # Verifikasi kecocokan WHT eksak int16 dengan evaluate_sbox
    W = _compute_wht_i16(np.asarray(res1.best_sbox, dtype=np.uint8))
    nl_from_w = 128 - int(np.abs(W).max()) // 2
    assert nl_from_w == evaluate_sbox(res1.best_sbox, include_matrices=False)["nl_vectorial"]


def test_run_ga_with_memetic_refinement_enabled() -> None:
    cfg = {
        "experiment_name": "unit_test_msao",
        "seed": 19,
        "ga": {
            "population_size": 10,
            "generations": 4,
            "crossover_operator": "cx",
            "crossover_prob": 0.8,
            "mutation_prob": 0.3,
            "mutation_strength": 2,
            "tournament_size": 2,
            "elitism_count": 2,
            "ensure_unique_initial": True,
        },
        "initialization": {"mode": "random_scratch"},
        "ml_surrogate": {
            "enabled": True,
            "model_type": "extra_trees",
            "n_estimators": 15,
            "warmup_generations": 2,
            "retrain_interval": 2,
            "pool_factor": 3,
            "local_search_ratio": 0.6,
            "ucb_beta": 0.25,
            "diversity_pick_ratio": 0.2,
            "max_archive_size": 300,
        },
        "memetic_refinement": {
            "enabled": True,
            "swap_model_type": "ridge",
            "phase_a_evals": 600,
            "phase_b_evals": 150,
            "batch_size": 32,
            "prefer_zero_fp": True,
        },
        "fitness": {"aggregation": "geometric", "dap_normalization": "du_inverse"},
    }
    res = run_ga(cfg)
    assert validate_sbox(res.best_sbox).is_valid is True
    assert res.ml_summary["memetic_refinement"]["enabled"] is True
    assert res.ml_summary["memetic_refinement"]["candidates_screened"] > 3000
    assert res.best_metrics["nl_vectorial"] >= 100
    assert len(res.history) == 5
