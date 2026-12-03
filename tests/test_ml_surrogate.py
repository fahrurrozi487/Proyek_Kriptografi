"""Unit tests untuk src/ml_surrogate.py (Pemilik: Rozi — Machine Learning Surrogate)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from src.fitness import compute_fitness
from src.ga_operators import create_random_sbox
from src.ml_surrogate import (
    FEATURE_NAMES,
    SBoxSurrogateModel,
    extract_sbox_features,
    extract_sbox_features_batch,
)
from src.sbox_metrics import evaluate_sbox


def test_extract_features_shape_and_consistency() -> None:
    rng = random.Random(10)
    sboxes = [create_random_sbox(rng) for _ in range(6)]
    batch = extract_sbox_features_batch(sboxes)
    assert batch.shape == (6, len(FEATURE_NAMES))
    assert np.all(np.isfinite(batch))

    single = extract_sbox_features(sboxes[0])
    assert single.shape == (len(FEATURE_NAMES),)
    assert np.allclose(single, batch[0], atol=1e-6)


@pytest.mark.parametrize("model_type", ["extra_trees", "random_forest", "mlp"])
def test_surrogate_models_fit_validate_and_score_candidates(model_type: str) -> None:
    rng = random.Random(42)
    sboxes = [create_random_sbox(rng) for _ in range(45)]
    X = extract_sbox_features_batch(sboxes)
    y = np.array(
        [compute_fitness(evaluate_sbox(sb, include_matrices=False, validate=False)).fitness for sb in sboxes]
    )

    surrogate = SBoxSurrogateModel(model_type=model_type, n_estimators=20, random_state=42)
    val = surrogate.fit(X, y)

    assert surrogate.is_fitted is True
    assert val["train_size"] > 0
    assert val["val_size"] > 0
    assert val["val_mae"] is not None and val["val_mae"] >= 0.0
    assert len(surrogate.feature_importances) == len(FEATURE_NAMES)

    ucb, pred_mean, pred_std = surrogate.score_candidates(X[:10], ucb_beta=0.25)
    assert ucb.shape == (10,)
    assert pred_mean.shape == (10,)
    assert pred_std.shape == (10,)
    assert np.all(np.isfinite(ucb))
    if model_type in ("extra_trees", "random_forest"):
        assert float(pred_std.mean()) > 0.0
    assert np.allclose(ucb, pred_mean + 0.25 * pred_std)


def test_surrogate_rejects_unknown_model_and_small_dataset() -> None:
    with pytest.raises(ValueError):
        SBoxSurrogateModel(model_type="invalid_model")

    m = SBoxSurrogateModel(model_type="extra_trees", n_estimators=10)
    with pytest.raises(ValueError):
        m.fit(np.zeros((5, len(FEATURE_NAMES))), np.zeros(5))
