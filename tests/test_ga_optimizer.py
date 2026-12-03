"""Unit tests untuk src/ga_optimizer.py (ML Surrogate-Assisted GA & Pure GA Ablation)."""

from __future__ import annotations

from pathlib import Path

from src.ga_optimizer import run_ga, save_ga_result
from src.sbox_core import validate_sbox


def _small_saeo_config(
    seed: int = 7,
    crossover: str = "cx",
    ml_enabled: bool = True,
    model_type: str = "extra_trees",
) -> dict:
    return {
        "experiment_name": f"unit_test_{model_type}_{crossover}",
        "seed": seed,
        "ga": {
            "population_size": 12,
            "generations": 6,
            "crossover_operator": crossover,
            "crossover_prob": 0.8,
            "mutation_prob": 0.3,
            "mutation_strength": 2,
            "tournament_size": 2,
            "elitism_count": 2,
            "ensure_unique_initial": True,
        },
        "initialization": {"mode": "random_scratch"},
        "ml_surrogate": {
            "enabled": ml_enabled,
            "model_type": model_type,
            "n_estimators": 15,
            "warmup_generations": 3,
            "retrain_interval": 2,
            "pool_factor": 3,
            "local_search_ratio": 0.6,
            "ucb_beta": 0.25,
            "diversity_pick_ratio": 0.2,
            "max_archive_size": 500,
        },
        "fitness": {
            "aggregation": "geometric",
            "dap_normalization": "du_inverse",
        },
    }


def test_run_saeo_is_deterministic_from_scratch_and_trains_ml() -> None:
    cfg = _small_saeo_config(seed=101, crossover="cx", ml_enabled=True, model_type="extra_trees")
    res1 = run_ga(cfg)
    res2 = run_ga(cfg)

    assert validate_sbox(res1.best_sbox).is_valid is True
    assert res1.best_sbox == res2.best_sbox
    assert res1.best_fitness == res2.best_fitness
    assert len(res1.history) == 7  # gen 0..6

    # 100% from scratch: jarak byte ke AES sangat besar (> 230/256)
    assert int(res1.hamming_to_aes["byte_diff_count"]) > 230

    # ML Surrogate benar-benar dilatih & menyaring kandidat
    assert res1.ml_summary["enabled"] is True
    assert res1.ml_summary["model_type"] == "extra_trees"
    assert res1.ml_summary["retrain_count"] >= 1
    assert res1.ml_summary["candidates_screened_by_ml"] > 0
    assert res1.ml_summary["archive_size"] >= 30
    assert res1.ml_summary["final_validation"].get("val_mae") is not None

    # Elitism menjamin global_best_fitness non-decreasing
    gbest_series = [row["global_best_fitness"] for row in res1.history]
    assert gbest_series == sorted(gbest_series)


def test_run_ga_ablation_no_ml_and_saves_artifacts(tmp_path: Path) -> None:
    res = run_ga(_small_saeo_config(seed=202, crossover="pmx", ml_enabled=False))
    assert validate_sbox(res.best_sbox).is_valid is True
    assert res.ml_summary["enabled"] is False
    assert res.ml_summary["candidates_screened_by_ml"] == 0
    assert int(res.hamming_to_aes["byte_diff_count"]) > 230

    saved = save_ga_result(res, runs_dir=tmp_path / "runs", sbox_dir=tmp_path / "sbox")
    assert saved["summary"].exists()
    assert saved["history"].exists()
    assert saved["sbox"].exists()
