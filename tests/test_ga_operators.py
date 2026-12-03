"""Unit tests untuk src/fitness.py dan src/ga_operators.py (Pemilik: Rozi — 100% From-Scratch)."""

from __future__ import annotations

import random

import pytest

from src.fitness import compute_fitness, normalize_metrics
from src.ga_operators import (
    apply_crossover,
    apply_multi_swap,
    binary_tournament_selection,
    create_random_sbox,
    cycle_crossover,
    generate_local_swap_candidate,
    initialize_population_with_summary,
    is_valid_permutation,
    multi_swap_mutation,
    order_crossover,
    pmx_crossover,
    population_diversity,
)
from src.sbox_core import get_aes_sbox, get_alamsyah_sbox44, validate_sbox
from src.sbox_metrics import evaluate_sbox


def test_fitness_normalization_and_geometric_penalizes_weak_metric() -> None:
    aes_metrics = evaluate_sbox(get_aes_sbox(), include_matrices=False)
    s44_metrics = evaluate_sbox(get_alamsyah_sbox44(), include_matrices=False)

    f_aes = compute_fitness(aes_metrics)
    f_s44 = compute_fitness(s44_metrics)
    assert 0.8 < f_aes.fitness <= 1.0
    assert 0.8 < f_s44.fitness <= 1.0
    assert f_aes.q_dap == pytest.approx(1.0)

    weak_dap = dict(aes_metrics, du=12, dap=12 / 256.0)
    f_weak_dap = compute_fitness(weak_dap)
    assert f_weak_dap.q_dap == pytest.approx(4.0 / 12.0)
    assert f_weak_dap.fitness < f_aes.fitness

    unbalanced = dict(aes_metrics, nl_vectorial=10)
    f_geo = compute_fitness(unbalanced, {"aggregation": "geometric"})
    f_ari = compute_fitness(unbalanced, {"aggregation": "arithmetic"})
    assert f_geo.fitness < f_ari.fitness


def test_fitness_zero_handling_with_epsilon() -> None:
    identity_metrics = evaluate_sbox(list(range(256)), include_matrices=False)
    scores = normalize_metrics(identity_metrics)
    assert scores["nl"] == 0.0
    assert scores["lap"] == 0.0
    f_geo = compute_fitness(identity_metrics, {"aggregation": "geometric", "epsilon": 1e-6})
    assert 0.0 < f_geo.fitness < 0.05


def test_random_scratch_initialization_is_100pct_independent_of_aes() -> None:
    cfg = {
        "seed": 123,
        "ga": {"population_size": 30, "ensure_unique_initial": True},
        "initialization": {"mode": "random_scratch"},
    }
    pop, counts = initialize_population_with_summary(cfg)
    assert len(pop) == 30
    assert counts == {"random_scratch": 30}

    aes = get_aes_sbox()
    for ind in pop:
        assert validate_sbox(ind).is_valid is True
        diff = sum(1 for a, b in zip(ind, aes) if a != b)
        # Permutasi acak independen berbeda hampir seluruh 256 posisi dari AES (> 230 byte)
        assert diff > 230

    assert len({tuple(ind) for ind in pop}) == 30


def test_initialization_rejects_aes_seeded_modes() -> None:
    with pytest.raises(ValueError):
        initialize_population_with_summary(
            {"seed": 1, "ga": {"population_size": 10}, "initialization": {"mode": "hybrid_aes"}}
        )


def test_crossover_and_local_swap_preserve_permutations() -> None:
    rng = random.Random(99)
    p1 = create_random_sbox(rng)
    p2 = create_random_sbox(rng)

    for fn in (cycle_crossover, pmx_crossover, order_crossover):
        c1, c2 = fn(p1, p2, rng)
        assert is_valid_permutation(c1)
        assert is_valid_permutation(c2)
        assert validate_sbox(c1).is_valid
        assert validate_sbox(c2).is_valid

    for op_name in ("cx", "pmx", "ox"):
        c1, c2 = apply_crossover(op_name, p1, p2, crossover_prob=1.0, rng=rng)
        assert is_valid_permutation(c1)
        assert is_valid_permutation(c2)

    local = generate_local_swap_candidate(p1, rng, max_swaps=2)
    assert is_valid_permutation(local)
    assert local != p1


def test_multi_swap_mutation_preserves_permutation_and_respects_prob() -> None:
    rng = random.Random(7)
    base = create_random_sbox(rng)

    unchanged, did_mut = multi_swap_mutation(base, mutation_prob=0.0, mutation_strength=5, rng=rng)
    assert did_mut is False
    assert unchanged == base

    mutated, did_mut2 = multi_swap_mutation(base, mutation_prob=1.0, mutation_strength=5, rng=rng)
    assert did_mut2 is True
    assert is_valid_permutation(mutated)
    assert mutated != base


def test_binary_tournament_prefers_higher_fitness() -> None:
    rng = random.Random(1234)
    pop = [list(range(256)), list(reversed(range(256)))]
    fits = [0.2, 0.95]
    winner = binary_tournament_selection(pop, fits, rng, tournament_size=2)
    assert winner == pop[1]


def test_population_diversity_metrics() -> None:
    rng = random.Random(55)
    pop = [create_random_sbox(rng) for _ in range(10)]
    div = population_diversity(pop)
    assert div["population_size"] == 10
    assert div["unique_count"] == 10
    assert float(div["avg_byte_diff_aes"]) > 230
