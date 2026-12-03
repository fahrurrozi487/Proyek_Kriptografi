"""Surrogate-Assisted Evolutionary Optimizer (Machine Learning + GA) untuk Konstruksi S-Box 8-bit.

Pemilik modul: Rozi (Machine Learning & Evolutionary Optimization).

Alur Machine Learning Surrogate-Assisted Optimization (100% from-scratch, tanpa AES/aljabar):
1. Inisialisasi populasi 100% acak murni (`random_scratch`) tanpa menyentuh AES S-Box.
2. Evaluasi eksak 6 metrik kriptografi pada generasi warm-up untuk membangun dataset arsip
   `(X = 28 fitur struktural/proksi, y = fitness gabungan)`.
3. Latih model Machine Learning (`ExtraTreesRegressor` / `RandomForestRegressor` / `MLPRegressor`)
   secara online dengan validasi hold-out 80/20 (mencatat R^2, MAE, RMSE, Spearman).
4. Di tiap generasi pasca warm-up, bangkitkan pool kandidat `pool_factor` kali lebih besar
   (gabungan crossover evolusioner + eksploitasi lokal 1-2 swap), saring dengan akuisisi
   Upper Confidence Bound (`UCB = pred_mean + beta * pred_std`), lalu evaluasi eksak hanya
   kandidat teratas dan tambahkan ke arsip pelatihan ML!
5. Mendukung toggle `ml_surrogate.enabled = false` untuk eksperimen ablasi adil melawan
   Pure GA tanpa ML pada anggaran evaluasi eksak yang setara.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from src.fitness import FitnessResult, compute_fitness
from src.ga_operators import (
    apply_crossover,
    binary_tournament_selection,
    generate_local_swap_candidate,
    initialize_population_with_summary,
    is_valid_permutation,
    multi_swap_mutation,
    population_diversity,
)
from src.ml_memetic import run_ml_memetic_refinement
from src.ml_surrogate import (
    FEATURE_NAMES,
    SBoxSurrogateModel,
    extract_sbox_features_batch,
)
from src.sbox_core import (
    ensure_valid_sbox,
    get_aes_sbox,
    hamming_distance_sbox,
    save_sbox_json,
)
from src.sbox_metrics import evaluate_sbox

EvaluatorFn = Callable[[list[int]], dict[str, Any]]
ProgressCallback = Callable[[int, int, dict[str, Any]], None]


@dataclass
class GAResult:
    """Keluaran terstruktur dari satu run ML Surrogate-Assisted GA (atau Pure GA ablasi)."""

    experiment_name: str
    best_sbox: list[int]
    best_fitness: float
    best_metrics: dict[str, Any]
    best_scores: dict[str, float]
    hamming_to_aes: dict[str, float | int]
    history: list[dict[str, Any]]
    population_summary: dict[str, Any]
    config: dict[str, Any]
    seed: int
    elapsed_seconds: float
    total_evaluations: int
    cache_hits: int
    ml_summary: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "seed": self.seed,
            "best_fitness": self.best_fitness,
            "best_scores": self.best_scores,
            "best_metrics": {
                k: v
                for k, v in self.best_metrics.items()
                if k not in ("sac_matrix", "bic_sac_matrix", "coord_nl_values", "bic_nl_values")
            },
            "hamming_to_aes": self.hamming_to_aes,
            "population_summary": self.population_summary,
            "ml_summary": self.ml_summary,
            "elapsed_seconds": self.elapsed_seconds,
            "total_evaluations": self.total_evaluations,
            "cache_hits": self.cache_hits,
            "config": self.config,
            "best_sbox": self.best_sbox,
        }


def load_ga_config(config_path: str | Path) -> dict[str, Any]:
    """Memuat konfigurasi eksperimen dari file YAML."""
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Konfigurasi YAML di {path} harus berupa mapping.")
    return data


def _default_fast_evaluator(sbox: list[int]) -> dict[str, Any]:
    return evaluate_sbox(sbox, include_matrices=False, validate=False)


def run_ga(
    config: dict[str, Any],
    evaluator: EvaluatorFn | None = None,
    progress_callback: ProgressCallback | None = None,
) -> GAResult:
    """Menjalankan satu eksperimen ML Surrogate-Assisted GA (atau Pure GA jika ml_surrogate.enabled=False)."""
    cfg = copy.deepcopy(config)
    exp_name = str(cfg.get("experiment_name", "saeo_run"))
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)

    ga_cfg = cfg.get("ga", {})
    pop_size = int(ga_cfg.get("population_size", 40))
    generations = int(ga_cfg.get("generations", 80))
    crossover_op = str(ga_cfg.get("crossover_operator", "cx")).lower()
    crossover_prob = float(ga_cfg.get("crossover_prob", 0.8))
    mutation_prob = float(ga_cfg.get("mutation_prob", 0.3))
    mutation_strength = int(ga_cfg.get("mutation_strength", 2))
    tournament_size = int(ga_cfg.get("tournament_size", 2))
    elitism_count = int(ga_cfg.get("elitism_count", 4))

    ml_cfg = cfg.get("ml_surrogate", {})
    ml_enabled = bool(ml_cfg.get("enabled", True))
    ml_model_type = str(ml_cfg.get("model_type", "extra_trees")).lower()
    ml_n_estimators = int(ml_cfg.get("n_estimators", 80))
    ml_warmup_gens = int(ml_cfg.get("warmup_generations", 4))
    ml_retrain_interval = max(1, int(ml_cfg.get("retrain_interval", 4)))
    ml_pool_factor = max(2, int(ml_cfg.get("pool_factor", 5)))
    ml_local_ratio = float(ml_cfg.get("local_search_ratio", 0.65))
    ml_ucb_beta = float(ml_cfg.get("ucb_beta", 0.25))
    ml_div_ratio = float(ml_cfg.get("diversity_pick_ratio", 0.15))
    ml_max_archive = int(ml_cfg.get("max_archive_size", 2500))

    if elitism_count < 0 or elitism_count >= pop_size:
        raise ValueError(f"elitism_count ({elitism_count}) harus dalam rentang [0, {pop_size - 1}].")
    if generations < 0:
        raise ValueError(f"generations harus >= 0, diterima {generations}.")

    fitness_cfg = cfg.get("fitness", {})
    eval_fn = evaluator or _default_fast_evaluator
    # AES S-Box hanya dipakai sebagai pengukur jarak eksternal di log (TIDAK pernah dipakai untuk inisialisasi/pencarian!)
    aes_benchmark_only = get_aes_sbox()

    start_time = time.perf_counter()

    eval_cache: dict[tuple[int, ...], tuple[dict[str, Any], FitnessResult]] = {}
    stats = {"total_evaluations": 0, "cache_hits": 0, "candidates_screened_by_ml": 0}

    # Arsip pelatihan ML online: simpan pasangan unik (fitur 28-dim, true_fitness)
    archive_keys: set[tuple[int, ...]] = set()
    archive_X: list[np.ndarray] = []
    archive_y: list[float] = []
    surrogate = (
        SBoxSurrogateModel(
            model_type=ml_model_type,
            n_estimators=ml_n_estimators,
            random_state=seed,
        )
        if ml_enabled
        else None
    )
    ml_history: list[dict[str, Any]] = []
    retrain_counter = 0

    def _add_to_archive(ind: list[int], fit_val: float, precomputed_feat: np.ndarray | None = None) -> None:
        if not ml_enabled:
            return
        k = tuple(ind)
        if k in archive_keys:
            return
        archive_keys.add(k)
        feat = precomputed_feat if precomputed_feat is not None else extract_sbox_features_batch([ind])[0]
        archive_X.append(feat)
        archive_y.append(float(fit_val))

    def _eval_individual(
        ind: list[int],
        precomputed_feat: np.ndarray | None = None,
    ) -> tuple[dict[str, Any], FitnessResult]:
        key = tuple(ind)
        cached = eval_cache.get(key)
        if cached is not None:
            stats["cache_hits"] += 1
            return cached
        metrics = eval_fn(ind)
        fit_res = compute_fitness(metrics, fitness_cfg)
        stats["total_evaluations"] += 1
        eval_cache[key] = (metrics, fit_res)
        _add_to_archive(ind, fit_res.fitness, precomputed_feat=precomputed_feat)
        return metrics, fit_res

    def _maybe_retrain_surrogate(gen_idx: int) -> dict[str, Any] | None:
        nonlocal retrain_counter
        if surrogate is None or len(archive_y) < 30:
            return None
        # Pilih maksimum ml_max_archive sampel (gabungan 40% terbaik + 60% terbaru agar tajam di puncak & terkalibrasi)
        n_arch = len(archive_y)
        if n_arch <= ml_max_archive:
            X_fit = np.vstack(archive_X)
            y_fit = np.asarray(archive_y, dtype=np.float64)
        else:
            top_k = int(ml_max_archive * 0.4)
            recent_k = ml_max_archive - top_k
            y_all = np.asarray(archive_y, dtype=np.float64)
            top_idx = np.argsort(y_all)[-top_k:]
            recent_idx = np.arange(n_arch - recent_k, n_arch)
            sel_idx = np.unique(np.concatenate([top_idx, recent_idx]))
            X_fit = np.vstack([archive_X[i] for i in sel_idx])
            y_fit = y_all[sel_idx]

        val = surrogate.fit(X_fit, y_fit, retrain_step=retrain_counter)
        retrain_counter += 1
        rec_ml = {"generation": gen_idx, "archive_size": n_arch, **val}
        ml_history.append(rec_ml)
        return rec_ml

    # 1. Inisialisasi populasi 100% acak murni (from-scratch)
    population, init_group_counts = initialize_population_with_summary(cfg, rng=rng)
    for ind in population:
        ensure_valid_sbox(ind)

    # 2. Evaluasi generasi 0
    init_feats = extract_sbox_features_batch(population) if ml_enabled else None
    evaluated = [
        _eval_individual(ind, precomputed_feat=(init_feats[i] if init_feats is not None else None))
        for i, ind in enumerate(population)
    ]
    fitness_vals = [f.fitness for _, f in evaluated]

    history: list[dict[str, Any]] = []
    global_best_sbox: list[int] = []
    global_best_fit: float = -1.0
    global_best_metrics: dict[str, Any] = {}
    global_best_scores: dict[str, float] = {}

    def _record_generation(gen_idx: int) -> dict[str, Any]:
        nonlocal global_best_sbox, global_best_fit, global_best_metrics, global_best_scores

        best_idx = max(range(len(population)), key=lambda i: fitness_vals[i])
        best_ind = population[best_idx]
        best_m, best_f = evaluated[best_idx]

        if best_f.fitness > global_best_fit:
            global_best_fit = best_f.fitness
            global_best_sbox = list(best_ind)
            global_best_metrics = dict(best_m)
            global_best_scores = best_f.scores_dict

        mean_fit = sum(fitness_vals) / len(fitness_vals)
        var_fit = sum((x - mean_fit) ** 2 for x in fitness_vals) / len(fitness_vals)
        std_fit = math.sqrt(var_fit)
        div = population_diversity(population, reference_sbox=aes_benchmark_only)
        best_byte_diff_aes = sum(1 for a, b in zip(best_ind, aes_benchmark_only) if a != b)

        last_val_r2 = surrogate.last_validation.get("val_r2") if (surrogate and surrogate.is_fitted) else None
        last_val_sp = surrogate.last_validation.get("val_spearman") if (surrogate and surrogate.is_fitted) else None

        rec = {
            "generation": gen_idx,
            "best_fitness": round(best_f.fitness, 6),
            "global_best_fitness": round(global_best_fit, 6),
            "mean_fitness": round(mean_fit, 6),
            "std_fitness": round(std_fit, 6),
            "unique_count": div["unique_count"],
            "unique_ratio": round(float(div["unique_ratio"]), 4),
            "avg_byte_diff_aes": round(float(div["avg_byte_diff_aes"]), 2),
            "pairwise_byte_diversity": round(float(div["pairwise_byte_diversity"]), 2),
            "best_byte_diff_aes": best_byte_diff_aes,
            "best_nl_vectorial": int(best_m["nl_vectorial"]),
            "best_nl_coord_mean": round(float(best_m["nl_coord_mean"]), 4),
            "best_sac_mean": round(float(best_m["sac_mean"]), 6),
            "best_sac_mae": round(float(best_m["sac_mae"]), 6),
            "best_bic_nl_min": int(best_m["bic_nl_min"]),
            "best_bic_sac_mean": round(float(best_m["bic_sac_mean"]), 6),
            "best_bic_sac_mae": round(float(best_m["bic_sac_mae"]), 6),
            "best_lap": round(float(best_m["lap"]), 6),
            "best_dap": round(float(best_m["dap"]), 6),
            "best_du": int(best_m["du"]),
            "best_paper_sv": round(float(best_m["paper_sv"]), 6),
            "ml_val_r2": last_val_r2,
            "ml_val_spearman": last_val_sp,
            "ml_archive_size": len(archive_y),
        }
        history.append(rec)
        if progress_callback is not None:
            progress_callback(gen_idx, generations, rec)
        return rec

    _record_generation(0)

    def _make_offspring_pool(
        cur_pop: list[list[int]],
        cur_fits: list[float],
        target_pool_size: int,
        use_local_mix: bool,
        existing_keys: set[tuple[int, ...]],
    ) -> list[list[int]]:
        """Membangkitkan sekumpulan kandidat unik (crossover + mutasi + tetangga lokal swap di sekitar elite)."""
        pool: list[list[int]] = []
        pool_seen = set(existing_keys)
        ranked = sorted(range(len(cur_pop)), key=lambda i: cur_fits[i], reverse=True)
        top_elites = [cur_pop[i] for i in ranked[: max(3, min(6, len(cur_pop)))]]

        attempts = 0
        max_attempts = target_pool_size * 6
        while len(pool) < target_pool_size and attempts < max_attempts:
            attempts += 1
            if use_local_mix and rng.random() < ml_local_ratio:
                base_parent = rng.choice(top_elites)
                # 70% 1-swap halus (presisi naik bukit), 30% 2..k swap (lompatan lokal)
                max_k = 1 if rng.random() < 0.7 else max(2, mutation_strength)
                cand = generate_local_swap_candidate(base_parent, rng, max_swaps=max_k)
                cands = [cand]
            else:
                p1 = binary_tournament_selection(cur_pop, cur_fits, rng, tournament_size)
                p2 = binary_tournament_selection(cur_pop, cur_fits, rng, tournament_size)
                c1, c2 = apply_crossover(crossover_op, p1, p2, crossover_prob, rng)
                c1, _ = multi_swap_mutation(c1, mutation_prob, mutation_strength, rng)
                c2, _ = multi_swap_mutation(c2, mutation_prob, mutation_strength, rng)
                cands = [c1, c2]

            for c in cands:
                if not is_valid_permutation(c):
                    raise RuntimeError("Operator menghasilkan offspring permutasi tidak valid!")
                tk = tuple(c)
                if tk in pool_seen:
                    continue
                pool_seen.add(tk)
                pool.append(c)
                if len(pool) >= target_pool_size:
                    break
        return pool

    # 3. Loop evolusi generasi 1..generations menggunakan (mu + lambda) Surrogate-Assisted Selection
    for gen in range(1, generations + 1):
        # Retrain ML Surrogate secara online sesudah warm-up
        if ml_enabled and gen >= ml_warmup_gens:
            if (surrogate is not None and not surrogate.is_fitted) or (
                (gen - ml_warmup_gens) % ml_retrain_interval == 0
            ):
                _maybe_retrain_surrogate(gen)

        offspring_budget = max(2, pop_size - elitism_count)
        use_ml_screening = bool(ml_enabled and surrogate is not None and surrogate.is_fitted and gen >= ml_warmup_gens)

        offspring: list[list[int]] = []
        offspring_feats: list[np.ndarray | None] = []
        known_keys = set(eval_cache.keys())

        if use_ml_screening:
            pool_size = offspring_budget * ml_pool_factor
            pool = _make_offspring_pool(
                population,
                fitness_vals,
                target_pool_size=pool_size,
                use_local_mix=True,
                existing_keys=known_keys,
            )
            if pool:
                X_pool = extract_sbox_features_batch(pool)
                ucb_scores, _, _ = surrogate.score_candidates(X_pool, ucb_beta=ml_ucb_beta)
                stats["candidates_screened_by_ml"] += len(pool)

                n_div = min(len(pool), max(1, int(offspring_budget * ml_div_ratio)))
                n_ucb = min(len(pool), max(0, offspring_budget - n_div))
                order = np.argsort(ucb_scores)[::-1]
                chosen_idx = list(order[:n_ucb])
                remaining = list(order[n_ucb:])
                if remaining and n_div > 0:
                    chosen_idx.extend(rng.sample(remaining, min(n_div, len(remaining))))

                for ci in chosen_idx[:offspring_budget]:
                    offspring.append(pool[int(ci)])
                    offspring_feats.append(X_pool[int(ci)])

        # Isi sisa slot offspring (saat warm-up atau mode ablasi Pure GA tanpa ML)
        if len(offspring) < offspring_budget:
            extra = _make_offspring_pool(
                population,
                fitness_vals,
                target_pool_size=offspring_budget - len(offspring),
                use_local_mix=ml_enabled,
                existing_keys=known_keys | {tuple(c) for c in offspring},
            )
            for c in extra:
                offspring.append(c)
                offspring_feats.append(None)

        if ml_enabled and offspring:
            missing_idx = [i for i, f in enumerate(offspring_feats) if f is None]
            if missing_idx:
                batch_f = extract_sbox_features_batch([offspring[i] for i in missing_idx])
                for bi, pi in enumerate(missing_idx):
                    offspring_feats[pi] = batch_f[bi]

        offspring_eval = [
            _eval_individual(ind, precomputed_feat=offspring_feats[i])
            for i, ind in enumerate(offspring)
        ]

        # (mu + lambda) elitist selection: gabungkan populasi lama & offspring baru, pilih top pop_size unik
        combined_pop = list(population) + offspring
        combined_eval = list(evaluated) + offspring_eval
        combined_fits = [f.fitness for _, f in combined_eval]

        ranked_combined = sorted(range(len(combined_pop)), key=lambda i: combined_fits[i], reverse=True)
        next_pop: list[list[int]] = []
        next_eval: list[tuple[dict[str, Any], FitnessResult]] = []
        seen_next: set[tuple[int, ...]] = set()
        for idx in ranked_combined:
            ind = combined_pop[idx]
            tk = tuple(ind)
            if tk in seen_next:
                continue
            seen_next.add(tk)
            next_pop.append(list(ind))
            next_eval.append(combined_eval[idx])
            if len(next_pop) >= pop_size:
                break

        population = next_pop
        evaluated = next_eval
        fitness_vals = [f.fitness for _, f in evaluated]
        _record_generation(gen)

    # Pelatihan evaluasi final model ML pada seluruh arsip di akhir run Tahap 1
    if ml_enabled and surrogate is not None and len(archive_y) >= 30:
        _maybe_retrain_surrogate(generations)

    # Tahap 2 (opsional): ML-Guided Memetic Spectral & Multi-Objective Refinement (ML-SwapNet)
    mem_cfg = cfg.get("memetic_refinement", {})
    mem_enabled = bool(mem_cfg.get("enabled", False)) and ml_enabled
    mem_summary: dict[str, Any] = {"enabled": False}
    if mem_enabled:
        mem_res = run_ml_memetic_refinement(
            global_best_sbox,
            seed=seed,
            fitness_cfg=fitness_cfg,
            phase_a_evals=int(mem_cfg.get("phase_a_evals", 18000)),
            phase_b_evals=int(mem_cfg.get("phase_b_evals", 2500)),
            batch_size=int(mem_cfg.get("batch_size", 48)),
            swap_model_type=str(mem_cfg.get("swap_model_type", "ridge")),
            prefer_zero_fp=bool(mem_cfg.get("prefer_zero_fp", True)),
        )
        mem_summary = mem_res.ml_swap_summary
        stats["candidates_screened_by_ml"] += mem_res.candidates_screened
        if mem_res.best_fitness > global_best_fit:
            global_best_fit = mem_res.best_fitness
            global_best_sbox = list(mem_res.best_sbox)
            global_best_metrics = dict(mem_res.best_metrics)
            global_best_scores = dict(mem_res.best_scores)
            # Perbarui entri generasi terakhir pada history agar grafik konvergensi mencerminkan lompatan Tahap 2
            if history:
                history[-1]["global_best_fitness"] = round(global_best_fit, 6)
                history[-1]["best_fitness"] = round(global_best_fit, 6)
                history[-1]["best_nl_vectorial"] = int(global_best_metrics["nl_vectorial"])
                history[-1]["best_nl_coord_mean"] = round(float(global_best_metrics["nl_coord_mean"]), 4)
                history[-1]["best_sac_mean"] = round(float(global_best_metrics["sac_mean"]), 6)
                history[-1]["best_sac_mae"] = round(float(global_best_metrics["sac_mae"]), 6)
                history[-1]["best_bic_nl_min"] = int(global_best_metrics["bic_nl_min"])
                history[-1]["best_bic_sac_mean"] = round(float(global_best_metrics["bic_sac_mean"]), 6)
                history[-1]["best_bic_sac_mae"] = round(float(global_best_metrics["bic_sac_mae"]), 6)
                history[-1]["best_lap"] = round(float(global_best_metrics["lap"]), 6)
                history[-1]["best_dap"] = round(float(global_best_metrics["dap"]), 6)
                history[-1]["best_du"] = int(global_best_metrics["du"])
                history[-1]["best_paper_sv"] = round(float(global_best_metrics["paper_sv"]), 6)

    elapsed = time.perf_counter() - start_time

    ensure_valid_sbox(global_best_sbox)
    full_best_metrics = evaluate_sbox(global_best_sbox, include_matrices=True, validate=True)
    full_best_fit = compute_fitness(full_best_metrics, fitness_cfg)
    hamming_aes = hamming_distance_sbox(global_best_sbox, aes_benchmark_only)
    final_div = population_diversity(population, reference_sbox=aes_benchmark_only)

    pop_summary = {
        "initialization_mode": "random_scratch",
        "initial_group_counts": init_group_counts,
        "initial_unique_count": history[0]["unique_count"],
        "final_unique_count": final_div["unique_count"],
        "final_unique_ratio": round(float(final_div["unique_ratio"]), 4),
        "final_avg_byte_diff_aes": round(float(final_div["avg_byte_diff_aes"]), 2),
        "final_pairwise_byte_diversity": round(float(final_div["pairwise_byte_diversity"]), 2),
    }

    top_imp: dict[str, float] = {}
    if surrogate is not None and surrogate.feature_importances:
        top_imp = dict(
            sorted(surrogate.feature_importances.items(), key=lambda kv: kv[1], reverse=True)[:10]
        )

    ml_summary: dict[str, Any] = {
        "enabled": ml_enabled,
        "model_type": ml_model_type if ml_enabled else "none",
        "num_features": len(FEATURE_NAMES),
        "archive_size": len(archive_y),
        "candidates_screened_by_ml": stats["candidates_screened_by_ml"],
        "retrain_count": retrain_counter,
        "final_validation": surrogate.last_validation if (surrogate and surrogate.is_fitted) else {},
        "top_feature_importances": top_imp,
        "ml_history": ml_history,
        "val_predictions_sample": surrogate.val_predictions_sample if surrogate else [],
        "memetic_refinement": mem_summary,
    }

    return GAResult(
        experiment_name=exp_name,
        best_sbox=global_best_sbox,
        best_fitness=full_best_fit.fitness,
        best_metrics=full_best_metrics,
        best_scores=full_best_fit.scores_dict,
        hamming_to_aes=hamming_aes,
        history=history,
        population_summary=pop_summary,
        config=cfg,
        seed=seed,
        elapsed_seconds=round(elapsed, 3),
        total_evaluations=stats["total_evaluations"],
        cache_hits=stats["cache_hits"],
        ml_summary=ml_summary,
    )


def save_ga_result(
    result: GAResult,
    runs_dir: str | Path,
    sbox_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Menyimpan artefak satu run: summary JSON (termasuk metrik ML), history CSV, dan S-Box JSON."""
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)
    stem = f"{result.experiment_name}_seed{result.seed}"

    summary_file = runs_path / f"{stem}_summary.json"
    summary_file.write_text(
        json.dumps(result.to_summary_dict(), indent=2),
        encoding="utf-8",
    )

    history_file = runs_path / f"{stem}_history.csv"
    if result.history:
        fieldnames = list(result.history[0].keys())
        with history_file.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(result.history)

    saved: dict[str, Path] = {"summary": summary_file, "history": history_file}
    if sbox_dir is not None:
        sbox_file = Path(sbox_dir) / f"{stem}_sbox.json"
        save_sbox_json(
            result.best_sbox,
            sbox_file,
            name=stem,
            metadata={
                "experiment_name": result.experiment_name,
                "seed": result.seed,
                "method": "ML_Surrogate_Assisted_GA" if result.ml_summary.get("enabled") else "Pure_GA",
                "ml_model_type": result.ml_summary.get("model_type"),
                "ml_validation": result.ml_summary.get("final_validation"),
                "best_fitness": result.best_fitness,
                "best_scores": result.best_scores,
                "best_metrics": {
                    k: v
                    for k, v in result.best_metrics.items()
                    if k not in ("sac_matrix", "bic_sac_matrix")
                },
                "hamming_to_aes": result.hamming_to_aes,
                "elapsed_seconds": result.elapsed_seconds,
            },
        )
        saved["sbox"] = sbox_file
    return saved
