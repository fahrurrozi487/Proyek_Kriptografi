"""CLI Runner End-to-End Proyek Kriptografi (Baseline Benchmark, Pilot ML-SAEO, Multi-Seed ML-SAEO, & Evaluasi Citra).

Pendekatan Konstruksi S-Box:
- 100% Machine Learning (Surrogate-Assisted Evolutionary Optimization / SAEO) dari nol (`random_scratch`).
- TANPA polinomial ireduksibel GF(2^8), TANPA matriks affine, dan TANPA seeding/variasi AES S-Box.
- AES Standard & Alamsyah S-box_44 HANYA dipakai sebagai benchmark eksternal pembanding evaluasi.

Penggunaan:
    .venv/bin/python main.py --step all
    .venv/bin/python main.py --step baseline
    .venv/bin/python main.py --step pilot --pilot-pop 30 --pilot-gen 50 --workers 2
    .venv/bin/python main.py --step multiseed --seeds 42 101 202 303 404 --pop 36 --gen 80 --workers 2
    .venv/bin/python main.py --step image
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.fitness import compute_fitness
from src.ga_optimizer import GAResult, load_ga_config, run_ga, save_ga_result
from src.image_metrics import (
    calculate_image_metrics,
    plot_adjacent_correlation_scatter,
    plot_histogram_comparison,
    plot_matrix_heatmap,
)
from src.image_pipeline import (
    decrypt_image,
    derive_key_128,
    encrypt_image,
    load_image,
    save_encrypted_package,
    verify_roundtrip_identical,
)
from src.sbox_core import (
    get_aes_sbox,
    get_alamsyah_sbox44,
    hamming_distance_sbox,
    load_sbox_json,
    save_sbox_json,
)
from src.sbox_metrics import evaluate_sbox

ROOT = Path(__file__).resolve().parent
CONFIG_DEFAULT = ROOT / "config" / "ga_config.yaml"
EXPERIMENTS_CONFIG_DIR = ROOT / "experiments" / "configs"
EXPERIMENTS_RUNS_DIR = ROOT / "experiments" / "runs"
OUTPUTS_SBOX_DIR = ROOT / "outputs" / "sbox"
OUTPUTS_CHARTS_DIR = ROOT / "outputs" / "charts"
OUTPUTS_ENC_DIR = ROOT / "outputs" / "encrypted_images"
OUTPUTS_REC_DIR = ROOT / "outputs" / "recovered_images"
DATA_IMAGES_DIR = ROOT / "data" / "images"


def _run_ga_worker(cfg: dict[str, Any]) -> GAResult:
    """Worker top-level untuk ProcessPoolExecutor (deterministik terhadap seed)."""
    return run_ga(cfg)


def step_baseline() -> None:
    """M1: Evaluasi benchmark eksternal AES Standard & Alamsyah S-box_44 (HANYA pembanding)."""
    print("=== [STEP: BASELINE] Evaluasi Benchmark Eksternal (AES Standard & Alamsyah S-box_44) ===")
    base_cfg = load_ga_config(CONFIG_DEFAULT)
    fit_cfg = base_cfg.get("fitness", {})

    benchmarks = [
        ("AES_Standard", get_aes_sbox()),
        ("Alamsyah_Sbox44", get_alamsyah_sbox44()),
    ]
    rows: list[dict[str, Any]] = []
    aes_ref = get_aes_sbox()

    OUTPUTS_SBOX_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, sbox in benchmarks:
        m = evaluate_sbox(sbox, include_matrices=True, validate=True)
        fit = compute_fitness(m, fit_cfg)
        hd = hamming_distance_sbox(sbox, aes_ref)

        save_sbox_json(
            sbox,
            OUTPUTS_SBOX_DIR / f"{name.lower()}.json",
            name=name,
            metadata={
                "role": "external_benchmark_only",
                "fitness_default": fit.to_dict(),
                "metrics": {
                    k: v for k, v in m.items() if k not in ("sac_matrix", "bic_sac_matrix")
                },
            },
        )
        fig_sac = plot_matrix_heatmap(
            m["sac_matrix"],
            title=f"SAC Matrix 8x8 — {name} (Mean={m['sac_mean']:.5f}, MAE={m['sac_mae']:.5f})",
            save_path=OUTPUTS_CHARTS_DIR / f"sac_heatmap_{name.lower()}.png",
        )
        plt.close(fig_sac)

        fig_bic = plot_matrix_heatmap(
            m["bic_sac_matrix"],
            title=f"BIC-SAC Matrix 8x8 — {name} (Mean={m['bic_sac_mean']:.5f}, MAE={m['bic_sac_mae']:.5f})",
            xlabel="Output Bit k (MSB → LSB)",
            ylabel="Output Bit j (MSB → LSB)",
            mask_diagonal=True,
            save_path=OUTPUTS_CHARTS_DIR / f"bicsac_heatmap_{name.lower()}.png",
        )
        plt.close(fig_bic)

        row = {
            "name": name,
            "nl_vectorial": m["nl_vectorial"],
            "nl_coord_min": m["nl_coord_min"],
            "nl_coord_mean": round(m["nl_coord_mean"], 4),
            "sac_mean": round(m["sac_mean"], 6),
            "sac_abs_dev": round(m["sac_abs_dev"], 6),
            "sac_mae": round(m["sac_mae"], 6),
            "sac_max_dev": round(m["sac_max_dev"], 6),
            "bic_nl_min": m["bic_nl_min"],
            "bic_nl_mean": round(m["bic_nl_mean"], 4),
            "bic_sac_mean": round(m["bic_sac_mean"], 6),
            "bic_sac_abs_dev": round(m["bic_sac_abs_dev"], 6),
            "bic_sac_mae": round(m["bic_sac_mae"], 6),
            "bic_sac_max_dev": round(m["bic_sac_max_dev"], 6),
            "lap": round(m["lap"], 6),
            "dap": round(m["dap"], 6),
            "du": m["du"],
            "paper_s": round(m["paper_s"], 6),
            "paper_sv": round(m["paper_sv"], 6),
            "fitness_geometric": round(fit.fitness, 6),
            "q_nl": round(fit.q_nl, 4),
            "q_sac": round(fit.q_sac, 4),
            "q_bic_nl": round(fit.q_bic_nl, 4),
            "q_bic_sac": round(fit.q_bic_sac, 4),
            "q_lap": round(fit.q_lap, 4),
            "q_dap": round(fit.q_dap, 4),
            "byte_diff_aes": hd["byte_diff_count"],
        }
        rows.append(row)
        print(
            f"  {name:16s} | NL={m['nl_vectorial']} SAC={m['sac_mean']:.5f} "
            f"BIC-NL={m['bic_nl_min']} BIC-SAC={m['bic_sac_mean']:.5f} "
            f"LAP={m['lap']:.4f} DAP={m['dap']:.6f}(DU={m['du']}) Fit={fit.fitness:.5f}"
        )

    csv_path = OUTPUTS_SBOX_DIR / "baseline_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Tersimpan: {csv_path}")


def _build_pilot_configs(pop_size: int, generations: int, seed: int) -> list[tuple[str, dict[str, Any]]]:
    """Menyusun matriks eksperimen pilot ML-SAEO (100% from-scratch, tanpa seeding AES)."""
    base = load_ga_config(CONFIG_DEFAULT)
    base["seed"] = seed
    base["ga"]["population_size"] = pop_size
    base["ga"]["generations"] = generations
    # Nonaktifkan Tahap 2 pada 16 varian ablasi Tahap 1 agar perbandingan anggaran evaluasi 100% setara
    base.setdefault("memetic_refinement", {})["enabled"] = False

    specs: list[tuple[str, str, dict[str, Any]]] = []

    def _make(group: str, name: str, overrides: dict[str, Any]) -> None:
        cfg = copy.deepcopy(base)
        cfg["experiment_name"] = f"pilot_{name}"
        for section, vals in overrides.items():
            if isinstance(vals, dict) and isinstance(cfg.get(section), dict):
                for k, v in vals.items():
                    cfg[section][k] = v
            else:
                cfg[section] = vals
        specs.append((group, name, cfg))

    # 1. Ablasi ML vs Non-ML, 3 model ML Tahap 1, & Arsitektur Penuh Tahap 1+2 (ML-MSAO)
    _make("ml_model", "pure_ga_no_ml", {"ml_surrogate": {"enabled": False}})
    _make("ml_model", "ml_extra_trees", {"ml_surrogate": {"enabled": True, "model_type": "extra_trees"}})
    _make("ml_model", "ml_random_forest", {"ml_surrogate": {"enabled": True, "model_type": "random_forest"}})
    _make("ml_model", "ml_mlp_neural", {"ml_surrogate": {"enabled": True, "model_type": "mlp"}})
    _make(
        "ml_model",
        "ml_msao_memetic",
        {
            "ml_surrogate": {"enabled": True, "model_type": "extra_trees"},
            "memetic_refinement": {
                "enabled": True,
                "swap_model_type": "ridge",
                "phase_a_evals": 14000,
                "phase_b_evals": 2500,
                "batch_size": 48,
                "prefer_zero_fp": True,
            },
        },
    )

    # 2. Perbandingan operator crossover pada ML-SAEO (CX vs PMX vs OX)
    _make("crossover", "cx", {"ga": {"crossover_operator": "cx"}})
    _make("crossover", "pmx", {"ga": {"crossover_operator": "pmx"}})
    _make("crossover", "ox", {"ga": {"crossover_operator": "ox"}})

    # 3. Perbandingan kekuatan mutasi multi-swap k in {1, 2, 5}
    for k in (1, 2, 5):
        _make("mutation_k", f"mut_k{k}", {"ga": {"mutation_strength": k}})

    # 4. Perbandingan eksplorasi UCB beta (0.0 = greedy, 0.25 = balanced, 0.50 = high exploration)
    _make("ucb_beta", "ucb_0.0", {"ml_surrogate": {"ucb_beta": 0.0}})
    _make("ucb_beta", "ucb_0.25", {"ml_surrogate": {"ucb_beta": 0.25}})
    _make("ucb_beta", "ucb_0.50", {"ml_surrogate": {"ucb_beta": 0.50}})

    # 5. Perbandingan agregasi fitness (Geometric vs Arithmetic vs Penalized Arithmetic)
    _make("fitness", "fit_geometric", {"fitness": {"aggregation": "geometric"}})
    _make("fitness", "fit_arithmetic", {"fitness": {"aggregation": "arithmetic"}})
    _make("fitness", "fit_penalized", {"fitness": {"aggregation": "penalized_arithmetic"}})

    return [(f"{g}:{n}", c) for g, n, c in specs]


def step_pilot(pop_size: int = 30, generations: int = 50, seed: int = 42, workers: int = 2) -> None:
    """M2 (Pilot): Ablasi ML vs Pure GA, perbandingan 3 model ML, CX/PMX/OX, mutation k, UCB & fitness."""
    print(f"=== [STEP: PILOT ML-SAEO] pop={pop_size}, gen={generations}, seed={seed}, workers={workers} ===")
    EXPERIMENTS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    pilot_specs = _build_pilot_configs(pop_size=pop_size, generations=generations, seed=seed)
    for _, cfg in pilot_specs:
        cfg_file = EXPERIMENTS_CONFIG_DIR / f"{cfg['experiment_name']}.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    results_map: dict[str, GAResult] = {}
    max_workers = max(1, min(workers, os.cpu_count() or 1, len(pilot_specs)))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_label = {
            executor.submit(_run_ga_worker, cfg): (label, cfg)
            for label, cfg in pilot_specs
        }
        for fut in as_completed(future_to_label):
            label, _ = future_to_label[fut]
            res = fut.result()
            results_map[label] = res
            save_ga_result(res, runs_dir=EXPERIMENTS_RUNS_DIR / "pilot")
            m = res.best_metrics
            val = res.ml_summary.get("final_validation", {})
            print(
                f"  [DONE] {label:28s} | Fit={res.best_fitness:.5f} "
                f"NL={m['nl_vectorial']}(c={m['nl_coord_mean']:.2f}) SAC={m['sac_mean']:.5f} "
                f"BIC-NL={m['bic_nl_min']} DU={m['du']} DiffAES={res.hamming_to_aes['byte_diff_count']}/256 "
                f"R2={val.get('val_r2')} Sp={val.get('val_spearman')} ({res.elapsed_seconds:.1f}s)"
            )

    rows: list[dict[str, Any]] = []
    for label, _ in pilot_specs:
        group, variant = label.split(":", 1)
        res = results_map[label]
        m = res.best_metrics
        val = res.ml_summary.get("final_validation", {})
        geo_comparable = compute_fitness(m, {"aggregation": "geometric"}).fitness
        rows.append(
            {
                "group": group,
                "variant": variant,
                "experiment_name": res.experiment_name,
                "ml_enabled": res.ml_summary.get("enabled"),
                "ml_model_type": res.ml_summary.get("model_type"),
                "seed": res.seed,
                "population_size": pop_size,
                "generations": generations,
                "objective_fitness": round(res.best_fitness, 6),
                "geometric_fitness_comparable": round(geo_comparable, 6),
                "nl_vectorial": m["nl_vectorial"],
                "nl_coord_mean": round(m["nl_coord_mean"], 4),
                "sac_mean": round(m["sac_mean"], 6),
                "sac_mae": round(m["sac_mae"], 6),
                "bic_nl_min": m["bic_nl_min"],
                "bic_nl_mean": round(m["bic_nl_mean"], 4),
                "bic_sac_mean": round(m["bic_sac_mean"], 6),
                "bic_sac_mae": round(m["bic_sac_mae"], 6),
                "lap": round(m["lap"], 6),
                "dap": round(m["dap"], 6),
                "du": m["du"],
                "paper_sv": round(m["paper_sv"], 6),
                "byte_diff_aes": res.hamming_to_aes["byte_diff_count"],
                "ml_val_r2": val.get("val_r2"),
                "ml_val_mae": val.get("val_mae"),
                "ml_val_spearman": val.get("val_spearman"),
                "candidates_screened_by_ml": res.ml_summary.get("candidates_screened_by_ml", 0),
                "total_evaluations": res.total_evaluations,
                "elapsed_seconds": res.elapsed_seconds,
            }
        )

    csv_path = EXPERIMENTS_RUNS_DIR / "pilot_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Tersimpan: {csv_path}")


def step_multiseed(
    seeds: list[int],
    pop_size: int = 36,
    generations: int = 80,
    model_type: str = "extra_trees",
    crossover_op: str = "cx",
    mutation_strength: int = 2,
    workers: int = 2,
) -> Path:
    """M2 (Final): Eksperimen multi-seed 100% from-scratch ML-SAEO & visualisasi diagnostik ML."""
    print(
        f"=== [STEP: MULTISEED ML-SAEO] seeds={seeds}, model={model_type}, pop={pop_size}, "
        f"gen={generations}, crossover={crossover_op}, mut_k={mutation_strength}, workers={workers} ==="
    )
    base = load_ga_config(CONFIG_DEFAULT)
    base["ga"]["population_size"] = pop_size
    base["ga"]["generations"] = generations
    base["ga"]["crossover_operator"] = crossover_op
    base["ga"]["mutation_strength"] = mutation_strength
    base["ml_surrogate"]["enabled"] = True
    base["ml_surrogate"]["model_type"] = model_type
    base.setdefault("memetic_refinement", {}).update(
        {
            "enabled": True,
            "swap_model_type": "ridge",
            "phase_a_evals": 22000,
            "phase_b_evals": 3500,
            "batch_size": 48,
            "prefer_zero_fp": True,
        }
    )

    run_configs: list[dict[str, Any]] = []
    for s in seeds:
        c = copy.deepcopy(base)
        c["experiment_name"] = f"final_msao_{model_type}_{crossover_op}"
        c["seed"] = s
        run_configs.append(c)

    EXPERIMENTS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_CONFIG_DIR / "final_multiseed_config.yaml").write_text(
        yaml.safe_dump(base, sort_keys=False),
        encoding="utf-8",
    )

    results: list[GAResult] = []
    max_workers = max(1, min(workers, os.cpu_count() or 1, len(run_configs)))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futs = [executor.submit(_run_ga_worker, cfg) for cfg in run_configs]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            save_ga_result(res, runs_dir=EXPERIMENTS_RUNS_DIR / "multiseed", sbox_dir=OUTPUTS_SBOX_DIR)
            m = res.best_metrics
            val = res.ml_summary.get("final_validation", {})
            print(
                f"  [DONE] seed={res.seed:4d} | Fit={res.best_fitness:.6f} "
                f"NL={m['nl_vectorial']}(c={m['nl_coord_mean']:.2f}) SAC={m['sac_mean']:.5f}(mae={m['sac_mae']:.4f}) "
                f"BIC-NL={m['bic_nl_min']} BIC-SAC={m['bic_sac_mean']:.5f} "
                f"LAP={m['lap']:.5f} DU={m['du']} FP={m['fixed_points']}/{m['opposite_fixed_points']} "
                f"DiffAES={res.hamming_to_aes['byte_diff_count']}/256 "
                f"Sp={val.get('val_spearman')} ({res.elapsed_seconds:.1f}s)"
            )

    results.sort(key=lambda r: r.seed)

    rows: list[dict[str, Any]] = []
    for res in results:
        m = res.best_metrics
        val = res.ml_summary.get("final_validation", {})
        rows.append(
            {
                "experiment_name": res.experiment_name,
                "ml_model_type": res.ml_summary.get("model_type"),
                "seed": res.seed,
                "best_fitness": round(res.best_fitness, 6),
                "q_nl": round(res.best_scores["nl"], 4),
                "q_sac": round(res.best_scores["sac"], 4),
                "q_bic_nl": round(res.best_scores["bic_nl"], 4),
                "q_bic_sac": round(res.best_scores["bic_sac"], 4),
                "q_lap": round(res.best_scores["lap"], 4),
                "q_dap": round(res.best_scores["dap"], 4),
                "nl_vectorial": m["nl_vectorial"],
                "nl_coord_min": m["nl_coord_min"],
                "nl_coord_mean": round(m["nl_coord_mean"], 4),
                "sac_mean": round(m["sac_mean"], 6),
                "sac_abs_dev": round(m["sac_abs_dev"], 6),
                "sac_mae": round(m["sac_mae"], 6),
                "sac_max_dev": round(m["sac_max_dev"], 6),
                "bic_nl_min": m["bic_nl_min"],
                "bic_nl_mean": round(m["bic_nl_mean"], 4),
                "bic_sac_mean": round(m["bic_sac_mean"], 6),
                "bic_sac_abs_dev": round(m["bic_sac_abs_dev"], 6),
                "bic_sac_mae": round(m["bic_sac_mae"], 6),
                "bic_sac_max_dev": round(m["bic_sac_max_dev"], 6),
                "lap": round(m["lap"], 6),
                "dap": round(m["dap"], 6),
                "du": m["du"],
                "paper_s": round(m["paper_s"], 6),
                "paper_sv": round(m["paper_sv"], 6),
                "fixed_points": m["fixed_points"],
                "opposite_fixed_points": m["opposite_fixed_points"],
                "cycle_count": m.get("cycle_count"),
                "byte_diff_aes": res.hamming_to_aes["byte_diff_count"],
                "bit_hamming_aes": res.hamming_to_aes["bit_hamming_distance"],
                "ml_val_r2": val.get("val_r2"),
                "ml_val_mae": val.get("val_mae"),
                "ml_val_rmse": val.get("val_rmse"),
                "ml_val_spearman": val.get("val_spearman"),
                "ml_swap_spearman": (
                    res.ml_summary.get("memetic_refinement", {})
                    .get("final_validation", {})
                    .get("val_spearman")
                ),
                "candidates_screened_by_ml": res.ml_summary.get("candidates_screened_by_ml", 0),
                "total_evaluations": res.total_evaluations,
                "elapsed_seconds": res.elapsed_seconds,
            }
        )

    ms_csv = EXPERIMENTS_RUNS_DIR / "multiseed_summary.csv"
    with ms_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_res = max(results, key=lambda r: r.best_fitness)
    best_meta = {
        "experiment_name": best_res.experiment_name,
        "method": "ML_Memetic_Surrogate_Assisted_Search_From_Scratch",
        "ml_model_type": best_res.ml_summary.get("model_type"),
        "seed": best_res.seed,
        "best_fitness": best_res.best_fitness,
        "best_scores": best_res.best_scores,
        "best_metrics": {
            k: v for k, v in best_res.best_metrics.items() if k not in ("sac_matrix", "bic_sac_matrix")
        },
        "hamming_to_aes": best_res.hamming_to_aes,
        "ml_summary": best_res.ml_summary,
        "config": best_res.config,
    }
    best_sbox_path = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    save_sbox_json(best_res.best_sbox, best_sbox_path, name=f"ML_MSAO_Best_Seed{best_res.seed}", metadata=best_meta)
    # Simpan juga salinan di best_ga_sbox.json agar kompatibel dengan skrip/referensi lama
    save_sbox_json(
        best_res.best_sbox,
        OUTPUTS_SBOX_DIR / "best_ga_sbox.json",
        name=f"ML_MSAO_Best_Seed{best_res.seed}",
        metadata=best_meta,
    )

    # 1. Grafik Konvergensi Multi-Seed + Kurva Belajar ML (Spearman/R2)
    OUTPUTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for res in results:
        gens = [h["generation"] for h in res.history]
        gbest = [h["global_best_fitness"] for h in res.history]
        ax1.plot(gens, gbest, label=f"Seed {res.seed} ({res.best_fitness:.4f})", alpha=0.88)

        ml_h = res.ml_summary.get("ml_history", [])
        if ml_h:
            ml_g = [x["generation"] for x in ml_h if x.get("val_spearman") is not None]
            ml_sp = [x["val_spearman"] for x in ml_h if x.get("val_spearman") is not None]
            ax2.plot(ml_g, ml_sp, marker="o", markersize=3, label=f"Seed {res.seed}", alpha=0.85)

    ax1.set_title("Konvergensi Fitness S-Box 100% From-Scratch (ML-SAEO)")
    ax1.set_xlabel("Generasi")
    ax1.set_ylabel("Global Best Fitness (Geometric Mean)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title(f"Kurva Validasi ML Surrogate ({model_type}) — Spearman ρ")
    ax2.set_xlabel("Generasi (Retrain Online)")
    ax2.set_ylabel("Validation Spearman Correlation")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUTS_CHARTS_DIR / "ml_multiseed_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Grafik Diagnostik Model ML Terbaik: Predicted vs Actual & Top-10 Feature Importances
    fig_ml, (mx1, mx2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    preds = best_res.ml_summary.get("val_predictions_sample", [])
    if preds:
        act = [p["actual"] for p in preds]
        prd = [p["predicted"] for p in preds]
        mx1.scatter(act, prd, alpha=0.7, color="#2563eb", edgecolors="white", linewidth=0.4)
        lo, hi = min(min(act), min(prd)), max(max(act), max(prd))
        mx1.plot([lo, hi], [lo, hi], "--", color="#dc2626", linewidth=1.2, label="Ideal (y = x)")
        val = best_res.ml_summary.get("final_validation", {})
        mx1.set_title(
            f"Validasi Hold-Out ML (Seed {best_res.seed}): "
            f"R²={val.get('val_r2')}, ρ={val.get('val_spearman')}"
        )
        mx1.set_xlabel("Fitness Aktual (6 Metrik Eksak)")
        mx1.set_ylabel("Fitness Prediksi Model ML")
        mx1.grid(True, alpha=0.3)
        mx1.legend()

    imp = best_res.ml_summary.get("top_feature_importances", {})
    if imp:
        f_names = list(imp.keys())[::-1]
        f_vals = [imp[k] for k in f_names]
        mx2.barh(f_names, f_vals, color="#0f766e", alpha=0.88)
        mx2.set_title(f"Top-10 Feature Importances ({model_type})")
        mx2.set_xlabel("Importance")
        mx2.grid(axis="x", alpha=0.3)

    fig_ml.tight_layout()
    fig_ml.savefig(OUTPUTS_CHARTS_DIR / "ml_surrogate_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(fig_ml)

    # 3. Heatmap SAC & BIC-SAC untuk Best ML S-Box
    bm = best_res.best_metrics
    fig_sac = plot_matrix_heatmap(
        bm["sac_matrix"],
        title=f"SAC Matrix 8x8 — Best ML-SAEO (Seed {best_res.seed}, Mean={bm['sac_mean']:.5f})",
        save_path=OUTPUTS_CHARTS_DIR / "sac_heatmap_best_ml.png",
    )
    plt.close(fig_sac)
    fig_bic = plot_matrix_heatmap(
        bm["bic_sac_matrix"],
        title=f"BIC-SAC Matrix 8x8 — Best ML-SAEO (Seed {best_res.seed}, Mean={bm['bic_sac_mean']:.5f})",
        xlabel="Output Bit k (MSB → LSB)",
        ylabel="Output Bit j (MSB → LSB)",
        mask_diagonal=True,
        save_path=OUTPUTS_CHARTS_DIR / "bicsac_heatmap_best_ml.png",
    )
    plt.close(fig_bic)

    print(f"  Multi-seed summary: {ms_csv}")
    print(f"  Best ML-SAEO S-Box (seed {best_res.seed}, fit={best_res.best_fitness:.6f}): {best_sbox_path}")
    return best_sbox_path


def step_image_evaluation() -> None:
    """M4: Enkripsi, dekripsi, verifikasi round-trip, & metrik citra (AES vs S-box_44 vs Best ML-SAEO)."""
    print("=== [STEP: IMAGE EVALUATION] Enkripsi-Dekripsi & Metrik Citra ===")
    if not DATA_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Folder citra uji tidak ditemukan: {DATA_IMAGES_DIR}")

    image_files = sorted(
        p for p in DATA_IMAGES_DIR.iterdir()
        if p.suffix.lower() in (".tiff", ".tif", ".png", ".jpg", ".jpeg", ".bmp")
    )
    if not image_files:
        raise FileNotFoundError(f"Tidak ada file citra di {DATA_IMAGES_DIR}.")

    sboxes: list[tuple[str, list[int]]] = [
        ("AES_Standard", get_aes_sbox()),
        ("Alamsyah_Sbox44", get_alamsyah_sbox44()),
    ]
    best_ml_path = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    if best_ml_path.exists():
        ml_sbox, _ = load_sbox_json(best_ml_path)
        sboxes.append(("ML_SAEO_Best", ml_sbox))
    else:
        print("  [PERINGATAN] outputs/sbox/best_ml_sbox.json belum ada; hanya mengevaluasi benchmark.")

    demo_key = derive_key_128("2b7e151628aed2a6abf7158809cf4f3c")
    fixed_iv_for_comparison = bytes.fromhex("000102030405060708090a0b0c0d0e0f")

    OUTPUTS_ENC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_REC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for img_path in image_files:
        img_data = load_image(img_path)
        for sbox_name, sbox in sboxes:
            enc = encrypt_image(
                img_data,
                key=demo_key,
                sbox=sbox,
                iv=fixed_iv_for_comparison,
                sbox_name=sbox_name,
            )
            recovered = decrypt_image(enc, key=demo_key, sbox=sbox)
            rt = verify_roundtrip_identical(img_data, recovered)
            if not rt["identical"]:
                raise RuntimeError(f"Round-trip GAGAL untuk {img_path.name} dengan {sbox_name}!")

            metrics = calculate_image_metrics(img_data, enc, key=demo_key, sbox=sbox)

            tag = f"{img_path.stem}_{sbox_name.lower()}"
            enc.preview_image.save(OUTPUTS_ENC_DIR / f"{tag}_cipher_preview.png")
            recovered.image.save(OUTPUTS_REC_DIR / f"{tag}_recovered.png")
            save_encrypted_package(enc, OUTPUTS_ENC_DIR / f"{tag}_package.json")

            fig_h = plot_histogram_comparison(
                metrics["histograms"]["original"],
                metrics["histograms"]["cipher_preview"],
                title=f"Histogram {img_path.name} ({img_data.mode}) — {sbox_name}",
                save_path=OUTPUTS_CHARTS_DIR / f"hist_{tag}.png",
            )
            plt.close(fig_h)

            fig_sc = plot_adjacent_correlation_scatter(
                img_data.pixel_array,
                enc.preview_array,
                title=f"Korelasi Piksel Bertetangga {img_path.name} — {sbox_name}",
                save_path=OUTPUTS_CHARTS_DIR / f"corr_scatter_{tag}.png",
            )
            plt.close(fig_sc)

            row = {
                "image": img_path.name,
                "mode": img_data.mode,
                "width": img_data.width,
                "height": img_data.height,
                "sbox_name": sbox_name,
                "roundtrip_identical": rt["identical"],
                "roundtrip_mse": rt["mse"],
                "entropy_original": round(metrics["entropy"]["original"]["overall"], 6),
                "entropy_cipher_preview": round(metrics["entropy"]["cipher_preview"]["overall"], 6),
                "entropy_cipher_full": round(metrics["entropy"]["cipher_full_bytes"], 6),
                "chi2_cipher_mean": round(metrics["chi_square"]["cipher_preview"]["mean_chi2"], 2),
                "chi2_pass_005": metrics["chi_square"]["cipher_preview"]["all_channels_pass"],
                "corr_orig_h": round(metrics["correlation"]["original"]["horizontal"], 5),
                "corr_cipher_h": round(metrics["correlation"]["cipher_preview"]["horizontal"], 5),
                "corr_cipher_v": round(metrics["correlation"]["cipher_preview"]["vertical"], 5),
                "corr_cipher_d": round(metrics["correlation"]["cipher_preview"]["diagonal"], 5),
                "npcr_overall_pct": round(metrics["npcr_uaci"]["overall_npcr"], 4),
                "uaci_overall_pct": round(metrics["npcr_uaci"]["overall_uaci"], 4),
                "pass_wu_npcr": metrics["npcr_uaci"]["pass_wu_npcr"],
                "pass_wu_uaci": metrics["npcr_uaci"]["pass_wu_uaci"],
                "key_1bit_npcr_pct": round(metrics["key_sensitivity_1bit"]["npcr_1bit_key"], 4),
                "key_1bit_uaci_pct": round(metrics["key_sensitivity_1bit"]["uaci_1bit_key"], 4),
                "npcr_full_ct_pct": round(metrics["npcr_uaci"]["full_ciphertext_npcr"], 4),
                "uaci_full_ct_pct": round(metrics["npcr_uaci"]["full_ciphertext_uaci"], 4),
                "encrypt_seconds": enc.elapsed_seconds,
            }
            rows.append(row)
            print(
                f"  {img_path.name:21s} | {sbox_name:16s} | RT=OK | "
                f"H_orig={row['entropy_original']:.4f} -> H_ct={row['entropy_cipher_preview']:.5f} | "
                f"NPCR={row['npcr_overall_pct']:.3f}% UACI={row['uaci_overall_pct']:.3f}% "
                f"({enc.elapsed_seconds:.3f}s)"
            )

    out_csv = ROOT / "outputs" / "image_metrics_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Tersimpan: {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner Proyek Kriptografi ML-SAEO S-Box & Modified AES-128")
    parser.add_argument(
        "--step",
        choices=["baseline", "pilot", "multiseed", "image", "all"],
        default="all",
        help="Tahap yang dijalankan.",
    )
    parser.add_argument("--pilot-pop", type=int, default=30)
    parser.add_argument("--pilot-gen", type=int, default=50)
    parser.add_argument("--pop", type=int, default=36)
    parser.add_argument("--gen", type=int, default=80)
    parser.add_argument("--model", choices=["extra_trees", "random_forest", "mlp"], default="extra_trees")
    parser.add_argument("--crossover", choices=["cx", "pmx", "ox"], default="cx")
    parser.add_argument("--mut-k", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.step in ("baseline", "all"):
        step_baseline()
    if args.step in ("pilot", "all"):
        step_pilot(pop_size=args.pilot_pop, generations=args.pilot_gen, seed=args.seeds[0], workers=args.workers)
    if args.step in ("multiseed", "all"):
        step_multiseed(
            seeds=args.seeds,
            pop_size=args.pop,
            generations=args.gen,
            model_type=args.model,
            crossover_op=args.crossover,
            mutation_strength=args.mut_k,
            workers=args.workers,
        )
    if args.step in ("image", "all"):
        step_image_evaluation()


if __name__ == "__main__":
    main()
