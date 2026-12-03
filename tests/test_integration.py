"""Integration test end-to-end: ML Surrogate GA -> Validasi -> 6 Metrik -> Modified AES-128 -> Image Round-Trip."""

from __future__ import annotations

import numpy as np

from src.ga_optimizer import run_ga
from src.image_metrics import calculate_image_metrics
from src.image_pipeline import (
    decrypt_image,
    derive_key_128,
    encrypt_image,
    image_data_from_array,
    verify_roundtrip_identical,
)
from src.modified_aes import ModifiedAES
from src.sbox_core import get_aes_sbox, inverse_sbox, validate_sbox
from src.sbox_metrics import evaluate_sbox


def test_end_to_end_ml_sbox_to_modified_aes_image_pipeline() -> None:
    """Menguji seluruh alur Fiko -> Rozi (ML Surrogate) -> Farhan -> Daffa secara terintegrasi."""
    cfg = {
        "experiment_name": "integration_e2e_saeo",
        "seed": 77,
        "ga": {
            "population_size": 12,
            "generations": 5,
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
            "warmup_generations": 3,
            "retrain_interval": 2,
            "pool_factor": 3,
            "local_search_ratio": 0.6,
            "ucb_beta": 0.25,
            "diversity_pick_ratio": 0.2,
            "max_archive_size": 500,
        },
        "fitness": {"aggregation": "geometric", "dap_normalization": "du_inverse"},
    }

    # 1. Rozi + Fiko: jalankan ML Surrogate-Assisted GA 100% from-scratch
    ga_res = run_ga(cfg)
    val = validate_sbox(ga_res.best_sbox)
    assert val.is_valid is True
    assert int(ga_res.hamming_to_aes["byte_diff_count"]) > 230
    assert ga_res.ml_summary["enabled"] is True
    assert ga_res.ml_summary["candidates_screened_by_ml"] > 0

    inv = inverse_sbox(ga_res.best_sbox)
    assert validate_sbox(inv).is_valid is True
    metrics = evaluate_sbox(ga_res.best_sbox, include_matrices=True)
    assert metrics["nl_vectorial"] == ga_res.best_metrics["nl_vectorial"]

    # 2. Farhan: uji block round-trip & perbedaan terhadap AES standar
    key = derive_key_128("2b7e151628aed2a6abf7158809cf4f3c")
    block = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    mod_cipher = ModifiedAES(ga_res.best_sbox)
    std_cipher = ModifiedAES(get_aes_sbox())
    ct_mod = mod_cipher.encrypt_block(block, key)
    assert mod_cipher.decrypt_block(ct_mod, key) == block
    assert ct_mod != std_cipher.encrypt_block(block, key)

    # 3. Daffa: enkripsi-dekripsi citra RGB & uji metrik statistik
    y, x = np.mgrid[0:32, 0:32]
    arr = np.stack([(x * 8) % 256, (y * 8) % 256, ((x + y) * 4) % 256], axis=2).astype(np.uint8)
    img = image_data_from_array(arr, mode="RGB", source_name="e2e_rgb")
    enc = encrypt_image(img, key=key, sbox=ga_res.best_sbox, sbox_name="ml_saeo_e2e")
    rec = decrypt_image(enc, key=key, sbox=ga_res.best_sbox)
    rt = verify_roundtrip_identical(img, rec)
    assert rt["identical"] is True
    assert rt["mse"] == 0.0

    im_metrics = calculate_image_metrics(img, enc, key=key, sbox=ga_res.best_sbox)
    assert 7.0 < im_metrics["entropy"]["cipher_preview"]["overall"] <= 8.0
    assert 95.0 <= im_metrics["npcr_uaci"]["overall_npcr"] <= 100.0
    assert 20.0 <= im_metrics["npcr_uaci"]["overall_uaci"] <= 45.0
