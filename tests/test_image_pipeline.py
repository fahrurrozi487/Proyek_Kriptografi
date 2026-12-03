"""Unit tests untuk src/image_pipeline.py dan src/image_metrics.py (Pemilik: Daffa)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.image_metrics import (
    calculate_image_metrics,
    compute_shannon_entropy,
    plot_histogram_comparison,
    plot_matrix_heatmap,
)
from src.image_pipeline import (
    decrypt_image,
    derive_key_128,
    encrypt_image,
    image_data_from_array,
    load_encrypted_package,
    load_image,
    save_encrypted_package,
    verify_roundtrip_identical,
)
from src.sbox_core import get_aes_sbox, get_alamsyah_sbox44
from src.sbox_metrics import evaluate_sbox


def _make_sample_array(mode: str, height: int = 32, width: int = 32) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    if mode == "L":
        return ((x * 5 + y * 3) % 256).astype(np.uint8)
    if mode == "RGB":
        r = ((x * 7 + y * 2) % 256).astype(np.uint8)
        g = ((x * 3 + y * 9) % 256).astype(np.uint8)
        b = (((x ^ y) * 11) % 256).astype(np.uint8)
        return np.stack([r, g, b], axis=2)
    if mode == "RGBA":
        rgb = _make_sample_array("RGB", height, width)
        a = np.full((height, width, 1), 255, dtype=np.uint8)
        return np.concatenate([rgb, a], axis=2)
    raise ValueError(mode)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_image_roundtrip_bit_exact_all_modes(mode: str, tmp_path: Path) -> None:
    arr = _make_sample_array(mode, height=32, width=40)
    img_data = image_data_from_array(arr, mode=mode, source_name=f"test_{mode}.png")
    key = derive_key_128("2b7e151628aed2a6abf7158809cf4f3c")
    sbox = get_alamsyah_sbox44()

    enc = encrypt_image(img_data, key=key, sbox=sbox, sbox_name="alamsyah_sbox44")
    # Ciphertext penuh menyertakan padding PKCS#7 sehingga selalu > plaintext_len
    assert len(enc.ciphertext) > enc.plaintext_len
    assert len(enc.ciphertext) % 16 == 0
    assert len(enc.iv) == 16
    assert enc.preview_array.shape == arr.shape

    # Simpan & muat kembali paket terenkripsi lalu dekripsi
    pkg_path = save_encrypted_package(enc, tmp_path / f"enc_{mode}.json")
    loaded_enc = load_encrypted_package(pkg_path)
    recovered = decrypt_image(loaded_enc, key=key, sbox=sbox)

    check = verify_roundtrip_identical(img_data, recovered)
    assert check["identical"] is True
    assert check["mse"] == 0.0
    assert check["max_abs_diff"] == 0


def test_load_image_from_file_tiff_and_png(tmp_path: Path) -> None:
    arr = _make_sample_array("RGB", height=24, width=24)
    img_data = image_data_from_array(arr, mode="RGB")
    tiff_path = tmp_path / "sample.tiff"
    img_data.image.save(tiff_path)

    loaded = load_image(tiff_path)
    assert loaded.width == 24
    assert loaded.height == 24
    assert loaded.mode == "RGB"
    assert np.array_equal(loaded.pixel_array, arr)


def test_image_metrics_entropy_npcr_uaci_and_plots(tmp_path: Path) -> None:
    arr = _make_sample_array("RGB", height=48, width=48)
    img_data = image_data_from_array(arr, mode="RGB", source_name="synthetic_rgb")
    key = derive_key_128("kunci-eksperimen-kelas")
    sbox = get_aes_sbox()

    enc = encrypt_image(img_data, key=key, sbox=sbox, sbox_name="aes_standard")
    metrics = calculate_image_metrics(img_data, enc, key=key, sbox=sbox)

    # Entropy ciphertext 8-bit terenkripsi mendekati 8.0 (jauh di atas 7.5)
    assert 7.5 < metrics["entropy"]["cipher_preview"]["overall"] <= 8.0
    assert 7.5 < metrics["entropy"]["cipher_full_bytes"] <= 8.0
    # NPCR CBC setelah 1-pixel flip di (0, 0) berpropagasi ke seluruh citra (> 98%)
    assert 98.0 <= metrics["npcr_uaci"]["overall_npcr"] <= 100.0
    assert 25.0 <= metrics["npcr_uaci"]["overall_uaci"] <= 42.0
    assert set(metrics["npcr_uaci"]["per_channel"].keys()) == {"R", "G", "B"}

    # Uji helper entropy pada data konstan (= 0) dan seragam (= 8.0)
    assert compute_shannon_entropy(bytes([42] * 256)) == pytest.approx(0.0)
    assert compute_shannon_entropy(bytes(range(256))) == pytest.approx(8.0)

    # Uji plotting tidak error dan menghasilkan file PNG
    hist_png = tmp_path / "hist.png"
    fig_h = plot_histogram_comparison(
        metrics["histograms"]["original"],
        metrics["histograms"]["cipher_preview"],
        save_path=hist_png,
    )
    assert hist_png.exists() and hist_png.stat().st_size > 0
    fig_h.clf()

    sac_png = tmp_path / "sac.png"
    sbox_m = evaluate_sbox(sbox, include_matrices=True)
    fig_s = plot_matrix_heatmap(sbox_m["sac_matrix"], title="SAC AES", save_path=sac_png)
    assert sac_png.exists() and sac_png.stat().st_size > 0
    fig_s.clf()


def test_derive_key_128_variants() -> None:
    assert derive_key_128(b"0123456789abcdef") == b"0123456789abcdef"
    assert derive_key_128("00112233445566778899aabbccddeeff") == bytes.fromhex(
        "00112233445566778899aabbccddeeff"
    )
    assert len(derive_key_128("passphrase-uji")) == 16
    with pytest.raises(ValueError):
        derive_key_128("")
    with pytest.raises(ValueError):
        derive_key_128(b"short")
