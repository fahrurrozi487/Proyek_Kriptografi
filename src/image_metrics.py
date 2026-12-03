"""Evaluasi statistik citra hasil enkripsi: Entropy, Histogram, NPCR, UACI, dan Korelasi Piksel.

Pemilik modul: Daffa (Pipeline Citra + Streamlit).

Catatan protokol uji (Bab 6.4 Dokumen Rancangan Proyek):
1. Shannon Entropy dihitung pada seluruh byte/piksel (flattened) dan per kanal warna (R/G/B/A atau Gray).
2. NPCR & UACI membandingkan dua ciphertext dari dua citra plaintext yang hanya berbeda 1 piksel
   (posisi `diff_pixel`, nilai kanal pertama diubah `+1 mod 256`) menggunakan key dan IV yang sama
   KHUSUS untuk eksperimen sensitivitas plaintext terkontrol (IV TIDAK boleh dipakai ulang untuk
   enkripsi operasional nyata).
3. Untuk citra berwarna, NPCR & UACI dilaporkan baik per kanal (R/G/B) maupun gabungan (flattened)
   agar konvensi pelaporan selalu transparan.
4. Batas klaim: Entropy, Histogram, NPCR, dan UACI adalah indikator statistik/sensitivitas,
   bukan bukti keamanan kriptografi menyeluruh.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib
if "ipykernel" not in sys.modules and "inline" not in str(matplotlib.get_backend()).lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.image_pipeline import (
    EncryptedImageResult,
    ImageData,
    encrypt_image,
    image_data_from_array,
)


def _channel_names(mode: str) -> list[str]:
    if mode == "L":
        return ["Gray"]
    if mode == "RGB":
        return ["R", "G", "B"]
    if mode == "RGBA":
        return ["R", "G", "B", "A"]
    raise ValueError(f"Mode citra tidak didukung: {mode!r}")


def compute_shannon_entropy(data: np.ndarray | bytes) -> float:
    """Menghitung Shannon Entropy (bit) untuk distribusi nilai byte 0..255 (ideal 8-bit = 8.0)."""
    arr = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray)) else np.asarray(data, dtype=np.uint8).ravel()
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0].astype(np.float64) / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def compute_image_entropy(arr: np.ndarray, mode: str) -> dict[str, float]:
    """Menghitung Shannon Entropy keseluruhan (flattened) dan per kanal warna."""
    names = _channel_names(mode)
    res: dict[str, float] = {"overall": compute_shannon_entropy(arr)}
    if len(names) == 1:
        res[names[0]] = res["overall"]
    else:
        for idx, ch_name in enumerate(names):
            res[ch_name] = compute_shannon_entropy(arr[:, :, idx])
    return res


def compute_histograms(arr: np.ndarray, mode: str) -> dict[str, list[int]]:
    """Menghitung histogram frekuensi intensitas 0..255 untuk tiap kanal."""
    names = _channel_names(mode)
    if len(names) == 1:
        return {names[0]: np.bincount(arr.ravel(), minlength=256).tolist()}
    return {
        ch_name: np.bincount(arr[:, :, idx].ravel(), minlength=256).tolist()
        for idx, ch_name in enumerate(names)
    }


def _npcr_uaci_1d(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a_flat = np.asarray(a, dtype=np.uint8).ravel()
    b_flat = np.asarray(b, dtype=np.uint8).ravel()
    if a_flat.shape != b_flat.shape:
        raise ValueError(f"Ukuran dua array tidak sama: {a_flat.shape} vs {b_flat.shape}.")
    if a_flat.size == 0:
        return 0.0, 0.0
    diff_mask = a_flat != b_flat
    npcr = float(np.mean(diff_mask) * 100.0)
    abs_diff = np.abs(a_flat.astype(np.int16) - b_flat.astype(np.int16))
    uaci = float(np.mean(abs_diff / 255.0) * 100.0)
    return npcr, uaci


def compute_npcr_uaci(
    cipher_arr_1: np.ndarray,
    cipher_arr_2: np.ndarray,
    mode: str,
) -> dict[str, Any]:
    """Menghitung NPCR (%) dan UACI (%) keseluruhan (flattened) serta per kanal."""
    if cipher_arr_1.shape != cipher_arr_2.shape:
        raise ValueError(f"Dimensi cipher image tidak cocok: {cipher_arr_1.shape} vs {cipher_arr_2.shape}.")

    overall_npcr, overall_uaci = _npcr_uaci_1d(cipher_arr_1, cipher_arr_2)
    names = _channel_names(mode)
    per_channel: dict[str, dict[str, float]] = {}
    if len(names) == 1:
        per_channel[names[0]] = {"npcr": overall_npcr, "uaci": overall_uaci}
    else:
        for idx, ch_name in enumerate(names):
            c_npcr, c_uaci = _npcr_uaci_1d(cipher_arr_1[:, :, idx], cipher_arr_2[:, :, idx])
            per_channel[ch_name] = {"npcr": c_npcr, "uaci": c_uaci}

    return {
        "overall_npcr": overall_npcr,
        "overall_uaci": overall_uaci,
        "per_channel": per_channel,
        "convention": "flattened_all_channels_and_per_channel",
    }


def compute_adjacent_correlation(arr: np.ndarray) -> dict[str, float]:
    """Menghitung korelasi piksel bertetangga (horizontal, vertikal, diagonal) pada kanal intensitas."""
    plane = arr.astype(np.float64) if arr.ndim == 2 else arr[:, :, 0].astype(np.float64)

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        xf, yf = x.ravel(), y.ravel()
        if xf.size < 2:
            return 0.0
        sx, sy = float(np.std(xf)), float(np.std(yf))
        if sx == 0.0 or sy == 0.0:
            return 0.0
        return float(np.corrcoef(xf, yf)[0, 1])

    return {
        "horizontal": _corr(plane[:, :-1], plane[:, 1:]),
        "vertical": _corr(plane[:-1, :], plane[1:, :]),
        "diagonal": _corr(plane[:-1, :-1], plane[1:, 1:]),
    }


CHI2_CRITICAL_005 = 293.2478  # Nilai kritis chi-square (df=255, alpha=0.05)


def compute_chi_square(arr: np.ndarray, mode: str) -> dict[str, Any]:
    """Menghitung uji keseragaman histogram Chi-Square (df=255, alpha=0.05 -> kritis 293.2478)."""
    names = _channel_names(mode)

    def _chi2_1d(vals: np.ndarray) -> float:
        obs = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
        exp = float(vals.size) / 256.0
        if exp <= 0:
            return 0.0
        return float(np.sum(((obs - exp) ** 2) / exp))

    per_channel: dict[str, dict[str, Any]] = {}
    if len(names) == 1:
        stat = _chi2_1d(arr)
        per_channel[names[0]] = {"chi2": stat, "pass_alpha_005": stat < CHI2_CRITICAL_005}
    else:
        for idx, ch_name in enumerate(names):
            stat = _chi2_1d(arr[:, :, idx])
            per_channel[ch_name] = {"chi2": stat, "pass_alpha_005": stat < CHI2_CRITICAL_005}

    all_pass = all(v["pass_alpha_005"] for v in per_channel.values())
    mean_chi2 = float(np.mean([v["chi2"] for v in per_channel.values()]))
    return {
        "critical_alpha_005": CHI2_CRITICAL_005,
        "mean_chi2": mean_chi2,
        "all_channels_pass": all_pass,
        "per_channel": per_channel,
    }


def compute_wu_thresholds(num_pixels_per_channel: int) -> dict[str, float]:
    """Menghitung ambang statistik uji Wu, Noonan & Agaian (2011) pada alpha=0.05 untuk 8-bit."""
    n = max(1, int(num_pixels_per_channel))
    f_max = 255.0
    # NPCR one-sided alpha=0.05 (z = 1.6448536)
    npcr_ideal = (f_max / (f_max + 1.0)) * 100.0
    npcr_crit = ((f_max - 1.6448536 * np.sqrt(f_max / n)) / (f_max + 1.0)) * 100.0
    # UACI two-sided alpha=0.05 (z = 1.9599640)
    uaci_mu = ((f_max + 2.0) / (3.0 * f_max + 3.0)) * 100.0
    uaci_sigma = np.sqrt(((f_max + 2.0) * (f_max * f_max + 2.0 * f_max + 3.0)) / (18.0 * ((f_max + 1.0) ** 2) * f_max * n)) * 100.0
    return {
        "npcr_ideal": float(npcr_ideal),
        "npcr_crit_005": float(npcr_crit),
        "uaci_ideal": float(uaci_mu),
        "uaci_low_005": float(uaci_mu - 1.9599640 * uaci_sigma),
        "uaci_high_005": float(uaci_mu + 1.9599640 * uaci_sigma),
    }


def compute_key_sensitivity_1bit(
    original: ImageData,
    enc_result: EncryptedImageResult,
    key: bytes,
    sbox: Sequence[int],
) -> dict[str, Any]:
    """Uji sensitivitas kunci 1-bit: balik tepat 1 bit pada kunci (LSB byte terakhir), hitung NPCR & UACI."""
    key_1bit = bytearray(key)
    key_1bit[-1] ^= 0x01
    enc_k2 = encrypt_image(
        original,
        key=bytes(key_1bit),
        sbox=sbox,
        iv=enc_result.iv,
        sbox_name=enc_result.sbox_name,
    )
    res = compute_npcr_uaci(enc_result.preview_array, enc_k2.preview_array, original.mode)
    return {
        "npcr_1bit_key": res["overall_npcr"],
        "uaci_1bit_key": res["overall_uaci"],
        "per_channel": res["per_channel"],
    }


def plot_adjacent_correlation_scatter(
    orig_arr: np.ndarray,
    cipher_arr: np.ndarray,
    title: str = "Sebaran Korelasi Piksel Bertetangga (Plain vs Cipher)",
    sample_n: int = 2500,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Membuat scatter plot korelasi piksel bertetangga (Horizontal, Vertikal, Diagonal)."""
    p_orig = orig_arr if orig_arr.ndim == 2 else orig_arr[:, :, 0]
    p_ciph = cipher_arr if cipher_arr.ndim == 2 else cipher_arr[:, :, 0]
    rng = np.random.default_rng(seed)

    def _sample_pairs(plane: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
        if direction == "Horizontal":
            a, b = plane[:, :-1].ravel(), plane[:, 1:].ravel()
        elif direction == "Vertikal":
            a, b = plane[:-1, :].ravel(), plane[1:, :].ravel()
        else:
            a, b = plane[:-1, :-1].ravel(), plane[1:, 1:].ravel()
        idx = rng.choice(a.size, size=min(sample_n, a.size), replace=False)
        return a[idx], b[idx]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    dirs = ["Horizontal", "Vertikal", "Diagonal"]
    for col_idx, d in enumerate(dirs):
        x0, y0 = _sample_pairs(p_orig, d)
        axes[0, col_idx].scatter(x0, y0, s=2, alpha=0.45, color="#2563eb")
        axes[0, col_idx].set_title(f"Plain — {d}")
        axes[0, col_idx].set_xlim(0, 255)
        axes[0, col_idx].set_ylim(0, 255)

        x1, y1 = _sample_pairs(p_ciph, d)
        axes[1, col_idx].scatter(x1, y1, s=2, alpha=0.45, color="#0f766e")
        axes[1, col_idx].set_title(f"Cipher — {d}")
        axes[1, col_idx].set_xlim(0, 255)
        axes[1, col_idx].set_ylim(0, 255)

    axes[0, 0].set_ylabel("Piksel Tetangga (Plain)")
    axes[1, 0].set_ylabel("Piksel Tetangga (Cipher)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def create_one_pixel_modified_image(
    original: ImageData,
    pixel_pos: tuple[int, int] = (0, 0),
    delta: int = 1,
) -> ImageData:
    """Membuat salinan citra yang tepat satu komponen pikselnya diubah `+delta mod 256`."""
    row, col = pixel_pos
    if not (0 <= row < original.height and 0 <= col < original.width):
        raise ValueError(
            f"Posisi piksel {pixel_pos} di luar dimensi ({original.height}, {original.width})."
        )
    modified_arr = original.pixel_array.copy()
    if original.channels == 1:
        modified_arr[row, col] = np.uint8((int(modified_arr[row, col]) + delta) % 256)
    else:
        modified_arr[row, col, 0] = np.uint8((int(modified_arr[row, col, 0]) + delta) % 256)
    return image_data_from_array(
        modified_arr,
        mode=original.mode,
        source_name=f"{original.source_name}_diff1px",
    )


def calculate_image_metrics(
    original: ImageData,
    enc_result: EncryptedImageResult,
    key: bytes,
    sbox: Sequence[int],
    diff_pixel: tuple[int, int] = (0, 0),
) -> dict[str, Any]:
    """Menghitung evaluasi lengkap citra: Entropy, Histogram, Korelasi, NPCR, dan UACI."""
    orig_entropy = compute_image_entropy(original.pixel_array, original.mode)
    cipher_preview_entropy = compute_image_entropy(enc_result.preview_array, enc_result.mode)
    cipher_full_bytes_entropy = compute_shannon_entropy(enc_result.ciphertext)

    orig_hist = compute_histograms(original.pixel_array, original.mode)
    cipher_hist = compute_histograms(enc_result.preview_array, enc_result.mode)

    orig_corr = compute_adjacent_correlation(original.pixel_array)
    cipher_corr = compute_adjacent_correlation(enc_result.preview_array)
    orig_chi2 = compute_chi_square(original.pixel_array, original.mode)
    cipher_chi2 = compute_chi_square(enc_result.preview_array, original.mode)
    wu_thresh = compute_wu_thresholds(original.width * original.height)
    key_sens = compute_key_sensitivity_1bit(original, enc_result, key=key, sbox=sbox)

    # Protokol differential test NPCR/UACI terkontrol: ubah tepat 1 piksel, pakai key & IV sama
    mod_img = create_one_pixel_modified_image(original, pixel_pos=diff_pixel, delta=1)
    enc_mod = encrypt_image(
        mod_img,
        key=key,
        sbox=sbox,
        iv=enc_result.iv,
        sbox_name=enc_result.sbox_name,
    )
    npcr_uaci = compute_npcr_uaci(enc_result.preview_array, enc_mod.preview_array, original.mode)
    full_npcr, full_uaci = _npcr_uaci_1d(
        np.frombuffer(enc_result.ciphertext, dtype=np.uint8),
        np.frombuffer(enc_mod.ciphertext, dtype=np.uint8),
    )

    return {
        "image_info": {
            "source_name": original.source_name,
            "width": original.width,
            "height": original.height,
            "mode": original.mode,
            "channels": original.channels,
            "plaintext_len": enc_result.plaintext_len,
            "ciphertext_len": len(enc_result.ciphertext),
            "sbox_name": enc_result.sbox_name,
        },
        "entropy": {
            "original": orig_entropy,
            "cipher_preview": cipher_preview_entropy,
            "cipher_full_bytes": cipher_full_bytes_entropy,
        },
        "correlation": {
            "original": orig_corr,
            "cipher_preview": cipher_corr,
        },
        "chi_square": {
            "original": orig_chi2,
            "cipher_preview": cipher_chi2,
        },
        "key_sensitivity_1bit": key_sens,
        "npcr_uaci": {
            **npcr_uaci,
            "full_ciphertext_npcr": full_npcr,
            "full_ciphertext_uaci": full_uaci,
            "wu_2011_thresholds": wu_thresh,
            "pass_wu_npcr": npcr_uaci["overall_npcr"] > wu_thresh["npcr_crit_005"],
            "pass_wu_uaci": wu_thresh["uaci_low_005"] <= npcr_uaci["overall_uaci"] <= wu_thresh["uaci_high_005"],
            "diff_pixel": list(diff_pixel),
            "protocol_note": (
                "Uji diferensial terkontrol: 1 komponen piksel pada posisi (row, col) diubah +1 mod 256, "
                "kedua plaintext dienkripsi dengan key dan IV identik khusus untuk pengukuran sensitivitas "
                "NPCR/UACI (IV tidak boleh dipakai ulang pada enkripsi operasional nyata)."
            ),
        },
        "histograms": {
            "original": orig_hist,
            "cipher_preview": cipher_hist,
        },
    }


def plot_histogram_comparison(
    orig_hist: dict[str, list[int]],
    cipher_hist: dict[str, list[int]],
    title: str = "Perbandingan Histogram Citra Asli vs Ciphertext",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Membuat grafik perbandingan histogram per kanal warna."""
    channels = list(orig_hist.keys())
    color_map = {"Gray": "#334155", "R": "#dc2626", "G": "#16a34a", "B": "#2563eb", "A": "#7c3aed"}

    fig, axes = plt.subplots(len(channels), 2, figsize=(10, 2.8 * len(channels)), squeeze=False)
    x = np.arange(256)
    for row_idx, ch in enumerate(channels):
        col = color_map.get(ch, "#334155")
        axes[row_idx, 0].bar(x, orig_hist[ch], width=1.0, color=col, alpha=0.85)
        axes[row_idx, 0].set_title(f"Original — Kanal {ch}")
        axes[row_idx, 0].set_xlim(0, 255)
        axes[row_idx, 0].set_ylabel("Frekuensi")

        axes[row_idx, 1].bar(x, cipher_hist[ch], width=1.0, color=col, alpha=0.85)
        axes[row_idx, 1].set_title(f"Ciphertext — Kanal {ch}")
        axes[row_idx, 1].set_xlim(0, 255)

    axes[-1, 0].set_xlabel("Intensitas Piksel (0–255)")
    axes[-1, 1].set_xlabel("Intensitas Piksel (0–255)")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_matrix_heatmap(
    matrix: Sequence[Sequence[float]],
    title: str,
    xlabel: str = "Output Bit (MSB → LSB)",
    ylabel: str = "Input Bit Flip (LSB → MSB)",
    mask_diagonal: bool = False,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Membuat heatmap 8x8 untuk matriks SAC atau BIC-SAC."""
    arr = np.array(matrix, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    display = arr.copy()
    if mask_diagonal:
        np.fill_diagonal(display, np.nan)
    im = ax.imshow(display, cmap="coolwarm", vmin=0.40, vmax=0.60)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Nilai (Ideal = 0.50)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    for i in range(8):
        for j in range(8):
            if mask_diagonal and i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#64748b")
            else:
                ax.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", fontsize=7.5, color="#0f172a")
    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
