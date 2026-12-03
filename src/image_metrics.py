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
from typing import Any, Sequence

import matplotlib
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
        "npcr_uaci": {
            **npcr_uaci,
            "full_ciphertext_npcr": full_npcr,
            "full_ciphertext_uaci": full_uaci,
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
