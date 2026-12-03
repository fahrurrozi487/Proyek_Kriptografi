"""Modul inti S-Box 8-bit: baseline AES, benchmark Alamsyah S-box_44, validasi, inverse, dan utilitas.

Pemilik modul: Fiko (Koordinator + S-Box & Metrik).
Referensi:
- NIST FIPS 197 (Updated 2023) — AES S-Box standar.
- Alamsyah et al., Nonlinear Dynamics (2025) 113:3869-3890 (Tabel 2 & Tabel 16).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

# Tabel AES S-Box standar (FIPS 197 / Alamsyah et al. 2025 Tabel 2)
AES_SBOX: tuple[int, ...] = (
    99, 124, 119, 123, 242, 107, 111, 197, 48, 1, 103, 43, 254, 215, 171, 118,
    202, 130, 201, 125, 250, 89, 71, 240, 173, 212, 162, 175, 156, 164, 114, 192,
    183, 253, 147, 38, 54, 63, 247, 204, 52, 165, 229, 241, 113, 216, 49, 21,
    4, 199, 35, 195, 24, 150, 5, 154, 7, 18, 128, 226, 235, 39, 178, 117,
    9, 131, 44, 26, 27, 110, 90, 160, 82, 59, 214, 179, 41, 227, 47, 132,
    83, 209, 0, 237, 32, 252, 177, 91, 106, 203, 190, 57, 74, 76, 88, 207,
    208, 239, 170, 251, 67, 77, 51, 133, 69, 249, 2, 127, 80, 60, 159, 168,
    81, 163, 64, 143, 146, 157, 56, 245, 188, 182, 218, 33, 16, 255, 243, 210,
    205, 12, 19, 236, 95, 151, 68, 23, 196, 167, 126, 61, 100, 93, 25, 115,
    96, 129, 79, 220, 34, 42, 144, 136, 70, 238, 184, 20, 222, 94, 11, 219,
    224, 50, 58, 10, 73, 6, 36, 92, 194, 211, 172, 98, 145, 149, 228, 121,
    231, 200, 55, 109, 141, 213, 78, 169, 108, 86, 244, 234, 101, 122, 174, 8,
    186, 120, 37, 46, 28, 166, 180, 198, 232, 221, 116, 31, 75, 189, 139, 138,
    112, 62, 181, 102, 72, 3, 246, 14, 97, 53, 87, 185, 134, 193, 29, 158,
    225, 248, 152, 17, 105, 217, 142, 148, 155, 30, 135, 233, 206, 85, 40, 223,
    140, 161, 137, 13, 191, 230, 66, 104, 65, 153, 45, 15, 176, 84, 187, 22,
)

# Proposed S-box_44 dari paper referensi Alamsyah et al. (2025), Tabel 5 & Tabel 16
ALAMSYAH_SBOX44: tuple[int, ...] = (
    99, 205, 85, 71, 25, 127, 113, 219, 63, 244, 109, 159, 11, 228, 94, 214,
    77, 177, 201, 78, 5, 48, 29, 30, 87, 96, 193, 80, 156, 200, 216, 86,
    116, 143, 10, 14, 54, 169, 148, 68, 49, 75, 171, 157, 92, 114, 188, 194,
    121, 220, 131, 210, 83, 135, 250, 149, 253, 72, 182, 33, 190, 141, 249, 82,
    232, 50, 21, 84, 215, 242, 180, 198, 168, 167, 103, 122, 152, 162, 145, 184,
    43, 237, 119, 183, 7, 12, 125, 55, 252, 206, 235, 160, 140, 133, 179, 192,
    110, 176, 221, 134, 19, 6, 187, 59, 26, 129, 112, 73, 175, 45, 24, 218,
    44, 66, 151, 32, 137, 31, 35, 147, 236, 247, 117, 132, 79, 136, 154, 105,
    199, 101, 203, 52, 57, 4, 153, 197, 88, 76, 202, 174, 233, 62, 208, 91,
    231, 53, 1, 124, 0, 28, 142, 170, 158, 51, 226, 65, 123, 186, 239, 246,
    38, 56, 36, 108, 8, 126, 9, 189, 81, 234, 212, 224, 13, 3, 40, 64,
    172, 74, 181, 118, 39, 227, 130, 89, 245, 166, 16, 61, 106, 196, 211, 107,
    229, 195, 138, 18, 93, 207, 240, 95, 58, 255, 209, 217, 15, 111, 46, 173,
    223, 42, 115, 238, 139, 243, 23, 98, 100, 178, 37, 97, 191, 213, 222, 155,
    165, 2, 146, 204, 120, 241, 163, 128, 22, 90, 60, 185, 67, 34, 27, 248,
    164, 69, 41, 230, 104, 47, 144, 251, 20, 17, 150, 225, 254, 161, 102, 70,
)


@dataclass(frozen=True)
class SBoxValidationResult:
    """Hasil pemeriksaan validitas S-Box 8-bit."""

    is_valid: bool
    length_ok: bool
    types_ok: bool
    range_ok: bool
    bijective: bool
    balanced: bool
    bit_zero_counts: tuple[int, ...]
    bit_one_counts: tuple[int, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_aes_sbox() -> list[int]:
    """Mengembalikan salinan list AES S-Box standar (256 elemen)."""
    return list(AES_SBOX)


def get_alamsyah_sbox44() -> list[int]:
    """Mengembalikan salinan list S-box_44 dari Alamsyah et al. (2025)."""
    return list(ALAMSYAH_SBOX44)


def validate_sbox(sbox: Sequence[int]) -> SBoxValidationResult:
    """Memvalidasi apakah S-Box 8-bit valid (panjang 256, integer 0..255, bijective, balanced).

    Syarat balanced (Alamsyah et al., Eq. 1): untuk setiap bit output j in 0..7,
    #{x | f_j(x) = 0} == #{x | f_j(x) = 1} == 128.
    """
    errors: list[str] = []
    if not isinstance(sbox, Sequence) or isinstance(sbox, (str, bytes, bytearray)):
        return SBoxValidationResult(
            is_valid=False,
            length_ok=False,
            types_ok=False,
            range_ok=False,
            bijective=False,
            balanced=False,
            bit_zero_counts=(),
            bit_one_counts=(),
            errors=("Input S-Box harus berupa sequence integer (list/tuple), bukan string/bytes.",),
        )

    length_ok = len(sbox) == 256
    if not length_ok:
        errors.append(f"Panjang S-Box harus 256, diterima {len(sbox)}.")

    types_ok = all(isinstance(v, int) and not isinstance(v, bool) for v in sbox)
    if not types_ok:
        errors.append("Seluruh elemen S-Box harus bertipe integer (bukan bool/float/str).")

    range_ok = False
    bijective = False
    balanced = False
    zero_counts: list[int] = []
    one_counts: list[int] = []

    if types_ok:
        range_ok = all(0 <= v <= 255 for v in sbox)
        if not range_ok:
            out_of_range = [v for v in sbox if not (0 <= v <= 255)][:5]
            errors.append(f"Nilai di luar rentang 0..255 terdeteksi, contoh: {out_of_range}.")

        if length_ok and range_ok:
            unique_vals = set(sbox)
            bijective = len(unique_vals) == 256
            if not bijective:
                errors.append(
                    f"S-Box tidak bijective: hanya ada {len(unique_vals)} nilai unik dari 256."
                )

            # Hitung balance tiap bit keluaran (MSB-first bit 7..0 maupun LSB 0..7)
            for bit in range(8):
                ones = sum((v >> bit) & 1 for v in sbox)
                zeros = len(sbox) - ones
                zero_counts.append(zeros)
                one_counts.append(ones)

            balanced = all(z == 128 and o == 128 for z, o in zip(zero_counts, one_counts))
            if not balanced:
                errors.append(
                    f"S-Box tidak balanced: jumlah bit 1 per posisi bit (LSB->MSB) = {one_counts}."
                )

    is_valid = length_ok and types_ok and range_ok and bijective and balanced
    return SBoxValidationResult(
        is_valid=is_valid,
        length_ok=length_ok,
        types_ok=types_ok,
        range_ok=range_ok,
        bijective=bijective,
        balanced=balanced,
        bit_zero_counts=tuple(zero_counts),
        bit_one_counts=tuple(one_counts),
        errors=tuple(errors),
    )


def ensure_valid_sbox(sbox: Sequence[int]) -> list[int]:
    """Memvalidasi S-Box dan melempar ValueError jika tidak valid."""
    res = validate_sbox(sbox)
    if not res.is_valid:
        raise ValueError("S-Box tidak valid: " + " | ".join(res.errors))
    return [int(v) for v in sbox]


def inverse_sbox(sbox: Sequence[int]) -> list[int]:
    """Menghitung inverse S-Box sehingga inv[sbox[x]] == x untuk semua x in 0..255."""
    valid_sbox = ensure_valid_sbox(sbox)
    inv = [0] * 256
    for idx, val in enumerate(valid_sbox):
        inv[val] = idx

    # Verifikasi eksplisit round-trip
    for x in range(256):
        if inv[valid_sbox[x]] != x or valid_sbox[inv[x]] != x:
            raise RuntimeError(f"Verifikasi inverse S-Box gagal pada input {x}.")
    return inv


def reshape_sbox_16x16(sbox: Sequence[int]) -> list[list[int]]:
    """Mengubah S-Box 1D (256 elemen) menjadi matriks 2D berukuran 16x16."""
    valid_sbox = ensure_valid_sbox(sbox)
    return [valid_sbox[row * 16 : (row + 1) * 16] for row in range(16)]


def format_sbox_hex_16x16(sbox: Sequence[int]) -> list[list[str]]:
    """Mengubah S-Box menjadi matriks 16x16 dalam format heksadesimal 2 digit uppercase."""
    grid = reshape_sbox_16x16(sbox)
    return [[f"{val:02X}" for val in row] for row in grid]


def hamming_distance_sbox(sbox_a: Sequence[int], sbox_b: Sequence[int]) -> dict[str, float | int]:
    """Menghitung jarak antara dua S-Box (posisi byte berbeda dan total bit Hamming distance)."""
    a = ensure_valid_sbox(sbox_a)
    b = ensure_valid_sbox(sbox_b)
    byte_diff = sum(1 for x, y in zip(a, b) if x != y)
    bit_diff = sum((x ^ y).bit_count() for x, y in zip(a, b))
    return {
        "byte_diff_count": byte_diff,
        "byte_diff_ratio": byte_diff / 256.0,
        "bit_hamming_distance": bit_diff,
        "bit_hamming_ratio": bit_diff / 2048.0,
    }


def save_sbox_json(
    sbox: Sequence[int],
    output_path: str | Path,
    name: str = "custom_sbox",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Menyimpan S-Box, inverse S-Box, dan metadata ke file JSON."""
    valid = ensure_valid_sbox(sbox)
    inv = inverse_sbox(valid)
    payload: dict[str, Any] = {
        "name": name,
        "sbox": valid,
        "inverse_sbox": inv,
        "sbox_16x16_hex": format_sbox_hex_16x16(valid),
        "metadata": metadata or {},
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_sbox_json(input_path: str | Path) -> tuple[list[int], dict[str, Any]]:
    """Memuat S-Box dan metadata dari file JSON dan memvalidasinya."""
    path = Path(input_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    sbox = ensure_valid_sbox(data["sbox"])
    return sbox, data
