"""Evaluasi enam metrik kriptografi S-Box 8-bit secara terverifikasi & terakselerasi NumPy.

Pemilik modul: Fiko (Koordinator + S-Box & Metrik).
Referensi utama definisi metrik:
- Alamsyah et al., Nonlinear Dynamics (2025) 113:3869-3890 (Eq. 1, 5-9, 20; Tabel 17-20).
- Dokumentasi lengkap rumus: docs/metric_definitions.md.

Konvensi yang dikunci:
1. NL:
   - nl_vectorial: minimum NL dari seluruh 255 nonzero output masks (wajib sesuai Bab 5 DOCX).
   - nl_coord_min, nl_coord_mean: minimum dan rata-rata NL dari 8 bit keluaran tunggal.
2. SAC:
   - Matriks 8x8 M[i, j] = P(output bit j berubah saat input bit i dibalik).
   - Urutan indeks `sac_matrix`: baris = input bit flip (LSB->MSB: bit 0..7),
     kolom = output bit (MSB->LSB: bit 7..0), sehingga seluruh 64 sel cocok
     baris-demi-baris dengan Tabel 17 Alamsyah et al. (2025).
   - sac_mean (komparasi paper), sac_abs_dev = |0.5 - sac_mean|,
     sac_mae = mean(|M[i, j] - 0.5|), sac_max_dev = max(|M[i, j] - 0.5|).
3. BIC-NL:
   - 28 pasangan fungsi Boolean (f_j XOR f_k), 0 <= j < k < 8.
   - Dilaporkan bic_nl_min dan bic_nl_mean.
4. BIC-SAC:
   - Matriks simetris 8x8 (urutan MSB->LSB: bit 7..0, cocok baris-demi-baris
     dengan Tabel 18 Alamsyah et al. 2025), di mana elemen (j, k) adalah rata-rata
     SAC dari (f_j XOR f_k) atas 8 flip bit input.
   - Dilaporkan bic_sac_mean, bic_sac_abs_dev, bic_sac_mae, bic_sac_max_dev.
5. LAP (Eq. 7 — maximum absolute linear bias):
   - LAP = max_{a!=0, b!=0} | #{x : a.x = b.S(x)} / 256 - 0.5 | = max_{a!=0, b!=0} |W_b(a)| / 512.
6. DAP (Eq. 8):
   - DDT[dx, dy] = #{x : S(x) ^ S(x ^ dx) == dy}, dx != 0.
   - DU = max(DDT[1:, :]), DAP = DU / 256.
7. Metrik komparasi sekunder paper:
   - paper_s (Eq. 9) = (|sac_mean - 0.5| + |bic_sac_mean - 0.5|) / 2.
   - paper_sv (Eq. 20) = (120 - nl_coord_mean) + |0.5 - sac_mean| + (120 - bic_nl_mean) + |0.5 - bic_sac_mean|.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.sbox_core import ensure_valid_sbox

# --- Precomputed constant lookup tables untuk evaluasi NumPy terakselerasi ---

_VALS = np.arange(256, dtype=np.uint16)
_MASKS = np.arange(1, 256, dtype=np.uint16)
_POPCOUNT = np.array([i.bit_count() & 1 for i in range(256)], dtype=np.uint8)

# PARITY_TABLE[b - 1, v] = +1 jika popcount(b & v) genap, else -1 (shape: 255 x 256)
# Nilai integer eksak dalam {-1, +1}; hasil dot product berada di [-256, 256] yang
# direpresentasikan eksak tanpa galat pembulatan pada IEEE-754 float32 (mantissa 24-bit).
_PARITY_TABLE_F32: np.ndarray = np.where(
    _POPCOUNT[_MASKS[:, None] & _VALS[None, :]] == 0, 1.0, -1.0
).astype(np.float32)

# Matriks Sylvester-Hadamard 256x256: H[x, a] = (-1)^popcount(x & a)
_HADAMARD_256_F32: np.ndarray = np.where(
    _POPCOUNT[_VALS[:, None] & _VALS[None, :]] == 0, 1.0, -1.0
).astype(np.float32)

# Indeks baris pada _PARITY_TABLE (mask - 1) untuk 8 bit koordinat (MSB->LSB: bit 7..0)
_COORD_BITS_MSB: tuple[int, ...] = (7, 6, 5, 4, 3, 2, 1, 0)
_COORD_MASK_IDX: np.ndarray = np.array([(1 << b) - 1 for b in _COORD_BITS_MSB], dtype=np.int32)

# Indeks 28 pasangan BIC (j < k dalam urutan MSB->LSB: idx 0 = bit 7, idx 7 = bit 0)
_BIC_PAIRS_MSB: list[tuple[int, int]] = [
    (j, k) for j in range(8) for k in range(j + 1, 8)
]
_BIC_MASK_IDX: np.ndarray = np.array(
    [((1 << _COORD_BITS_MSB[j]) | (1 << _COORD_BITS_MSB[k])) - 1 for j, k in _BIC_PAIRS_MSB],
    dtype=np.int32,
)
_BIC_J_IDX: np.ndarray = np.array([j for j, _ in _BIC_PAIRS_MSB], dtype=np.int32)
_BIC_K_IDX: np.ndarray = np.array([k for _, k in _BIC_PAIRS_MSB], dtype=np.int32)

# Tabel XOR input untuk SAC/BIC-SAC (baris input flip: LSB->MSB bit 0..7 sesuai Tabel 17 paper)
_X_RANGE = np.arange(256, dtype=np.uint8)
_INPUT_FLIP_LSB: np.ndarray = np.array(
    [_X_RANGE ^ np.uint8(1 << b) for b in range(8)], dtype=np.uint8
)
_SHIFT_MSB: np.ndarray = np.array(_COORD_BITS_MSB, dtype=np.uint8)

# Tabel pasangan half-DDT: untuk tiap dx = 1..255, ambil 128 pasangan unik x < (x ^ dx).
# Karena S(x)^S(x^dx) == S(x^dx)^S(x), setiap pasangan menyumbang 2 entri identik pada DDT.
_XS_HALF = np.array(
    [[x for x in range(256) if x < (x ^ dx)] for dx in range(1, 256)],
    dtype=np.uint8,
)
_XORS_HALF = np.array(
    [[x ^ dx for x in range(256) if x < (x ^ dx)] for dx in range(1, 256)],
    dtype=np.uint8,
)
_DDT_ROW_OFFSETS: np.ndarray = (np.arange(255, dtype=np.int32) << 8)[:, None]


def compute_ddt(sbox: Sequence[int]) -> np.ndarray:
    """Menghitung Difference Distribution Table (DDT) lengkap berukuran 256x256."""
    s = np.asarray(ensure_valid_sbox(sbox), dtype=np.uint8)
    ddt = np.zeros((256, 256), dtype=np.int32)
    ddt[0, 0] = 256
    dy_half = s[_XS_HALF] ^ s[_XORS_HALF]  # shape (255, 128)
    flat_idx = (dy_half.astype(np.int32) + _DDT_ROW_OFFSETS).ravel()
    ddt[1:, :] = (np.bincount(flat_idx, minlength=255 * 256).reshape(255, 256) * 2)
    return ddt


def evaluate_sbox(
    sbox: Sequence[int],
    *,
    include_matrices: bool = True,
    validate: bool = True,
) -> dict[str, Any]:
    """Menghitung keenam metrik kriptografi S-Box 8-bit secara deterministik.

    Parameters
    ----------
    sbox : Sequence[int]
        Permutasi 256 integer 0..255.
    include_matrices : bool
        Jika True, sertakan sac_matrix (8x8), bic_sac_matrix (8x8),
        coord_nl_values (8), dan bic_nl_values (28). Set False di dalam loop GA
        untuk mengurangi overhead memori.
    validate : bool
        Jika True, memvalidasi bijectivity & balance sebelum menghitung metrik.

    Returns
    -------
    dict[str, Any]
        Dictionary terstruktur dengan key stabil sesuai docs/api_contracts.md.
    """
    if validate:
        s = np.asarray(ensure_valid_sbox(sbox), dtype=np.uint8)
    else:
        s = np.asarray(sbox, dtype=np.uint8)
        if s.shape != (256,):
            raise ValueError(f"Panjang S-Box harus 256, diterima shape {s.shape}.")

    # 1. Walsh-Hadamard Transform serentak untuk 255 nonzero output masks -> NL, BIC-NL, LAP
    abs_w = np.abs(_PARITY_TABLE_F32[:, s] @ _HADAMARD_256_F32)
    max_abs_w_per_mask = np.rint(abs_w.max(axis=1)).astype(np.int32)
    all_nls = 128 - (max_abs_w_per_mask >> 1)

    nl_vectorial = int(all_nls.min())
    coord_nls = all_nls[_COORD_MASK_IDX]
    nl_coord_min = int(coord_nls.min())
    nl_coord_mean = float(coord_nls.mean())

    bic_nls = all_nls[_BIC_MASK_IDX]
    bic_nl_min = int(bic_nls.min())
    bic_nl_mean = float(bic_nls.mean())

    # LAP (Eq. 7): max_{a!=0, b!=0} |W_b(a)| / 512
    lap = float(np.rint(abs_w[:, 1:].max())) / 512.0

    # 2. SAC (8x8) & BIC-SAC (28 pasangan)
    diffs = s[None, :] ^ s[_INPUT_FLIP_LSB]  # shape (8, 256), baris input bit 0..7
    bit_diffs = (diffs[:, :, None] >> _SHIFT_MSB[None, None, :]) & 1  # kolom output bit 7..0

    sac_mat = bit_diffs.mean(axis=1)  # shape (8, 8)
    sac_mean = float(sac_mat.mean())
    sac_abs_dev = abs(0.5 - sac_mean)
    sac_cell_devs = np.abs(sac_mat - 0.5)
    sac_mae = float(sac_cell_devs.mean())
    sac_max_dev = float(sac_cell_devs.max())

    # BIC-SAC: flip(f_j XOR f_k) == flip(f_j) XOR flip(f_k)
    pair_flips = bit_diffs[:, :, _BIC_J_IDX] ^ bit_diffs[:, :, _BIC_K_IDX]  # shape (8, 256, 28)
    bic_sac_pairs = pair_flips.mean(axis=(0, 1))  # shape (28,)
    bic_sac_mean = float(bic_sac_pairs.mean())
    bic_sac_abs_dev = abs(0.5 - bic_sac_mean)
    bic_sac_pair_devs = np.abs(bic_sac_pairs - 0.5)
    bic_sac_mae = float(bic_sac_pair_devs.mean())
    bic_sac_max_dev = float(bic_sac_pair_devs.max())

    # 3. DAP & Differential Uniformity (Eq. 8) via simetri half-DDT
    dy_half = s[_XS_HALF] ^ s[_XORS_HALF]  # shape (255, 128)
    flat_idx = (dy_half.astype(np.int32) + _DDT_ROW_OFFSETS).ravel()
    du = int(np.bincount(flat_idx, minlength=255 * 256).max()) * 2
    dap = du / 256.0

    # 4. Metrik komparasi sekunder Alamsyah et al. (2025): S (Eq. 9) dan SV (Eq. 20)
    paper_s = (sac_abs_dev + bic_sac_abs_dev) / 2.0
    paper_sv = (120.0 - nl_coord_mean) + sac_abs_dev + (120.0 - bic_nl_mean) + bic_sac_abs_dev

    # 5. Properti struktural tambahan: Fixed Points, Opposite Fixed Points, dan Cycle Structure
    fixed_points = int(np.sum(s == _X_RANGE))
    opposite_fixed_points = int(np.sum(s == (255 - _X_RANGE)))

    result: dict[str, Any] = {
        "nl_vectorial": nl_vectorial,
        "nl_coord_min": nl_coord_min,
        "nl_coord_mean": nl_coord_mean,
        "sac_mean": sac_mean,
        "sac_abs_dev": sac_abs_dev,
        "sac_mae": sac_mae,
        "sac_max_dev": sac_max_dev,
        "bic_nl_min": bic_nl_min,
        "bic_nl_mean": bic_nl_mean,
        "bic_sac_mean": bic_sac_mean,
        "bic_sac_abs_dev": bic_sac_abs_dev,
        "bic_sac_mae": bic_sac_mae,
        "bic_sac_max_dev": bic_sac_max_dev,
        "lap": lap,
        "dap": dap,
        "du": du,
        "paper_s": paper_s,
        "paper_sv": paper_sv,
        "fixed_points": fixed_points,
        "opposite_fixed_points": opposite_fixed_points,
    }

    if include_matrices:
        # Struktur siklus permutasi (panjang tiap siklus terurut menurun)
        s_py = s.tolist()
        visited = [False] * 256
        cycle_lengths: list[int] = []
        for start in range(256):
            if visited[start]:
                continue
            cur = start
            clen = 0
            while not visited[cur]:
                visited[cur] = True
                cur = s_py[cur]
                clen += 1
            cycle_lengths.append(clen)
        cycle_lengths.sort(reverse=True)
        result["cycle_count"] = len(cycle_lengths)
        result["cycle_lengths"] = cycle_lengths

        bic_sac_mat = np.zeros((8, 8), dtype=np.float64)
        for idx, (j, k) in enumerate(_BIC_PAIRS_MSB):
            bic_sac_mat[j, k] = float(bic_sac_pairs[idx])
            bic_sac_mat[k, j] = float(bic_sac_pairs[idx])
        result["sac_matrix"] = sac_mat.tolist()
        result["bic_sac_matrix"] = bic_sac_mat.tolist()
        result["coord_nl_values"] = [int(v) for v in coord_nls]
        result["bic_nl_values"] = [int(v) for v in bic_nls]

    return result
