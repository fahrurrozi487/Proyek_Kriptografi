"""Unit tests untuk src/sbox_metrics.py (Pemilik: Fiko).

Termasuk uji regresi eksak terhadap nilai benchmark pada paper referensi:
Alamsyah et al., Nonlinear Dynamics (2025) 113:3869-3890 (Tabel 17, 18, dan 19).
"""

from __future__ import annotations

import math

import pytest

from src.sbox_core import get_aes_sbox, get_alamsyah_sbox44
from src.sbox_metrics import compute_ddt, evaluate_sbox


def test_aes_sbox_matches_paper_table_19() -> None:
    """Verifikasi eksak seluruh 6 metrik AES S-Box terhadap Tabel 19 Alamsyah et al. (2025)."""
    m = evaluate_sbox(get_aes_sbox(), include_matrices=True)

    assert m["nl_vectorial"] == 112
    assert m["nl_coord_min"] == 112
    assert m["nl_coord_mean"] == pytest.approx(112.0)
    assert m["sac_mean"] == pytest.approx(0.5048828125, abs=1e-6)
    assert round(m["sac_mean"], 5) == 0.50488
    assert m["bic_nl_min"] == 112
    assert m["bic_nl_mean"] == pytest.approx(112.0)
    assert round(m["bic_sac_mean"], 5) == 0.50460
    assert m["lap"] == pytest.approx(0.0625, abs=1e-9)
    assert m["du"] == 4
    assert m["dap"] == pytest.approx(0.015625, abs=1e-9)
    assert len(m["sac_matrix"]) == 8
    assert len(m["bic_sac_matrix"]) == 8


def test_alamsyah_sbox44_matches_paper_tables_17_18_19() -> None:
    """Verifikasi eksak S-box_44 terhadap Tabel 15, 17, 18, 19, dan 20 Alamsyah et al. (2025)."""
    m = evaluate_sbox(get_alamsyah_sbox44(), include_matrices=True)

    # Tabel 19
    assert m["nl_vectorial"] == 112
    assert m["nl_coord_mean"] == pytest.approx(112.0)
    assert round(m["sac_mean"], 5) == 0.50073
    assert m["bic_nl_min"] == 112
    assert m["bic_nl_mean"] == pytest.approx(112.0)
    assert round(m["bic_sac_mean"], 5) == 0.50237
    assert m["lap"] == pytest.approx(0.0625, abs=1e-9)
    assert m["du"] == 4
    assert m["dap"] == pytest.approx(0.015625, abs=1e-9)

    # Tabel 15 (Eq. 9) & Tabel 20 (Eq. 20)
    assert m["paper_s"] == pytest.approx(0.00155, abs=5e-5)
    assert m["paper_sv"] == pytest.approx(16.00310, abs=5e-5)

    # Tabel 17 (baris pertama & terakhir SAC matrix S-box_44)
    expected_sac_row0 = [0.484375, 0.484375, 0.484375, 0.484375, 0.453125, 0.515625, 0.5625, 0.53125]
    expected_sac_row7 = [0.515625, 0.484375, 0.546875, 0.5, 0.484375, 0.5, 0.484375, 0.46875]
    assert m["sac_matrix"][0] == pytest.approx(expected_sac_row0, abs=1e-6)
    assert m["sac_matrix"][7] == pytest.approx(expected_sac_row7, abs=1e-6)

    # Tabel 18 (baris pertama BIC-SAC matrix, MSB->LSB, off-diagonal)
    expected_bicsac_row0 = [0.0, 0.517578, 0.517578, 0.490234, 0.527344, 0.496094, 0.482422, 0.501953]
    for col in range(1, 8):
        assert m["bic_sac_matrix"][0][col] == pytest.approx(expected_bicsac_row0[col], abs=1e-5)

    # Cek simetri BIC-SAC matrix
    for i in range(8):
        assert m["bic_sac_matrix"][i][i] == 0.0
        for j in range(i + 1, 8):
            assert math.isclose(m["bic_sac_matrix"][i][j], m["bic_sac_matrix"][j][i], abs_tol=1e-12)


def test_identity_sbox_has_zero_nonlinearity_and_worst_lap_dap() -> None:
    """S-Box identitas S(x) = x bersifat linear total: NL=0, LAP=0.5, DU=256, DAP=1.0."""
    identity = list(range(256))
    m = evaluate_sbox(identity, include_matrices=True)
    assert m["nl_vectorial"] == 0
    assert m["nl_coord_min"] == 0
    assert m["bic_nl_min"] == 0
    assert m["lap"] == pytest.approx(0.5)
    assert m["du"] == 256
    assert m["dap"] == pytest.approx(1.0)
    # Matriks SAC identitas: hanya diagonal = 1.0, lainnya 0.0 -> sac_mean = 1/8 = 0.125, sac_mae = 0.5
    assert m["sac_mean"] == pytest.approx(0.125)
    assert m["sac_mae"] == pytest.approx(0.5)


def test_bijective_lap_nl_identity() -> None:
    """Untuk setiap S-Box bijective, LAP == (128 - nl_vectorial) / 256 karena W_b(0) = 0."""
    for sbox in (get_aes_sbox(), get_alamsyah_sbox44()):
        m = evaluate_sbox(sbox, include_matrices=False)
        assert m["lap"] == pytest.approx((128 - m["nl_vectorial"]) / 256.0, abs=1e-12)


def test_ddt_row_sums_equal_256() -> None:
    ddt = compute_ddt(get_aes_sbox())
    assert ddt.shape == (256, 256)
    assert int(ddt[0, 0]) == 256
    assert (ddt.sum(axis=1) == 256).all()
    assert int(ddt[1:, :].max()) == 4


def test_evaluate_sbox_fast_mode_matches_full_mode() -> None:
    aes = get_aes_sbox()
    full = evaluate_sbox(aes, include_matrices=True)
    fast = evaluate_sbox(aes, include_matrices=False, validate=False)
    for key in (
        "nl_vectorial",
        "nl_coord_min",
        "nl_coord_mean",
        "sac_mean",
        "sac_mae",
        "bic_nl_min",
        "bic_sac_mean",
        "bic_sac_mae",
        "lap",
        "dap",
        "du",
    ):
        assert full[key] == fast[key]
    assert "sac_matrix" not in fast
