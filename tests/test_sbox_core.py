"""Unit tests untuk src/sbox_core.py (Pemilik: Fiko)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.sbox_core import (
    format_sbox_hex_16x16,
    get_aes_sbox,
    get_alamsyah_sbox44,
    hamming_distance_sbox,
    inverse_sbox,
    load_sbox_json,
    reshape_sbox_16x16,
    save_sbox_json,
    validate_sbox,
)


def test_aes_sbox_is_valid_and_bijective_balanced() -> None:
    aes = get_aes_sbox()
    res = validate_sbox(aes)
    assert res.is_valid is True
    assert res.length_ok is True
    assert res.types_ok is True
    assert res.range_ok is True
    assert res.bijective is True
    assert res.balanced is True
    assert res.bit_zero_counts == (128,) * 8
    assert res.bit_one_counts == (128,) * 8
    assert res.errors == ()


def test_alamsyah_sbox44_is_valid() -> None:
    s44 = get_alamsyah_sbox44()
    res = validate_sbox(s44)
    assert res.is_valid is True
    assert s44[0] == 99
    assert s44[15] == 214  # Alamsyah et al. Eq. (3) & Fig. 2
    assert s44[255] == 70  # Alamsyah et al. Eq. (4) & Fig. 4


def test_validate_rejects_duplicates() -> None:
    bad = get_aes_sbox()
    bad[10] = bad[0]
    res = validate_sbox(bad)
    assert res.is_valid is False
    assert res.bijective is False
    assert len(res.errors) >= 1


def test_validate_rejects_wrong_length() -> None:
    res = validate_sbox(list(range(255)))
    assert res.is_valid is False
    assert res.length_ok is False


def test_validate_rejects_out_of_range() -> None:
    bad = list(range(256))
    bad[0] = 256
    res = validate_sbox(bad)
    assert res.is_valid is False
    assert res.range_ok is False

    bad_neg = list(range(256))
    bad_neg[5] = -1
    res_neg = validate_sbox(bad_neg)
    assert res_neg.is_valid is False
    assert res_neg.range_ok is False


def test_validate_rejects_non_int_and_bool() -> None:
    bad = list(range(256))
    bad[0] = True  # bool adalah subclass int di Python -> wajib ditolak
    res = validate_sbox(bad)
    assert res.is_valid is False
    assert res.types_ok is False

    res_str = validate_sbox("not_an_sbox")  # type: ignore[arg-type]
    assert res_str.is_valid is False


def test_inverse_sbox_round_trip() -> None:
    for sbox in (get_aes_sbox(), get_alamsyah_sbox44(), list(reversed(range(256)))):
        inv = inverse_sbox(sbox)
        assert validate_sbox(inv).is_valid is True
        for x in range(256):
            assert inv[sbox[x]] == x
            assert sbox[inv[x]] == x

    # Titik cek FIPS 197 untuk inverse AES S-Box
    inv_aes = inverse_sbox(get_aes_sbox())
    assert inv_aes[0x63] == 0x00
    assert inv_aes[0x7C] == 0x01
    assert inv_aes[0x16] == 0xFF


def test_inverse_sbox_raises_on_invalid() -> None:
    with pytest.raises(ValueError):
        inverse_sbox([0] * 256)


def test_reshape_and_hex_format() -> None:
    aes = get_aes_sbox()
    grid = reshape_sbox_16x16(aes)
    assert len(grid) == 16
    assert all(len(row) == 16 for row in grid)
    assert grid[0][0] == 99
    assert grid[15][15] == 22

    hex_grid = format_sbox_hex_16x16(aes)
    assert hex_grid[0][0] == "63"
    assert hex_grid[15][15] == "16"


def test_hamming_distance_sbox() -> None:
    aes = get_aes_sbox()
    same = hamming_distance_sbox(aes, aes)
    assert same["byte_diff_count"] == 0
    assert same["bit_hamming_distance"] == 0

    swapped = get_aes_sbox()
    swapped[0], swapped[1] = swapped[1], swapped[0]
    diff = hamming_distance_sbox(aes, swapped)
    assert diff["byte_diff_count"] == 2
    assert diff["bit_hamming_distance"] == 2 * (aes[0] ^ aes[1]).bit_count()


def test_save_and_load_sbox_json(tmp_path: Path) -> None:
    out_file = tmp_path / "test_sbox.json"
    aes = get_aes_sbox()
    save_sbox_json(aes, out_file, name="aes_test", metadata={"source": "unit_test"})
    loaded, data = load_sbox_json(out_file)
    assert loaded == aes
    assert data["name"] == "aes_test"
    assert len(data["inverse_sbox"]) == 256
    assert json.loads(out_file.read_text(encoding="utf-8"))["sbox"][0] == 99
