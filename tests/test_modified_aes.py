"""Unit tests untuk src/modified_aes.py dan src/aes_modes.py (Pemilik: Farhan).

Mencakup:
1. Known-Answer Tests (KAT) resmi NIST FIPS 197 (Appendix B dan Appendix C.1)
   dengan AES S-Box standar — membuktikan kebenaran cipher dasar sebelum S-Box diganti.
2. Ekuivalensi antara jalur fast unrolled dan jalur stepwise FIPS 197.
3. Round-trip blok & CBC dengan S-Box custom (Alamsyah S-box_44 & permutasi acak).
4. Verifikasi konsistensi SubWord pada Key Expansion dengan custom S-Box.
5. Error handling (key/IV/block/S-Box/padding tidak valid).
"""

from __future__ import annotations

import random

import pytest

from src.aes_modes import decrypt_cbc, encrypt_cbc, pkcs7_pad, pkcs7_unpad
from src.modified_aes import ModifiedAES
from src.sbox_core import get_aes_sbox, get_alamsyah_sbox44


def test_fips_197_appendix_b_known_answer_test() -> None:
    """NIST FIPS 197 Appendix B — Cipher Example (AES-128)."""
    cipher = ModifiedAES(get_aes_sbox(), key_size=128)
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    plaintext = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    expected_ct = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

    ct = cipher.encrypt_block(plaintext, key)
    assert ct == expected_ct
    assert cipher.encrypt_block_stepwise(plaintext, key) == expected_ct

    pt = cipher.decrypt_block(ct, key)
    assert pt == plaintext
    assert cipher.decrypt_block_stepwise(ct, key) == plaintext


def test_fips_197_appendix_c1_aes128_known_answer_test() -> None:
    """NIST FIPS 197 Appendix C.1 — AES-128 Test Vector."""
    cipher = ModifiedAES(get_aes_sbox(), key_size=128)
    key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
    expected_ct = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")

    ct = cipher.encrypt_block(plaintext, key)
    assert ct == expected_ct
    assert cipher.decrypt_block(ct, key) == plaintext


def test_modified_aes_custom_sboxes_round_trip_and_differs_from_standard() -> None:
    rng = random.Random(2026)
    random_sbox = list(range(256))
    rng.shuffle(random_sbox)

    aes_cipher = ModifiedAES(get_aes_sbox())
    s44_cipher = ModifiedAES(get_alamsyah_sbox44())
    rnd_cipher = ModifiedAES(random_sbox)

    key = bytes.fromhex("0f1e2d3c4b5a69788796a5b4c3d2e1f0")
    block = bytes.fromhex("0123456789abcdef0011223344556677")

    ct_aes = aes_cipher.encrypt_block(block, key)
    ct_s44 = s44_cipher.encrypt_block(block, key)
    ct_rnd = rnd_cipher.encrypt_block(block, key)

    # Ciphertext AES modifikasi berbeda dari AES standar (catatan: bukan bukti keamanan sendiri)
    assert ct_s44 != ct_aes
    assert ct_rnd != ct_aes

    # Ekuivalensi jalur fast vs stepwise & round-trip identik
    for c in (aes_cipher, s44_cipher, rnd_cipher):
        ct = c.encrypt_block(block, key)
        assert ct == c.encrypt_block_stepwise(block, key)
        assert c.decrypt_block(ct, key) == block
        assert c.decrypt_block_stepwise(ct, key) == block


def test_key_expansion_subword_uses_custom_sbox() -> None:
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    rk_aes = ModifiedAES(get_aes_sbox()).expand_key(key)
    rk_s44 = ModifiedAES(get_alamsyah_sbox44()).expand_key(key)
    # Round key 0 sama (kunci asli), round key 1..10 berbeda karena SubWord memakai custom S-Box
    assert rk_aes[0] == rk_s44[0]
    assert rk_aes[1] != rk_s44[1]


@pytest.mark.parametrize("length", [0, 1, 7, 15, 16, 17, 31, 32, 1025])
def test_cbc_pkcs7_round_trip_various_lengths(length: int) -> None:
    cipher = ModifiedAES(get_alamsyah_sbox44())
    key = bytes(range(16))
    data = bytes((i * 37 + 13) % 256 for i in range(length))

    ct, iv = encrypt_cbc(data, key, cipher)
    assert len(iv) == 16
    assert len(ct) % 16 == 0
    assert len(ct) == ((length // 16) + 1) * 16

    recovered = decrypt_cbc(ct, key, iv, cipher)
    assert recovered == data


def test_pkcs7_and_cbc_reject_invalid_inputs() -> None:
    cipher = ModifiedAES(get_aes_sbox())
    key = b"\x00" * 16

    # Invalid padding
    with pytest.raises(ValueError):
        pkcs7_unpad(b"")
    with pytest.raises(ValueError):
        pkcs7_unpad(b"0123456789abcdef"[:-1] + b"\x00")
    with pytest.raises(ValueError):
        pkcs7_unpad(b"0123456789abcd\x03\x02")
    assert pkcs7_unpad(pkcs7_pad(b"")) == b""

    # Invalid key / IV / block / S-Box
    with pytest.raises(ValueError):
        ModifiedAES([0] * 256)
    with pytest.raises(ValueError):
        ModifiedAES(get_aes_sbox(), key_size=256)
    with pytest.raises(ValueError):
        cipher.encrypt_block(b"short", key)
    with pytest.raises(ValueError):
        cipher.encrypt_block(b"\x00" * 16, b"shortkey")
    with pytest.raises(ValueError):
        encrypt_cbc(b"hello", key, cipher, iv=b"short_iv")

    # Wrong key pada CBC harus gagal validasi padding atau menghasilkan plaintext berbeda
    ct, iv = encrypt_cbc(b"pesan rahasia kriptografi", key, cipher)
    with pytest.raises(ValueError):
        decrypt_cbc(ct[:-1], key, iv, cipher)  # panjang bukan kelipatan 16
    # Memodifikasi byte terakhir ciphertext biasanya merusak PKCS#7 padding
    tampered = ct[:-1] + bytes([ct[-1] ^ 0xFF])
    with pytest.raises(ValueError):
        decrypt_cbc(tampered, key, iv, cipher)
