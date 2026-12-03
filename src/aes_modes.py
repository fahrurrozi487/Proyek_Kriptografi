"""Mode operasi block cipher (CBC + PKCS#7 padding) terpisah dari primitif AES.

Pemilik modul: Farhan (AES Modifikasi).
Referensi: NIST SP 800-38A (Recommendation for Block Cipher Modes of Operation).

Catatan keamanan:
- Mode ECB sengaja TIDAK digunakan untuk demonstrasi citra.
- Secara default `encrypt_cbc` menghasilkan IV acak 16-byte menggunakan `os.urandom(16)`.
- Parameter `iv` eksplisit hanya disediakan untuk eksperimen terkendali (seperti uji
  sensitivitas plaintext NPCR/UACI) dan tidak boleh digunakan ulang untuk enkripsi nyata.
- Implementasi ini ditujukan untuk penelitian akademik, bukan pengamanan data produksi.
"""

from __future__ import annotations

import os

from src.modified_aes import ModifiedAES

BLOCK_SIZE = 16


def pkcs7_pad(data: bytes, block_size: int = BLOCK_SIZE) -> bytes:
    """Menambahkan padding PKCS#7 agar panjang data kelipatan `block_size` (1..block_size byte)."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("Data plaintext harus bertipe bytes atau bytearray.")
    if not (1 <= block_size <= 255):
        raise ValueError(f"block_size harus dalam rentang 1..255, diterima {block_size}.")
    pad_len = block_size - (len(data) % block_size)
    return bytes(data) + bytes([pad_len] * pad_len)


def pkcs7_unpad(padded_data: bytes, block_size: int = BLOCK_SIZE) -> bytes:
    """Menghapus dan memvalidasi ketat padding PKCS#7; menolak padding korup/invalid."""
    if not isinstance(padded_data, (bytes, bytearray)):
        raise TypeError("Data ter-pad harus bertipe bytes atau bytearray.")
    if len(padded_data) == 0 or (len(padded_data) % block_size) != 0:
        raise ValueError(
            f"Panjang data ({len(padded_data)}) tidak valid untuk kelipatan blok {block_size}."
        )
    pad_len = padded_data[-1]
    if pad_len < 1 or pad_len > block_size:
        raise ValueError(f"Nilai byte padding PKCS#7 tidak valid: {pad_len}.")
    expected = bytes([pad_len] * pad_len)
    if bytes(padded_data[-pad_len:]) != expected:
        raise ValueError("Padding PKCS#7 rusak atau tidak konsisten (kemungkinan kunci/IV/S-Box salah).")
    return bytes(padded_data[:-pad_len])


def _xor_16(a: bytes, b: bytes) -> bytes:
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).to_bytes(16, "big")


def encrypt_cbc(
    data: bytes,
    key: bytes,
    cipher: ModifiedAES,
    iv: bytes | None = None,
) -> tuple[bytes, bytes]:
    """Mengenkripsi byte stream sembarang panjang memakai CBC + PKCS#7.

    Returns
    -------
    tuple[bytes, bytes]
        `(ciphertext, iv)` di mana panjang ciphertext selalu kelipatan 16 byte.
    """
    if not isinstance(cipher, ModifiedAES):
        raise TypeError("Parameter cipher harus merupakan instance ModifiedAES.")
    if iv is None:
        iv_bytes = os.urandom(BLOCK_SIZE)
    else:
        if not isinstance(iv, (bytes, bytearray)) or len(iv) != BLOCK_SIZE:
            raise ValueError(f"IV harus berupa bytes sepanjang {BLOCK_SIZE} byte.")
        iv_bytes = bytes(iv)

    round_keys = cipher.expand_key(key)
    padded = pkcs7_pad(data, BLOCK_SIZE)
    out = bytearray(len(padded))

    prev = iv_bytes
    enc_fn = cipher.encrypt_block_with_round_keys
    for offset in range(0, len(padded), BLOCK_SIZE):
        xored = _xor_16(padded[offset : offset + BLOCK_SIZE], prev)
        ct_block = enc_fn(xored, round_keys)
        out[offset : offset + BLOCK_SIZE] = ct_block
        prev = ct_block

    return bytes(out), iv_bytes


def decrypt_cbc(
    ciphertext: bytes,
    key: bytes,
    iv: bytes,
    cipher: ModifiedAES,
) -> bytes:
    """Mendekripsi ciphertext CBC + PKCS#7 dan mengembalikan plaintext asli."""
    if not isinstance(cipher, ModifiedAES):
        raise TypeError("Parameter cipher harus merupakan instance ModifiedAES.")
    if not isinstance(iv, (bytes, bytearray)) or len(iv) != BLOCK_SIZE:
        raise ValueError(f"IV harus berupa bytes sepanjang {BLOCK_SIZE} byte.")
    if not isinstance(ciphertext, (bytes, bytearray)):
        raise TypeError("Ciphertext harus bertipe bytes atau bytearray.")
    if len(ciphertext) == 0 or (len(ciphertext) % BLOCK_SIZE) != 0:
        raise ValueError(
            f"Panjang ciphertext ({len(ciphertext)}) harus positif dan kelipatan {BLOCK_SIZE} byte."
        )

    round_keys = cipher.expand_key(key)
    out = bytearray(len(ciphertext))

    prev = bytes(iv)
    dec_fn = cipher.decrypt_block_with_round_keys
    for offset in range(0, len(ciphertext), BLOCK_SIZE):
        ct_block = bytes(ciphertext[offset : offset + BLOCK_SIZE])
        dec_block = dec_fn(ct_block, round_keys)
        out[offset : offset + BLOCK_SIZE] = _xor_16(dec_block, prev)
        prev = ct_block

    return pkcs7_unpad(bytes(out), BLOCK_SIZE)
