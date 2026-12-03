"""Implementasi AES-128 Modifikasi dengan injeksi S-Box custom secara konsisten.

Pemilik modul: Farhan (AES Modifikasi).
Referensi struktur cipher: NIST FIPS 197 (Updated 2023).

Catatan desain penting (Bab 6.1 Dokumen Rancangan Proyek):
1. Constructor `ModifiedAES(sbox, key_size=128)` menerima S-Box 256-elemen yang valid dan
   otomatis membentuk `inv_sbox` melalui `inverse_sbox(sbox)`.
2. Penggantian S-Box bersifat konsisten pada:
   - `SubBytes` (enkripsi) -> memakai `self.sbox`
   - `InvSubBytes` (dekripsi) -> memakai `self.inv_sbox`
   - `SubWord` pada Key Expansion -> memakai `self.sbox` (terdokumentasi eksplisit)
3. Transformasi lain (`ShiftRows`, `MixColumns`, `AddRoundKey`, `RotWord`, `Rcon`) mengikuti
   spesifikasi AES-128 pada FIPS 197.
4. Batas klaim keamanan: Mengganti S-Box AES menghasilkan cipher modifikasi untuk eksperimen
   akademik, BUKAN implementasi AES standar yang tervalidasi FIPS dan tidak direkomendasikan
   untuk melindungi data produksi nyata.
"""

from __future__ import annotations

from typing import Sequence

from src.sbox_core import ensure_valid_sbox, inverse_sbox


def _gf_mul(a: int, b: int) -> int:
    """Perkalian dua elemen GF(2^8) modulo polinomial ireduksibel x^8 + x^4 + x^3 + x + 1 (0x11B)."""
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi_bit = a & 0x80
        a = (a << 1) & 0xFF
        if hi_bit:
            a ^= 0x1B
        b >>= 1
    return p


# Precomputed tabel perkalian GF(2^8) untuk MixColumns & InvMixColumns
_MUL2: tuple[int, ...] = tuple(_gf_mul(x, 2) for x in range(256))
_MUL3: tuple[int, ...] = tuple(_gf_mul(x, 3) for x in range(256))
_MUL9: tuple[int, ...] = tuple(_gf_mul(x, 9) for x in range(256))
_MUL11: tuple[int, ...] = tuple(_gf_mul(x, 11) for x in range(256))
_MUL13: tuple[int, ...] = tuple(_gf_mul(x, 13) for x in range(256))
_MUL14: tuple[int, ...] = tuple(_gf_mul(x, 14) for x in range(256))

# Konstanta putaran Rcon untuk AES-128 (10 putaran)
_RCON: tuple[int, ...] = (
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36
)


class ModifiedAES:
    """Block cipher AES-128 dengan S-Box yang dapat diinjeksi secara dinamis."""

    BLOCK_SIZE: int = 16

    def __init__(self, sbox: Sequence[int], key_size: int = 128) -> None:
        if key_size != 128:
            raise ValueError(
                f"Saat ini hanya mendukung AES-128 (key_size=128), diterima key_size={key_size}."
            )
        self.key_size = key_size
        self.key_bytes = key_size // 8
        self.nr = 10  # Jumlah putaran AES-128

        valid_sbox = ensure_valid_sbox(sbox)
        self.sbox: tuple[int, ...] = tuple(valid_sbox)
        self.inv_sbox: tuple[int, ...] = tuple(inverse_sbox(valid_sbox))

        # Tabel bantu terkombinasi (diturunkan langsung dari self.sbox) untuk percepatan enkripsi citra
        self._sbox_mul2: tuple[int, ...] = tuple(_MUL2[v] for v in self.sbox)
        self._sbox_mul3: tuple[int, ...] = tuple(_MUL3[v] for v in self.sbox)

    # --- Primitif AES eksplisit (FIPS 197, state 16-byte column-major) ---

    def sub_bytes(self, state: bytearray) -> None:
        sbox = self.sbox
        for i in range(16):
            state[i] = sbox[state[i]]

    def inv_sub_bytes(self, state: bytearray) -> None:
        inv_sbox = self.inv_sbox
        for i in range(16):
            state[i] = inv_sbox[state[i]]

    @staticmethod
    def shift_rows(state: bytearray) -> None:
        # Row 1 shift left 1: (1, 5, 9, 13) -> (5, 9, 13, 1)
        state[1], state[5], state[9], state[13] = state[5], state[9], state[13], state[1]
        # Row 2 shift left 2: (2, 6, 10, 14) -> (10, 14, 2, 6)
        state[2], state[6], state[10], state[14] = state[10], state[14], state[2], state[6]
        # Row 3 shift left 3: (3, 7, 11, 15) -> (15, 3, 7, 11)
        state[3], state[7], state[11], state[15] = state[15], state[3], state[7], state[11]

    @staticmethod
    def inv_shift_rows(state: bytearray) -> None:
        # Row 1 shift right 1
        state[1], state[5], state[9], state[13] = state[13], state[1], state[5], state[9]
        # Row 2 shift right 2
        state[2], state[6], state[10], state[14] = state[10], state[14], state[2], state[6]
        # Row 3 shift right 3
        state[3], state[7], state[11], state[15] = state[7], state[11], state[15], state[3]

    @staticmethod
    def mix_columns(state: bytearray) -> None:
        m2, m3 = _MUL2, _MUL3
        for c in range(0, 16, 4):
            a0, a1, a2, a3 = state[c], state[c + 1], state[c + 2], state[c + 3]
            state[c] = m2[a0] ^ m3[a1] ^ a2 ^ a3
            state[c + 1] = a0 ^ m2[a1] ^ m3[a2] ^ a3
            state[c + 2] = a0 ^ a1 ^ m2[a2] ^ m3[a3]
            state[c + 3] = m3[a0] ^ a1 ^ a2 ^ m2[a3]

    @staticmethod
    def inv_mix_columns(state: bytearray) -> None:
        m9, m11, m13, m14 = _MUL9, _MUL11, _MUL13, _MUL14
        for c in range(0, 16, 4):
            a0, a1, a2, a3 = state[c], state[c + 1], state[c + 2], state[c + 3]
            state[c] = m14[a0] ^ m11[a1] ^ m13[a2] ^ m9[a3]
            state[c + 1] = m9[a0] ^ m14[a1] ^ m11[a2] ^ m13[a3]
            state[c + 2] = m13[a0] ^ m9[a1] ^ m14[a2] ^ m11[a3]
            state[c + 3] = m11[a0] ^ m13[a1] ^ m9[a2] ^ m14[a3]

    @staticmethod
    def add_round_key(state: bytearray, round_key: Sequence[int]) -> None:
        for i in range(16):
            state[i] ^= round_key[i]

    # --- Key Expansion AES-128 (SubWord memakai self.sbox) ---

    def _validate_key(self, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)):
            raise TypeError("Key harus bertipe bytes atau bytearray.")
        if len(key) != self.key_bytes:
            raise ValueError(f"Panjang key AES-128 harus {self.key_bytes} byte, diterima {len(key)} byte.")

    def _validate_block(self, block: bytes) -> None:
        if not isinstance(block, (bytes, bytearray)):
            raise TypeError("Blok harus bertipe bytes atau bytearray.")
        if len(block) != self.BLOCK_SIZE:
            raise ValueError(f"Panjang blok AES harus 16 byte, diterima {len(block)} byte.")

    def expand_key(self, key: bytes) -> list[tuple[int, ...]]:
        """Menghasilkan 11 round key (masing-masing 16 byte) memakai self.sbox pada SubWord."""
        self._validate_key(key)
        sbox = self.sbox
        # Representasi 44 word 4-byte
        words: list[list[int]] = [list(key[i : i + 4]) for i in range(0, 16, 4)]

        for i in range(4, 44):
            temp = list(words[i - 1])
            if i % 4 == 0:
                # RotWord -> SubWord(self.sbox) -> XOR Rcon
                temp = [
                    sbox[temp[1]] ^ _RCON[(i // 4) - 1],
                    sbox[temp[2]],
                    sbox[temp[3]],
                    sbox[temp[0]],
                ]
            prev = words[i - 4]
            words.append([prev[0] ^ temp[0], prev[1] ^ temp[1], prev[2] ^ temp[2], prev[3] ^ temp[3]])

        round_keys: list[tuple[int, ...]] = []
        for r in range(11):
            w0, w1, w2, w3 = words[r * 4 : (r + 1) * 4]
            round_keys.append(tuple(w0 + w1 + w2 + w3))
        return round_keys

    # --- Enkripsi & Dekripsi 1 Blok (Fast Unrolled, ekuivalen 100% dengan langkah FIPS 197) ---

    def encrypt_block_with_round_keys(
        self,
        block: bytes | bytearray,
        round_keys: Sequence[tuple[int, ...]],
    ) -> bytes:
        """Mengenkripsi satu blok 16-byte dengan round keys yang sudah diekspansi."""
        s0 = self.sbox
        s2 = self._sbox_mul2
        s3 = self._sbox_mul3

        rk0 = round_keys[0]
        b0 = block[0] ^ rk0[0]
        b1 = block[1] ^ rk0[1]
        b2 = block[2] ^ rk0[2]
        b3 = block[3] ^ rk0[3]
        b4 = block[4] ^ rk0[4]
        b5 = block[5] ^ rk0[5]
        b6 = block[6] ^ rk0[6]
        b7 = block[7] ^ rk0[7]
        b8 = block[8] ^ rk0[8]
        b9 = block[9] ^ rk0[9]
        b10 = block[10] ^ rk0[10]
        b11 = block[11] ^ rk0[11]
        b12 = block[12] ^ rk0[12]
        b13 = block[13] ^ rk0[13]
        b14 = block[14] ^ rk0[14]
        b15 = block[15] ^ rk0[15]

        # Putaran 1..9: SubBytes -> ShiftRows -> MixColumns -> AddRoundKey
        for r in range(1, 10):
            rk = round_keys[r]
            n0 = s2[b0] ^ s3[b5] ^ s0[b10] ^ s0[b15] ^ rk[0]
            n1 = s0[b0] ^ s2[b5] ^ s3[b10] ^ s0[b15] ^ rk[1]
            n2 = s0[b0] ^ s0[b5] ^ s2[b10] ^ s3[b15] ^ rk[2]
            n3 = s3[b0] ^ s0[b5] ^ s0[b10] ^ s2[b15] ^ rk[3]

            n4 = s2[b4] ^ s3[b9] ^ s0[b14] ^ s0[b3] ^ rk[4]
            n5 = s0[b4] ^ s2[b9] ^ s3[b14] ^ s0[b3] ^ rk[5]
            n6 = s0[b4] ^ s0[b9] ^ s2[b14] ^ s3[b3] ^ rk[6]
            n7 = s3[b4] ^ s0[b9] ^ s0[b14] ^ s2[b3] ^ rk[7]

            n8 = s2[b8] ^ s3[b13] ^ s0[b2] ^ s0[b7] ^ rk[8]
            n9 = s0[b8] ^ s2[b13] ^ s3[b2] ^ s0[b7] ^ rk[9]
            n10 = s0[b8] ^ s0[b13] ^ s2[b2] ^ s3[b7] ^ rk[10]
            n11 = s3[b8] ^ s0[b13] ^ s0[b2] ^ s2[b7] ^ rk[11]

            n12 = s2[b12] ^ s3[b1] ^ s0[b6] ^ s0[b11] ^ rk[12]
            n13 = s0[b12] ^ s2[b1] ^ s3[b6] ^ s0[b11] ^ rk[13]
            n14 = s0[b12] ^ s0[b1] ^ s2[b6] ^ s3[b11] ^ rk[14]
            n15 = s3[b12] ^ s0[b1] ^ s0[b6] ^ s2[b11] ^ rk[15]

            b0, b1, b2, b3 = n0, n1, n2, n3
            b4, b5, b6, b7 = n4, n5, n6, n7
            b8, b9, b10, b11 = n8, n9, n10, n11
            b12, b13, b14, b15 = n12, n13, n14, n15

        # Putaran 10 (tanpa MixColumns): SubBytes -> ShiftRows -> AddRoundKey
        rk10 = round_keys[10]
        return bytes(
            (
                s0[b0] ^ rk10[0],
                s0[b5] ^ rk10[1],
                s0[b10] ^ rk10[2],
                s0[b15] ^ rk10[3],
                s0[b4] ^ rk10[4],
                s0[b9] ^ rk10[5],
                s0[b14] ^ rk10[6],
                s0[b3] ^ rk10[7],
                s0[b8] ^ rk10[8],
                s0[b13] ^ rk10[9],
                s0[b2] ^ rk10[10],
                s0[b7] ^ rk10[11],
                s0[b12] ^ rk10[12],
                s0[b1] ^ rk10[13],
                s0[b6] ^ rk10[14],
                s0[b11] ^ rk10[15],
            )
        )

    def decrypt_block_with_round_keys(
        self,
        block: bytes | bytearray,
        round_keys: Sequence[tuple[int, ...]],
    ) -> bytes:
        """Mendekripsi satu blok 16-byte dengan round keys yang sudah diekspansi."""
        inv = self.inv_sbox
        m9, m11, m13, m14 = _MUL9, _MUL11, _MUL13, _MUL14

        rk10 = round_keys[10]
        b0 = block[0] ^ rk10[0]
        b1 = block[1] ^ rk10[1]
        b2 = block[2] ^ rk10[2]
        b3 = block[3] ^ rk10[3]
        b4 = block[4] ^ rk10[4]
        b5 = block[5] ^ rk10[5]
        b6 = block[6] ^ rk10[6]
        b7 = block[7] ^ rk10[7]
        b8 = block[8] ^ rk10[8]
        b9 = block[9] ^ rk10[9]
        b10 = block[10] ^ rk10[10]
        b11 = block[11] ^ rk10[11]
        b12 = block[12] ^ rk10[12]
        b13 = block[13] ^ rk10[13]
        b14 = block[14] ^ rk10[14]
        b15 = block[15] ^ rk10[15]

        # Putaran 9..1: InvShiftRows -> InvSubBytes -> AddRoundKey -> InvMixColumns
        for r in range(9, 0, -1):
            rk = round_keys[r]
            t0 = inv[b0] ^ rk[0]
            t1 = inv[b13] ^ rk[1]
            t2 = inv[b10] ^ rk[2]
            t3 = inv[b7] ^ rk[3]
            n0 = m14[t0] ^ m11[t1] ^ m13[t2] ^ m9[t3]
            n1 = m9[t0] ^ m14[t1] ^ m11[t2] ^ m13[t3]
            n2 = m13[t0] ^ m9[t1] ^ m14[t2] ^ m11[t3]
            n3 = m11[t0] ^ m13[t1] ^ m9[t2] ^ m14[t3]

            t4 = inv[b4] ^ rk[4]
            t5 = inv[b1] ^ rk[5]
            t6 = inv[b14] ^ rk[6]
            t7 = inv[b11] ^ rk[7]
            n4 = m14[t4] ^ m11[t5] ^ m13[t6] ^ m9[t7]
            n5 = m9[t4] ^ m14[t5] ^ m11[t6] ^ m13[t7]
            n6 = m13[t4] ^ m9[t5] ^ m14[t6] ^ m11[t7]
            n7 = m11[t4] ^ m13[t5] ^ m9[t6] ^ m14[t7]

            t8 = inv[b8] ^ rk[8]
            t9 = inv[b5] ^ rk[9]
            t10 = inv[b2] ^ rk[10]
            t11 = inv[b15] ^ rk[11]
            n8 = m14[t8] ^ m11[t9] ^ m13[t10] ^ m9[t11]
            n9 = m9[t8] ^ m14[t9] ^ m11[t10] ^ m13[t11]
            n10 = m13[t8] ^ m9[t9] ^ m14[t10] ^ m11[t11]
            n11 = m11[t8] ^ m13[t9] ^ m9[t10] ^ m14[t11]

            t12 = inv[b12] ^ rk[12]
            t13 = inv[b9] ^ rk[13]
            t14 = inv[b6] ^ rk[14]
            t15 = inv[b3] ^ rk[15]
            n12 = m14[t12] ^ m11[t13] ^ m13[t14] ^ m9[t15]
            n13 = m9[t12] ^ m14[t13] ^ m11[t14] ^ m13[t15]
            n14 = m13[t12] ^ m9[t13] ^ m14[t14] ^ m11[t15]
            n15 = m11[t12] ^ m13[t13] ^ m9[t14] ^ m14[t15]

            b0, b1, b2, b3 = n0, n1, n2, n3
            b4, b5, b6, b7 = n4, n5, n6, n7
            b8, b9, b10, b11 = n8, n9, n10, n11
            b12, b13, b14, b15 = n12, n13, n14, n15

        # Putaran 0: InvShiftRows -> InvSubBytes -> AddRoundKey
        rk0 = round_keys[0]
        return bytes(
            (
                inv[b0] ^ rk0[0],
                inv[b13] ^ rk0[1],
                inv[b10] ^ rk0[2],
                inv[b7] ^ rk0[3],
                inv[b4] ^ rk0[4],
                inv[b1] ^ rk0[5],
                inv[b14] ^ rk0[6],
                inv[b11] ^ rk0[7],
                inv[b8] ^ rk0[8],
                inv[b5] ^ rk0[9],
                inv[b2] ^ rk0[10],
                inv[b15] ^ rk0[11],
                inv[b12] ^ rk0[12],
                inv[b9] ^ rk0[13],
                inv[b6] ^ rk0[14],
                inv[b3] ^ rk0[15],
            )
        )

    def encrypt_block_stepwise(self, block: bytes, key: bytes) -> bytes:
        """Versi referensi langkah-per-langkah FIPS 197 (untuk audit & unit test ekuivalensi)."""
        self._validate_block(block)
        round_keys = self.expand_key(key)
        state = bytearray(block)
        self.add_round_key(state, round_keys[0])
        for r in range(1, 10):
            self.sub_bytes(state)
            self.shift_rows(state)
            self.mix_columns(state)
            self.add_round_key(state, round_keys[r])
        self.sub_bytes(state)
        self.shift_rows(state)
        self.add_round_key(state, round_keys[10])
        return bytes(state)

    def decrypt_block_stepwise(self, block: bytes, key: bytes) -> bytes:
        """Versi referensi dekripsi langkah-per-langkah FIPS 197."""
        self._validate_block(block)
        round_keys = self.expand_key(key)
        state = bytearray(block)
        self.add_round_key(state, round_keys[10])
        for r in range(9, 0, -1):
            self.inv_shift_rows(state)
            self.inv_sub_bytes(state)
            self.add_round_key(state, round_keys[r])
            self.inv_mix_columns(state)
        self.inv_shift_rows(state)
        self.inv_sub_bytes(state)
        self.add_round_key(state, round_keys[0])
        return bytes(state)

    def encrypt_block(self, block: bytes, key: bytes) -> bytes:
        """Mengenkripsi tepat satu blok 16-byte dengan AES-128 modifikasi."""
        self._validate_block(block)
        round_keys = self.expand_key(key)
        return self.encrypt_block_with_round_keys(block, round_keys)

    def decrypt_block(self, block: bytes, key: bytes) -> bytes:
        """Mendekripsi tepat satu blok 16-byte dengan AES-128 modifikasi."""
        self._validate_block(block)
        round_keys = self.expand_key(key)
        return self.decrypt_block_with_round_keys(block, round_keys)
