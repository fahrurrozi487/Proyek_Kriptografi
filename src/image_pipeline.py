"""Pipeline enkripsi dan dekripsi citra digital menggunakan AES-128 Modifikasi (CBC + PKCS#7).

Pemilik modul: Daffa (Pipeline Citra + Streamlit).
Menggunakan primitif kriptografi dari modul Farhan (`src/modified_aes.py`, `src/aes_modes.py`)
tanpa menyalin ulang kode AES.

Prinsip integritas data (Bab 6.3 Dokumen Rancangan Proyek):
- Seluruh ciphertext (termasuk blok padding PKCS#7), IV, dimensi, mode warna, jumlah kanal,
  dan panjang plaintext disimpan utuh agar dekripsi memulihkan array piksel 100% identik.
- Tampilan visual cipher-image (`preview_image`) dibentuk terpisah dari byte ciphertext
  tanpa pernah memotong atau membuang byte yang diperlukan untuk dekripsi.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from src.aes_modes import decrypt_cbc, encrypt_cbc
from src.modified_aes import ModifiedAES

SUPPORTED_MODES = ("L", "RGB", "RGBA")


@dataclass
class ImageData:
    """Representasi deterministik citra yang siap dienkripsi/direkonstruksi."""

    image: Image.Image
    pixel_array: np.ndarray
    pixel_bytes: bytes
    width: int
    height: int
    mode: str
    channels: int
    source_name: str = "image"


@dataclass
class EncryptedImageResult:
    """Paket keluaran enkripsi citra: ciphertext penuh, IV, metadata rekonstruksi, dan preview."""

    ciphertext: bytes
    iv: bytes
    width: int
    height: int
    mode: str
    channels: int
    plaintext_len: int
    preview_array: np.ndarray
    preview_image: Image.Image
    sbox_name: str = "custom"
    cipher_mode: str = "CBC"
    padding_scheme: str = "PKCS7"
    source_name: str = "image"
    elapsed_seconds: float = 0.0

    def to_package_dict(self) -> dict[str, Any]:
        """Serialisasi paket terenkripsi ke JSON aman (base64, tanpa menyimpan secret key)."""
        return {
            "version": "1.0",
            "cipher_mode": self.cipher_mode,
            "padding_scheme": self.padding_scheme,
            "sbox_name": self.sbox_name,
            "source_name": self.source_name,
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "channels": self.channels,
            "plaintext_len": self.plaintext_len,
            "ciphertext_len": len(self.ciphertext),
            "iv_b64": base64.b64encode(self.iv).decode("ascii"),
            "ciphertext_b64": base64.b64encode(self.ciphertext).decode("ascii"),
        }

    @classmethod
    def from_package_dict(cls, data: dict[str, Any]) -> "EncryptedImageResult":
        """Memuat ulang paket terenkripsi dari dictionary JSON untuk dekripsi."""
        ciphertext = base64.b64decode(data["ciphertext_b64"])
        iv = base64.b64decode(data["iv_b64"])
        width = int(data["width"])
        height = int(data["height"])
        mode = str(data["mode"])
        channels = int(data["channels"])
        plaintext_len = int(data["plaintext_len"])
        preview_arr, preview_img = _build_cipher_preview(ciphertext, width, height, mode, channels, plaintext_len)
        return cls(
            ciphertext=ciphertext,
            iv=iv,
            width=width,
            height=height,
            mode=mode,
            channels=channels,
            plaintext_len=plaintext_len,
            preview_array=preview_arr,
            preview_image=preview_img,
            sbox_name=str(data.get("sbox_name", "custom")),
            cipher_mode=str(data.get("cipher_mode", "CBC")),
            padding_scheme=str(data.get("padding_scheme", "PKCS7")),
            source_name=str(data.get("source_name", "image")),
        )


def derive_key_128(key_input: bytes | str) -> bytes:
    """Mengonversi input kunci eksperimen menjadi tepat 16 byte (128 bit).

    Aturan deterministik:
    - Jika `bytes` sepanjang 16: dipakai langsung.
    - Jika `str` berupa 32 digit heksadesimal valid (opsional prefix `0x`): dikonversi langsung via `bytes.fromhex`.
    - Jika `str` passphrase non-kosong lain: SHA-256(utf-8)[:16] khusus untuk demonstrasi kelas.
    Catatan: Jangan pernah menyimpan atau mencatat secret key ke log/file permanen.
    """
    if isinstance(key_input, (bytes, bytearray)):
        if len(key_input) != 16:
            raise ValueError(f"Key bytes harus sepanjang 16 byte, diterima {len(key_input)} byte.")
        return bytes(key_input)
    if isinstance(key_input, str):
        cleaned = key_input.strip()
        if not cleaned:
            raise ValueError("Kunci tidak boleh kosong.")
        hex_cand = cleaned[2:] if cleaned.lower().startswith("0x") else cleaned
        if len(hex_cand) == 32:
            try:
                return bytes.fromhex(hex_cand)
            except ValueError:
                pass
        return hashlib.sha256(cleaned.encode("utf-8")).digest()[:16]
    raise TypeError("Key harus bertipe bytes (16 byte) atau string.")


def _normalize_pil_mode(img: Image.Image) -> Image.Image:
    """Menormalkan mode citra ke L, RGB, atau RGBA secara deterministik."""
    if img.mode in SUPPORTED_MODES:
        return img.copy()
    if img.mode in ("1", "I", "F"):
        return img.convert("L")
    if img.mode in ("LA", "PA"):
        return img.convert("RGBA")
    return img.convert("RGB")


def _mode_to_channels(mode: str) -> int:
    if mode == "L":
        return 1
    if mode == "RGB":
        return 3
    if mode == "RGBA":
        return 4
    raise ValueError(f"Mode citra tidak didukung: {mode!r}. Didukung: {SUPPORTED_MODES}.")


def _build_cipher_preview(
    ciphertext: bytes,
    width: int,
    height: int,
    mode: str,
    channels: int,
    plaintext_len: int,
) -> tuple[np.ndarray, Image.Image]:
    """Membentuk tampilan visual cipher-image dari `plaintext_len` byte pertama ciphertext.

    Penting: Ini HANYA representasi visual; `ciphertext` penuh tetap disimpan utuh untuk dekripsi.
    """
    if len(ciphertext) < plaintext_len:
        raise ValueError(
            f"Panjang ciphertext ({len(ciphertext)}) lebih kecil dari plaintext_len ({plaintext_len})."
        )
    vis_bytes = ciphertext[:plaintext_len]
    shape = (height, width) if channels == 1 else (height, width, channels)
    arr = np.frombuffer(vis_bytes, dtype=np.uint8).reshape(shape).copy()
    preview_img = Image.fromarray(arr, mode=mode)
    return arr, preview_img


def load_image(
    source: str | Path | bytes | Image.Image,
    name: str | None = None,
) -> ImageData:
    """Membaca citra dari path, raw file bytes, atau objek PIL.Image secara deterministik."""
    if isinstance(source, Image.Image):
        raw_img = source
        src_name = name or "pil_image"
    elif isinstance(source, (str, Path)):
        path = Path(source)
        with Image.open(path) as opened:
            raw_img = opened.copy()
        src_name = name or path.name
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as opened:
            raw_img = opened.copy()
        src_name = name or "uploaded_image"
    else:
        raise TypeError("source harus berupa path, bytes file gambar, atau PIL.Image.Image.")

    img = _normalize_pil_mode(raw_img)
    width, height = img.size
    mode = img.mode
    channels = _mode_to_channels(mode)
    pixel_array = np.array(img, dtype=np.uint8)
    pixel_bytes = pixel_array.tobytes()

    expected_len = width * height * channels
    if len(pixel_bytes) != expected_len:
        raise RuntimeError(
            f"Inkonsistensi ukuran byte piksel: {len(pixel_bytes)} != {expected_len}."
        )

    return ImageData(
        image=img,
        pixel_array=pixel_array,
        pixel_bytes=pixel_bytes,
        width=width,
        height=height,
        mode=mode,
        channels=channels,
        source_name=src_name,
    )


def image_data_from_array(
    arr: np.ndarray,
    mode: str,
    source_name: str = "array_image",
) -> ImageData:
    """Membangun objek ImageData dari NumPy array uint8 dan mode warna ('L'/'RGB'/'RGBA')."""
    if arr.dtype != np.uint8:
        raise ValueError(f"Array piksel harus uint8, diterima {arr.dtype}.")
    channels = _mode_to_channels(mode)
    if channels == 1 and arr.ndim != 2:
        raise ValueError(f"Mode 'L' membutuhkan array 2D, diterima shape {arr.shape}.")
    if channels > 1 and (arr.ndim != 3 or arr.shape[2] != channels):
        raise ValueError(f"Mode {mode!r} membutuhkan shape (H, W, {channels}), diterima {arr.shape}.")

    height, width = int(arr.shape[0]), int(arr.shape[1])
    img = Image.fromarray(arr, mode=mode)
    pixel_bytes = np.ascontiguousarray(arr).tobytes()
    return ImageData(
        image=img,
        pixel_array=arr.copy(),
        pixel_bytes=pixel_bytes,
        width=width,
        height=height,
        mode=mode,
        channels=channels,
        source_name=source_name,
    )


def encrypt_image(
    image_data: ImageData,
    key: bytes,
    sbox: Sequence[int],
    iv: bytes | None = None,
    sbox_name: str = "custom",
) -> EncryptedImageResult:
    """Mengenkripsi byte piksel citra menggunakan ModifiedAES-128 + CBC + PKCS#7."""
    t0 = time.perf_counter()
    cipher = ModifiedAES(sbox, key_size=128)
    ciphertext, iv_used = encrypt_cbc(image_data.pixel_bytes, key, cipher, iv=iv)
    elapsed = time.perf_counter() - t0

    plaintext_len = len(image_data.pixel_bytes)
    preview_arr, preview_img = _build_cipher_preview(
        ciphertext,
        image_data.width,
        image_data.height,
        image_data.mode,
        image_data.channels,
        plaintext_len,
    )
    return EncryptedImageResult(
        ciphertext=ciphertext,
        iv=iv_used,
        width=image_data.width,
        height=image_data.height,
        mode=image_data.mode,
        channels=image_data.channels,
        plaintext_len=plaintext_len,
        preview_array=preview_arr,
        preview_image=preview_img,
        sbox_name=sbox_name,
        source_name=image_data.source_name,
        elapsed_seconds=round(elapsed, 4),
    )


def decrypt_image(
    enc_result: EncryptedImageResult,
    key: bytes,
    sbox: Sequence[int],
) -> ImageData:
    """Mendekripsi paket EncryptedImageResult dan merekonstruksi citra asli."""
    cipher = ModifiedAES(sbox, key_size=128)
    recovered_bytes = decrypt_cbc(enc_result.ciphertext, key, enc_result.iv, cipher)

    if len(recovered_bytes) != enc_result.plaintext_len:
        raise ValueError(
            f"Panjang hasil dekripsi ({len(recovered_bytes)}) tidak sama dengan "
            f"plaintext_len ({enc_result.plaintext_len})."
        )

    shape = (
        (enc_result.height, enc_result.width)
        if enc_result.channels == 1
        else (enc_result.height, enc_result.width, enc_result.channels)
    )
    arr = np.frombuffer(recovered_bytes, dtype=np.uint8).reshape(shape).copy()
    return image_data_from_array(arr, mode=enc_result.mode, source_name=f"recovered_{enc_result.source_name}")


def verify_roundtrip_identical(original: ImageData, recovered: ImageData) -> dict[str, Any]:
    """Memverifikasi apakah citra hasil dekripsi 100% identik byte-for-byte dengan citra asli."""
    meta_match = (
        original.width == recovered.width
        and original.height == recovered.height
        and original.mode == recovered.mode
        and original.channels == recovered.channels
    )
    bytes_identical = original.pixel_bytes == recovered.pixel_bytes
    if meta_match:
        diff = original.pixel_array.astype(np.int16) - recovered.pixel_array.astype(np.int16)
        mse = float(np.mean(diff * diff))
        max_abs_diff = int(np.max(np.abs(diff)))
        arrays_equal = bool(np.array_equal(original.pixel_array, recovered.pixel_array))
    else:
        mse = float("inf")
        max_abs_diff = -1
        arrays_equal = False

    return {
        "identical": bool(meta_match and bytes_identical and arrays_equal),
        "metadata_match": meta_match,
        "bytes_identical": bytes_identical,
        "arrays_equal": arrays_equal,
        "mse": mse,
        "max_abs_diff": max_abs_diff,
    }


def save_encrypted_package(enc_result: EncryptedImageResult, output_path: str | Path) -> Path:
    """Menyimpan paket terenkripsi (ciphertext penuh + IV + metadata) ke JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(enc_result.to_package_dict(), indent=2), encoding="utf-8")
    return path


def load_encrypted_package(input_path: str | Path) -> EncryptedImageResult:
    """Memuat paket terenkripsi dari file JSON."""
    path = Path(input_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return EncryptedImageResult.from_package_dict(data)
