# Kontrak Antarmuka Antarmodul (API Contracts)

Dokumen ini menetapkan antarmuka resmi antara modul Fiko, Rozi, Farhan, dan Daffa setelah pembaruan ke pendekatan **Machine Learning Surrogate-Assisted Evolutionary Search (`scikit-learn`) 100% from-scratch (non-aljabar, tanpa seeding AES)**.

## 1. Fiko — `src/sbox_core.py` & `src/sbox_metrics.py`
- `get_aes_sbox() -> list[int]` *(HANYA untuk benchmark evaluasi eksternal)*
- `get_alamsyah_sbox44() -> list[int]` *(HANYA untuk benchmark evaluasi eksternal)*
- `validate_sbox(sbox: Sequence[int]) -> SBoxValidationResult`
- `inverse_sbox(sbox: Sequence[int]) -> list[int]`
- `reshape_sbox_16x16(sbox: Sequence[int]) -> list[list[int]]`
- `hamming_distance_sbox(sbox_a: Sequence[int], sbox_b: Sequence[int]) -> dict[str, float | int]`
- `evaluate_sbox(sbox: Sequence[int], include_matrices: bool = True) -> dict[str, Any]`

### Key Stabil pada `evaluate_sbox()`
- `nl_vectorial` (`int`) — minimum NL dari 255 nonzero output masks
- `nl_coord_min` (`int`), `nl_coord_mean` (`float`) — ringkasan 8 bit keluaran
- `sac_mean` (`float`), `sac_abs_dev` (`float`), `sac_mae` (`float`), `sac_max_dev` (`float`)
- `bic_nl_min` (`int`), `bic_nl_mean` (`float`)
- `bic_sac_mean` (`float`), `bic_sac_abs_dev` (`float`), `bic_sac_mae` (`float`), `bic_sac_max_dev` (`float`)
- `lap` (`float`) — maximum absolute linear bias
- `dap` (`float`), `du` (`int`) — maximum differential probability & differential uniformity
- `paper_s` (`float`), `paper_sv` (`float`) — Eq. (9) & Eq. (20) Alamsyah et al. (2025)
- Opsional saat `include_matrices=True`: `sac_matrix` (8×8), `bic_sac_matrix` (8×8), `coord_nl_values` (8), `bic_nl_values` (28)

## 2. Rozi — `src/ml_surrogate.py`, `src/ml_memetic.py`, `src/fitness.py`, `src/ga_operators.py`, `src/ga_optimizer.py`
- `extract_sbox_features(sbox: Sequence[int]) -> np.ndarray` *(30 fitur ringan untuk model ML)*
- `extract_sbox_features_batch(sboxes: Sequence[Sequence[int]]) -> np.ndarray`
- `SBoxSurrogateModel(model_type: str = "extra_trees", n_estimators: int = 80, random_state: int = 42)`
  - `.fit(X, y, retrain_step=0) -> dict[str, Any]` *(hold-out 80/20: `val_r2`, `val_mae`, `val_rmse`, `val_spearman`)*
  - `.predict_with_uncertainty(X) -> tuple[np.ndarray, np.ndarray]`
  - `.score_candidates(X, ucb_beta=0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]`
- `MLSwapRegressor(model_type: str = "ridge", random_state: int = 42)` *(online swap-value predictor 10 fitur pada target `signed_log1p`)*
- `run_ml_memetic_refinement(initial_sbox, *, seed=42, phase_a_evals=18000, phase_b_evals=2500, ...) -> MLMemeticResult` *(Tahap 2 ML-SwapNet + Locked-NL Exact-Guard Polish)*
- `compute_fitness(metrics: dict[str, Any], fitness_cfg: dict[str, Any] | None = None) -> FitnessResult`
- `initialize_population(config: dict[str, Any], rng: random.Random | None = None) -> list[list[int]]` *(hanya mode `random_scratch`)*
- `run_ga(config: dict[str, Any], evaluator=None, progress_callback=None) -> GAResult` *(menjalankan ML-SAEO/ML-MSAO bila `ml_surrogate.enabled=True` atau Pure GA ablasi bila `False`, memuat `ml_summary` termasuk `memetic_refinement`)*

## 3. Farhan — `src/modified_aes.py`, `src/aes_modes.py`
- `ModifiedAES(sbox: Sequence[int], key_size: int = 128)`
  - `.encrypt_block(block: bytes, key: bytes) -> bytes`
  - `.decrypt_block(block: bytes, key: bytes) -> bytes`
  - `.expand_key(key: bytes) -> list[tuple[int, ...]]`
- `pkcs7_pad(data: bytes, block_size: int = 16) -> bytes`
- `pkcs7_unpad(data: bytes, block_size: int = 16) -> bytes`
- `encrypt_cbc(data: bytes, key: bytes, cipher: ModifiedAES, iv: bytes | None = None) -> tuple[bytes, bytes]`
- `decrypt_cbc(ciphertext: bytes, key: bytes, iv: bytes, cipher: ModifiedAES) -> bytes`

## 4. Daffa — `src/image_pipeline.py`, `src/image_metrics.py`, `app.py`
- `load_image(source: str | Path | bytes | Image.Image) -> ImageData`
- `encrypt_image(image_data: ImageData, key: bytes, sbox: Sequence[int], iv: bytes | None = None) -> EncryptedImageResult`
- `decrypt_image(enc_result: EncryptedImageResult, key: bytes, sbox: Sequence[int]) -> ImageData`
- `verify_roundtrip_identical(original: ImageData, recovered: ImageData) -> dict[str, Any]`
- `calculate_image_metrics(original: ImageData, enc_result: EncryptedImageResult, key: bytes, sbox: Sequence[int]) -> dict[str, Any]`
