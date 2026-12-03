# Pengembangan AES-128 Modifikasi Menggunakan S-Box Hasil Konstruksi Machine Learning (Surrogate-Assisted Evolutionary Search) untuk Enkripsi Citra Digital

Proyek kelompok Mata Kuliah Kriptografi (Program Studi Teknik Informatika).

- **Anggota Tim:**
  - **Fiko** — Koordinator, S-Box Core, Validasi & 6 Metrik Kriptografi (`src/sbox_core.py`, `src/sbox_metrics.py`)
  - **Rozi** — Machine Learning Surrogate & Memetic SwapNet (`scikit-learn`), Fitness Gabungan & Optimizer Evolusioner (`src/ml_surrogate.py`, `src/ml_memetic.py`, `src/fitness.py`, `src/ga_operators.py`, `src/ga_optimizer.py`)
  - **Farhan** — Primitif AES-128 Modifikasi & Mode CBC + PKCS#7 (`src/modified_aes.py`, `src/aes_modes.py`)
  - **Daffa** — Pipeline Citra, Metrik Citra & Aplikasi Streamlit (`src/image_pipeline.py`, `src/image_metrics.py`, `app.py`)
- **Paper Referensi (Benchmark Eksternal & Rumus 6 Metrik):** Alamsyah et al. (2025), *"AES S-box modification uses affine matrices exploration for increased S-box strength"*, *Nonlinear Dynamics* 113:3869–3890 (`s11071-024-10414-3.pdf`).

---

## Kepatuhan Metodologi & Batas Klaim Keamanan

> 1. **100% Machine Learning Non-Aljabar (From-Scratch):** Konstruksi S-Box pada proyek ini **tidak** menggunakan metode aljabar (polinomial ireduksibel $GF(2^8)$, invers perkalian, maupun matriks affine) dan **tidak** menggunakan *seeding* AES S-Box. Seluruh kandidat dibangun 100% dari permutasi acak murni (`random_scratch`) lalu diarahkan oleh model **Machine Learning Surrogate** (`ExtraTreesRegressor` / `RandomForestRegressor` / `MLPRegressor` via `scikit-learn`) dengan akuisisi **Upper Confidence Bound (UCB)**. AES Standard dan `S-box_44` hanya digunakan sebagai **benchmark pembanding eksternal**.
> 2. **Batas Klaim Akademik:** Mengganti S-Box AES menghasilkan *cipher modifikasi* untuk penelitian akademik, **bukan** implementasi AES standar FIPS 197 untuk data produksi nyata. Nilai enam metrik S-Box serta Entropy/Histogram/NPCR/UACI merupakan indikator parsial dan bukan bukti keamanan kriptografi menyeluruh.

---

## Setup Lingkungan (Dari Repository Bersih)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Menjalankan Pengujian (`pytest`)

```bash
.venv/bin/pytest -v
```

Seluruh pengujian mencakup:
- Validasi bijective & balanced S-Box serta verifikasi inverse (`tests/test_sbox_core.py`)
- Verifikasi eksak 6 metrik AES & Alamsyah `S-box_44` terhadap Tabel 17–19 paper (`tests/test_sbox_metrics.py`)
- Ekstraksi 30 fitur ML, pelatihan validasi 80/20, prediksi ketidakpastian UCB untuk `ExtraTrees`, `RandomForest`, & `MLP` (`tests/test_ml_surrogate.py`)
- Operator permutasi 100% *from-scratch* (menolak *AES-seeded init*) & determinisme ML-SAEO (`tests/test_ga_operators.py`, `tests/test_ga_optimizer.py`)
- Known-Answer Tests resmi NIST FIPS 197 Appendix B & C.1 + round-trip custom S-Box & CBC (`tests/test_modified_aes.py`)
- Pipeline citra grayscale/RGB/RGBA, round-trip byte-for-byte, Entropy, Histogram, NPCR & UACI (`tests/test_image_pipeline.py`)
- Integrasi end-to-end & smoke test 7 halaman Streamlit (`tests/test_integration.py`, `tests/test_streamlit_smoke.py`)

## Menjalankan Eksperimen CLI (`main.py`)

```bash
# Jalankan seluruh pipeline: baseline -> pilot ML ablation -> multiseed ML-SAEO -> uji citra
.venv/bin/python main.py --step all --workers 2

# Atau jalankan per tahap:
.venv/bin/python main.py --step baseline
.venv/bin/python main.py --step pilot --pilot-pop 28 --pilot-gen 40 --workers 2
.venv/bin/python main.py --step multiseed --seeds 42 101 202 303 404 --pop 40 --gen 90 --model extra_trees --workers 2
.venv/bin/python main.py --step image
```

## Menjalankan Aplikasi Streamlit

```bash
.venv/bin/streamlit run app.py
```

## Google Colab & Deploy Streamlit Community Cloud

- **Link Google Colab Langsung:** [Buka di Google Colab](https://colab.research.google.com/github/fahrurrozi487/Proyek_Kriptografi/blob/main/Proyek_Kriptografi_ML_SBox_AES_Colab.ipynb)
- **Notebook:** [Proyek_Kriptografi_ML_SBox_AES_Colab.ipynb](Proyek_Kriptografi_ML_SBox_AES_Colab.ipynb)
- **Konfigurasi Streamlit Cloud:** `.streamlit/config.toml` + `requirements.txt` sudah siap deploy di [share.streamlit.io](https://share.streamlit.io) dari repo `fahrurrozi487/Proyek_Kriptografi` (branch `main`, main file `app.py`).

---

## Ringkasan Metode Machine Learning 2-Tahap (`src/ml_surrogate.py` + `src/ml_memetic.py`)

1. **Tahap 1 — ML Surrogate-Assisted Evolutionary Search (`ML-SAEO`, `src/ml_surrogate.py`):**
   - **Ekstraksi 30 Fitur Ringan:** 64-mask WHT (8 koordinat + 28 BIC + 28 sampel), statistik spektral (`WHT L4`, jumlah puncak `>=28` & `>=24`), 8-flip SAC & BIC-SAC, 32-baris DDT terstratifikasi, jumlah *fixed points*, dan Hamming distance I/O.
   - **Online Active Learning + UCB Acquisition:** Model `scikit-learn` (`ExtraTreesRegressor` / `RandomForestRegressor` / `MLPRegressor`) dilatih ulang berkala (validasi hold-out 80/20 mencatat $R^2$, MAE, RMSE, Spearman $\rho$) dan menyaring pool kandidat $5\times$ memakai $\text{UCB}(S) = \hat{\mu}(S) + \beta\hat{\sigma}(S)$.
2. **Tahap 2 — ML-Guided Memetic Spectral Refinement (`ML-SwapNet`, `src/ml_memetic.py`):**
   - **Fase 2A (Joint Multi-Objective ML-SwapNet):** Model `scikit-learn` (`Ridge` / `ExtraTrees` / `MLP` pada target `signed_log1p`) dilatih secara online pada 10 fitur spektral & struktural 2-swap untuk menyaring batch 48 kandidat swap per langkah, dipadukan *Exact Incremental Rank-1 WHT* + *Exact Incremental O(254) DDT* + *Smooth Walsh & Differential Cost* (WCF + DCF + SAC + BIC-SAC + FP/OFP).
   - **Fase 2B (Locked-NL Exact-Guard Polish):** Memanfaatkan Teorema $O(\text{cnt}_M)$ ($|\Delta W| \le 4$) untuk mengunci Nonlinearity terbaik secara eksak sambil memoles DU ($\le 8$), SAC MAE, BIC-SAC MAE, BIC-NL, dan mengeliminasi Fixed Point / Opposite Fixed Point (`0/0`).
3. **Normalisasi 6 Metrik & Fitness Gabungan:** $Q_1 \dots Q_6 \in [0, 1]$ (dengan $Q_6 = \min(1, 4/\text{DU})$) digabungkan melalui **Geometric Mean**.
