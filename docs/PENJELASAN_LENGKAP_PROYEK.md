# Panduan & Penjelasan Lengkap Proyek Kriptografi Kelompok

**Judul Proyek:** Pengembangan AES-128 Modifikasi Menggunakan S-Box Hasil Konstruksi *Machine Learning* (*Surrogate-Assisted Evolutionary Search*) untuk Enkripsi dan Dekripsi Citra Digital  
**Tim Proyek:** Fiko (Koordinator & 6 Metrik) • Rozi (*Machine Learning* & Evolusi) • Farhan (AES-128 Modifikasi) • Daffa (Pipeline Citra & Aplikasi Streamlit)  
**Paper Referensi (Benchmark Eksternal & Standar Rumus 6 Metrik):** Alamsyah et al. (2025), *"AES S-box modification uses affine matrices exploration for increased S-box strength"*, *Nonlinear Dynamics* 113:3869–3890 (`s11071-024-10414-3.pdf`).

> **Prinsip Utama (Kepatuhan Non-Aljabar):** Proyek ini **TIDAK** menggunakan pendekatan aljabar seperti polinomial ireduksibel $GF(2^8)$, invers perkalian, matriks affine ($K_1 \dots K_{128}$), maupun *seeding* dari AES S-Box. Seluruh S-Box dibangun **100% dari nol (*from scratch*) menggunakan Machine Learning (`scikit-learn`)**. AES Standard dan `S-box_44` dari paper Alamsyah et al. **hanya dipakai sebagai tabel pembanding (*external benchmark*)**.

---

## 1. Gambaran Besar: Sebenarnya Kita Membuat Apa?

Bayangkan kamu punya foto rahasia yang ingin dikunci agar tidak bisa dilihat orang lain tanpa kunci, dan saat dibuka kembali dengan kunci yang benar, foto itu pulih **100% persis sama per piksel**.

Algoritma pengunci standar dunia untuk ini adalah **AES-128**, yang kekuatan utamanya berada pada sebuah tabel pengacak 256 angka bernama **S-Box (Substitution Box)**.

Inilah yang dibangun kelompok kita dari awal sampai akhir:
1. **Membangun S-Box baru 100% dari nol memakai Machine Learning** (*Surrogate-Assisted Evolutionary Optimization / ML-SAEO* berbasis `scikit-learn`: `ExtraTreesRegressor`, `RandomForestRegressor`, `MLPRegressor`).
2. **Mengukur kualitas S-Box secara objektif** dengan **6 metrik kriptografi** resmi (NL, SAC, BIC-NL, BIC-SAC, LAP, DAP) yang rumusnya telah diverifikasi cocok 100% terhadap Tabel 17–19 paper Alamsyah et al. (2025).
3. **Membuktikan kontribusi Machine Learning** melalui studi ablasi: membandingkan langsung **ML-SAEO vs Pure GA (tanpa ML)** pada jumlah evaluasi eksak yang sama persis.
4. **Memasang S-Box hasil ML ke dalam AES-128 Modifikasi** (`SubBytes`, `InvSubBytes`, dan `SubWord` pada *Key Expansion*) dengan mode **CBC + PKCS#7**.
5. **Mengenkripsi & mendekripsi citra nyata** (foto berwarna *Mandrill* `4.2.03.tiff` 512×512 dan foto abu-abu *Clock* `5.1.12_grayscale.tiff` 256×256), membuktikan pemulihan **100% identik (`MSE = 0,0`)**, dan menghitung **Entropy, Histogram, Korelasi Piksel, NPCR, serta UACI**.
6. **Menyajikan seluruh sistem dalam aplikasi web interaktif Streamlit (7 halaman)** di `app.py`.

```mermaid
flowchart LR
    A["1. Populasi Awal 100% Acak<br/>(Tanpa AES / Tanpa Aljabar)"] --> B["2. Ekstraksi 30 Fitur Ringan<br/>& Model ML Surrogate<br/>(ExtraTrees / RF / MLP)"]
    B --> C["3. Screening Pool Kandidat 5x<br/>pakai Akuisisi UCB<br/>(μ + βσ)"]
    C --> D["4. Evaluasi Eksak 6 Metrik<br/>& Pelatihan Online ML<br/>(NL, SAC, BIC, LAP, DAP)"]
    D --> E["5. Pasang S-Box Hasil ML<br/>ke AES-128 Modifikasi<br/>(CBC + PKCS#7)"]
    E --> F["6. Uji Citra Digital & Demo<br/>(Round-Trip, Entropy, NPCR,<br/>UACI, Streamlit)"]
```

---

## 2. Perbedaan Tegas Proyek Kita vs. Paper Referensi Alamsyah et al. (2025)

| Aspek | Paper Alamsyah et al. (2025) | Proyek Kelompok Kita |
| :--- | :--- | :--- |
| **Metode pembuatan S-Box** | **Aljabar:** polinomial ireduksibel $x^8+x^4+x^3+x+1$, invers perkalian $GF(2^8)$, dan eksplorasi matriks affine $8 \times 8 \to$ `S-box_44`. | **100% Machine Learning (Non-Aljabar):** *Surrogate-Assisted Evolutionary Search* (`scikit-learn` `ExtraTrees`/`RandomForest`/`MLP`) dimulai 100% dari permutasi acak murni (`random_scratch`). |
| **Kemandirian dari AES S-Box** | Memakai invers $GF(2^8)$ dan konstanta $C_{\text{AES}}$ milik AES. | **100% bebas dari AES saat konstruksi** (`256/256` byte berbeda dari AES!). AES & `S-box_44` hanya jadi tabel pembanding akhir. |
| **Evaluasi S-Box** | 6 metrik: NL, SAC, BIC-NL, BIC-SAC, LAP, DAP + $S$ & $SV$. | **Persis 6 metrik yang sama** (terverifikasi eksak terhadap Tabel 17–19 paper) + validasi model ML ($R^2$, MAE, RMSE, Spearman $\rho$, *Feature Importances*). |
| **Penerapan Enkripsi Citra & UI** | Tidak dilakukan di paper. | **Lengkap:** AES-128 modifikasi (CBC + PKCS#7), uji citra Mandrill & Clock (round-trip 100% identik, Entropy, Histogram, Korelasi, NPCR, UACI), dan aplikasi Streamlit 7 halaman. |

---

## 3. Konsep Dasar S-Box & Enam Metrik Kriptografi (Bagian Fiko)

File terkait: `src/sbox_core.py`, `src/sbox_metrics.py`, `docs/metric_definitions.md`

### Syarat Mutlak S-Box 8-bit ($16 \times 16 = 256$ entri)
1. **Bijective (1-ke-1):** Setiap angka `0..255` muncul **tepat satu kali**. Kalau ada angka kembar, proses dekripsi tidak mungkin mengembalikan data asal.
2. **Balanced (Seimbang):** Di setiap posisi bit ke-0 sampai ke-7, jumlah bit `0` dan bit `1` sama persis (**128 vs 128**). Permutasi penuh 0–255 otomatis *balanced*, dan tetap dicek eksplisit di `validate_sbox()`.
3. **Inverse S-Box:** Tabel kebalikan $S^{-1}$ sehingga $S^{-1}(S(x)) = x$ untuk seluruh 256 angka, dipakai pada proses dekripsi.

### Makna Sederhana 6 Metrik Kekuatan S-Box
1. **NL (Nonlinearity):** Mengukur seberapa sulit S-Box ditebak dengan persamaan linear (dihitung lewat *Walsh-Hadamard Transform*). Makin tinggi makin bagus (AES = `112`). Kita melaporkan **Vectorial NL** (minimum dari seluruh **255** mask output nonzero — standar ketat!) dan **Coordinate NL** (rata-rata 8 bit output).
2. **SAC (Strict Avalanche Criterion):** Efek domino — jika 1 bit input dibalik, idealnya setiap bit output punya peluang **50% (`0,5`)** untuk berubah. Membentuk matriks $8 \times 8$. Selain `sac_mean` (agar cocok dengan paper), kita menghitung **`sac_mae`** (deviasi rata-rata tiap sel terhadap 0,5) agar nilai ekstrem di sel tidak saling menutupi.
3. **BIC-NL:** Ketidaklinearan untuk seluruh $\binom{8}{2} = 28$ pasangan bit output $(f_j \oplus f_k)$. Makin tinggi makin bagus.
4. **BIC-SAC:** Kemandirian efek domino antar 28 pasangan bit output saat input dibalik (terverifikasi cocok persis Tabel 18 paper). Ideal mendekati `0,5` (`bic_sac_mae` mendekati `0`).
5. **LAP (Linear Approximation Probability):** Bias terbesar yang bisa dipakai serangan linear (konvensi *maximum absolute bias*, Eq. 7 paper). Makin kecil makin bagus (AES = `0,0625`).
6. **DAP (Differential Approximation Probability) & DU:** Peluang terbesar selisih output tertentu muncul dari selisih input tertentu, dihitung dari tabel DDT $256 \times 256$. Nilai maksimumnya disebut **DU (Differential Uniformity)** dan $\text{DAP} = \text{DU} / 256$. Makin kecil makin bagus (AES: `DU=4`, `DAP=0,015625`).

---

## 4. Cara Kerja Pendekatan Machine Learning Kita: ML-SAEO (Bagian Rozi)

File terkait: `src/ml_surrogate.py`, `src/fitness.py`, `src/ga_operators.py`, `src/ga_optimizer.py`, `config/ga_config.yaml`

### Kenapa Kita Memakai *Surrogate-Assisted Machine Learning*?
Ruang kemungkinan S-Box 8-bit bijective adalah $256! \approx 8,5 \times 10^{506}$ — jauh lebih besar dari jumlah atom di alam semesta. Menghitung evaluasi eksak 6 metrik (255 mask WHT + 255 baris DDT) untuk jutaan kandidat secara langsung sangat mahal.

Solusinya adalah **Surrogate-Assisted Evolutionary Optimization (ML-SAEO)**:
1. **Mulai 100% dari Nol (`random_scratch`):** Populasi awal (40 S-Box) dibuat murni secara acak (tidak menyentuh AES sama sekali!).
2. **Ekstraksi 30 Fitur Ringan (`extract_sbox_features_batch`):** Untuk setiap kandidat S-Box, kita mengekstrak **30 fitur cepat** tanpa menghitung evaluasi eksak penuh:
   - WHT ringan pada **64 mask** (8 koordinat + 28 BIC + 28 sampel) + energi spektral `WHT L4` + jumlah puncak `>=28` & `>=24`.
   - Proksi SAC & BIC-SAC dari 8 flip input berbobot-1.
   - Sampel **32 baris DDT** (8× lebih ringan dari 255 baris DDT penuh): nilai maksimum, rata-rata maksimum baris, persentil-90, jumlah sel $\ge 8$ dan $\ge 10$.
   - Fitur struktural: jumlah *fixed points* ($S(x) = x$) dan rata-rata/std *Hamming distance* input-output.
3. **Pelatihan Online Model ML (`SBoxSurrogateModel` via `scikit-learn`):**
   - Setelah 4 generasi *warm-up*, model Machine Learning (`ExtraTreesRegressor` / `RandomForestRegressor` / `MLPRegressor`) dilatih dari arsip S-Box yang sudah dievaluasi eksak.
   - Setiap kali dilatih ulang (setiap 6 generasi), model diuji secara jujur dengan **validasi hold-out 80/20**, mencatat **$R^2$, MAE, RMSE, dan Spearman rank correlation ($\rho$)** serta *Feature Importances*.
4. **Screening Kandidat $5\times$ Lebih Banyak dengan Akuisisi UCB:**
   - Di setiap generasi, alih-alih mengevaluasi 36 anak secara buta, kita membangkitkan pool **`5 × 36 = 180` kandidat baru** (gabungan *crossover* `CX`/`PMX`/`OX` + *multi-swap* + tetangga lokal 1–2 swap di sekitar kandidat terbaik).
   - Model ML memprediksi nilai kualitas $\hat{\mu}(S)$ **beserta tingkat ketidakpastiannya** $\hat{\sigma}(S)$ (dari variasi antar-pohon di *ensemble*), lalu menghitung skor **Upper Confidence Bound (UCB)**:
     $$\text{UCB}(S) = \hat{\mu}(S) + \beta \cdot \hat{\sigma}(S).$$
   - Hanya kandidat dengan skor UCB tertinggi (+ 15% eksplorasi acak agar model ML tetap terkalibrasi) yang dievaluasi eksak dengan 6 metrik, lalu hasilnya dimasukkan kembali ke arsip pelatihan ML (*Online Active Learning*) dan dipilih memakai seleksi elitist $(\mu + \lambda)$!

### Normalisasi 6 Metrik & Fitness Gabungan (`src/fitness.py`)
Keenam metrik dikonversi ke skor kualitas searah $Q_1 \dots Q_6 \in [0, 1]$ (makin dekat `1,0` makin bagus):
- $Q_1 (\text{NL}) = \text{clip}(\text{NL}_{\text{vec}} / 112,\ 0,\ 1)$
- $Q_2 (\text{SAC}) = \max(0,\ 1 - 2 \cdot \text{SAC}_{\text{MAE}})$
- $Q_3 (\text{BIC-NL}) = \text{clip}(\text{BIC-NL}_{\min} / 112,\ 0,\ 1)$
- $Q_4 (\text{BIC-SAC}) = \max(0,\ 1 - 2 \cdot \text{BIC-SAC}_{\text{MAE}})$
- $Q_5 (\text{LAP}) = \max(0,\ 1 - 2 \cdot \text{LAP})$
- $Q_6 (\text{DAP}) = \min(1.0,\ 4.0 / \text{DU})$ *(tajam membedakan DU=4 vs DU=10 vs DU=14)*

Lalu digabungkan dengan **Geometric Mean**:
$$F = \left(\prod_{i=1}^{6} \max(Q_i,\ 10^{-6})\right)^{1/6}$$
agar satu metrik yang buruk langsung menghukum total fitness sehingga model ML mencari S-Box yang **seimbang di semua 6 metrik**.

---

## 5. AES-128 Modifikasi & Pipeline Citra (Bagian Farhan & Daffa)

- **AES-128 Modifikasi (`src/modified_aes.py`, `src/aes_modes.py`):**
  - Membangun AES-128 dari nol (10 putaran: `SubBytes`, `ShiftRows`, `MixColumns`, `AddRoundKey`, dan *Key Expansion*).
  - Mengganti S-Box secara konsisten di **3 tempat**: `SubBytes` (pakai S-Box hasil ML), `InvSubBytes` (pakai *Inverse S-Box* hasil ML), dan `SubWord` pada *Key Expansion*.
  - Terverifikasi 100% lulus **NIST FIPS 197 Known-Answer Tests (Appendix B & C.1)** ketika diuji dengan AES S-Box standar.
  - Menggunakan mode **CBC + PKCS#7 padding** (dengan IV acak `os.urandom(16)` di operasi normal — dilarang keras memakai ECB pada citra karena ECB membocorkan pola gambar!).
- **Pipeline & Metrik Citra (`src/image_pipeline.py`, `src/image_metrics.py`):**
  - Membuka citra (`L`, `RGB`, `RGBA`), mengenkripsi seluruh byte piksel via `encrypt_cbc` milik Farhan, menyimpan **ciphertext penuh + IV + metadata dimensi/mode** (bisa diunduh sebagai `.json`), dan membuat **visual preview terpisah** tanpa pernah memotong byte padding.
  - Memverifikasi dekripsi kembali **100% identik byte-for-byte (`MSE = 0,0`, `Max Abs Diff = 0`)**.
  - Menghitung **Shannon Entropy** (ideal ~`8,0 bit`), **Histogram**, **Korelasi Piksel Bertetangga** (ideal ~`0,000`), serta **NPCR** (~`99,6%`) & **UACI** (~`33,4%`) memakai protokol uji diferensial terkontrol (mengubah tepat 1 piksel pada `(0, 0)` sebesar `+1 mod 256` dengan key & IV sama khusus uji sensitivitas).

---

## 6. Hasil Eksperimen Aktual Lengkap (100% From-Scratch Machine Learning 2-Tahap)

Seluruh angka berikut berasal dari eksekusi program nyata dan tersimpan di `experiments/runs/` & `outputs/`.

### A. Bukti Ablasi Pilot 3-Tingkat: Pure GA vs. ML-SAEO (Tahap 1) vs. ML-MSAO (Tahap 1+2) (`experiments/runs/pilot_comparison.csv`)
Kondisi Tahap 1 identik (`pop=28`, `gen=40`, `seed=42`, anggaran tepat **`988` evaluasi eksak**, 100% *from scratch* tanpa AES), dilanjutkan penambahan Tahap 2 (`ML-SwapNet`):

| Varian | ML Aktif? | Fitness (Geo) | NL (Vec / Coord $\mu$) | SAC (Mean / MAE) | BIC-NL | BIC-SAC MAE | DU | Diff AES | ML Val $R^2$ | ML Spearman $\rho$ | Disaring ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_ga_no_ml` (Kontrol) | Tidak | `0.77995` | `98` / `104.00` | `0.50732` / `0.02979` | 102 | `0.00956` | 10 | `252/256` | — | — | `0` |
| `ml_extra_trees` (Tahap 1) | Ya | `0.78258` | `98` / `105.25` | `0.50122` / `0.02124` | 102 | `0.00851` | 10 | `253/256` | `0.5478` | `0.7580` | `4,440` |
| `ml_random_forest` (Tahap 1) | Ya | `0.78313` | `98` / `102.75` | `0.50293` / `0.01953` | 102 | `0.00816` | 10 | `253/256` | `0.5468` | **`0.8065`** | `4,440` |
| `ml_mlp_neural` (Tahap 1) | Ya | `0.78514` | `98` / `103.50` | `0.50732` / `0.02344` | **104** | **`0.00614`** | 10 | `253/256` | `0.4840` | `0.7848` | `4,440` |
| **`ml_msao_memetic` (Tahap 1+2)** | **Ya (2-Tahap)** | **`0.82758`** | **`102` / `106.25`** | **`0.50171` / `0.01343`** | **104** | `0.01011` | **8** | `254/256` | `0.5478` | `0.7580` | **`442,248`** |

> **Kesimpulan Kunci Ablasi:** Pada anggaran evaluasi eksak yang setara (`988` evaluasi), seluruh 3 model ML Tahap 1 mengungguli Pure GA tanpa ML. Ketika dilanjutkan dengan **Tahap 2 `ML-SwapNet`** (`src/ml_memetic.py`), model ML online menyaring **442.248 kandidat swap**, mendorong Fitness melompat dari `0,78258 → 0,82758`, `NL` naik `98 → 102` (`Coord μ = 106,25`), `DU` turun `10 → 8`, `SAC MAE` turun drastis ke **`0,01343`**, dan `FP/OFP = 0/0`!

### B. Hasil Final Multi-Seed ML-MSAO 2-Tahap (`experiments/runs/multiseed_summary.csv`)
Konfigurasi: Tahap 1 `ExtraTreesRegressor` (`pop=30`, `gen=45`, `CX`) + Tahap 2 `ML-SwapNet` (`Ridge` online, `phase_a=22000`, `phase_b=3500`, Teorema Kunci-NL Eksak $O(\text{cnt}_M)$), **5 random seed**, menyaring **`>1,2 juta` kandidat/seed** via ML:

| Seed | Fitness (Geo) | NL (Vec / Coord $\mu$) | SAC (Mean / MAE) | BIC-NL (Min / Mean) | BIC-SAC (Mean / MAE) | LAP | DAP (DU) | FP / OFP | Diff AES | ML Surrogate $\rho$ | ML SwapNet $\rho$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `0.82810` | **`104`** / `105.50` | **`0.50122`** / `0.02954` | **`104`** / **`105.93`** | **`0.50035`** / `0.01081` | **`0.09375`** | **`0.03125` (8)** | **`0 / 0`** | `255/256` | `0.6822` | `0.5664` |
| `101` | `0.82618` | **`104`** / **`106.50`** | `0.50171` / `0.03735` | **`104`** / `105.50` | `0.50342` / `0.00942` | **`0.09375`** | **`0.03125` (8)** | **`0 / 0`** | `254/256` | `0.6480` | `0.5549` |
| `202` | `0.82377` | `102` / `105.75` | `0.50342` / **`0.01807`** | `102` / `104.36` | `0.50530` / `0.00949` | `0.10156` | **`0.03125` (8)** | **`0 / 0`** | **`256/256`** | `0.6765` | `0.5518` |
| **`303`** | **`0.82866`** | **`104`** / `105.00` | `0.50635` / `0.03076` | **`104`** / `105.50` | `0.50112` / **`0.00753`** | **`0.09375`** | **`0.03125` (8)** | **`0 / 0`** | `255/256` | `0.6602` | `0.4290` |
| `404` | `0.82780` | **`104`** / **`106.50`** | `0.50269` / `0.03149` | **`104`** / `105.86` | `0.50467` / `0.00984` | **`0.09375`** | **`0.03125` (8)** | **`0 / 0`** | `255/256` | **`0.6830`** | **`0.5862`** |

**Keunggulan Utama `ML_MSAO_Best (Seed 303)` vs. Benchmark Eksternal:**
- **Kemandirian 100% Non-Aljabar:** `255/256` byte berbeda dari AES (`1.052/2.048` bit = 51,4%), **`Fixed Points = 0`**, **`Opposite Fixed Points = 0`**, dan hanya `4` siklus permutasi (`[135, 108, 11, 2]`).
- **Tembus Frontier Literatur Non-Aljabar (`NL = 104`, `BIC-NL = 104`, `LAP = 0,09375`, `DU = 8`):** 4 dari 5 seed menembus `NL = 104` (`Coord NL` hingga `106,50`) dan **5 dari 5 seed** mencapai `DU = 8` (`DAP = 0,03125`) serta `FP/OFP = 0/0` — melampaui banyak S-Box non-aljabar di Tabel 20 paper Alamsyah et al. (`Paper SV` hingga **`27,65`** di Seed 404 dan `Paper S` hingga **`0,000785`** di Seed 42 — lebih dekat ke 0 daripada `S-box_44` `0,00155` dan AES `0,00474`!).
- **BIC-SAC Lebih Merata dari AES:** `BIC-SAC MAE = 0,00753` (lebih kecil daripada AES Standar `0,01060` dan `S-box_44` `0,00949`!).
- **Validasi ML Kuat & Stabil:** Surrogate Tahap 1 mencapai `Val R² = 0,43–0,63` dan `Spearman ρ = 0,65–0,68`, sementara SwapNet Tahap 2 mencapai `Spearman ρ = 0,43–0,59` lintas seluruh 5 seed.

### C. Hasil Enkripsi–Dekripsi Citra Digital (`outputs/image_metrics_comparison.csv`)

| Citra Uji (USC-SIPI) | S-Box | Round-Trip | Entropy Asli → Cipher | Chi-Square ($\chi^2 < 293,25$) | Korelasi H Asli → Cipher | NPCR (%) | UACI (%) | Key 1-Bit NPCR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | `AES_Standard` (Benchmark) | Identik (`MSE=0.0`) | `7.7624` → `7.99975` | `273.48` (FAIL ch) | `0.9231` → `0.00028` | `99.5969` (PASS) | `33.4934` (PASS) | `99.6058` |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | `Alamsyah_Sbox44` (Benchmark) | Identik (`MSE=0.0`) | `7.7624` → `7.99975` | `263.40` (PASS) | `0.9231` → `-0.00011` | `99.6054` (PASS) | `33.4526` (PASS) | `99.5987` |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | **`ML_MSAO_Best` (Hasil ML Tim)** | **Identik (`MSE=0.0`)** | `7.7624` → **`7.99978`** | **`256.07` (PASS)** | `0.9231` → `0.00486` | **`99.6070` (PASS)** | **`33.4592` (PASS)** | **`99.6091`** |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | `AES_Standard` (Benchmark) | Identik (`MSE=0.0`) | `6.7057` → `7.99759` | `218.51` (PASS) | `0.9565` → `0.00401` | `99.5590` (FAIL) | `33.3432` (PASS) | `99.5926` |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | `Alamsyah_Sbox44` (Benchmark) | Identik (`MSE=0.0`) | `6.7057` → `7.99714` | `259.86` (PASS) | `0.9565` → `0.00482` | `99.6429` (PASS) | `33.4169` (PASS) | `99.5651` |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | **`ML_MSAO_Best` (Hasil ML Tim)** | **Identik (`MSE=0.0`)** | `6.7057` → **`7.99718`** | **`256.86` (PASS)** | `0.9565` → **`-0.00137`** | **`99.6170` (PASS)** | **`33.5690` (PASS)** | **`99.6353`** |

---

## 7. Cara Menjalankan & Peta File Proyek

```bash
cd /home/kacungsocrates/Documents/Proyek_Kriptografi

# 1. Jalankan seluruh suite pengujian otomatis (unit, ML, AES FIPS 197, citra, integrasi, Streamlit)
.venv/bin/pytest -v

# 2. Jalankan aplikasi web interaktif Streamlit (7 halaman)
.venv/bin/streamlit run app.py

# 3. (Opsional) Jalankan ulang seluruh eksperimen CLI dari nol
.venv/bin/python main.py --step all --workers 2
```

### Peta File Utama
- `src/sbox_core.py` & `src/sbox_metrics.py` (**Fiko**) — validasi *bijective/balanced*, *inverse*, 6 metrik terverifikasi, tabel benchmark eksternal.
- `src/ml_surrogate.py` & `src/ml_memetic.py` (**Rozi**) — Tahap 1 ekstraksi 30 fitur ringan + model `scikit-learn` (`ExtraTrees`, `RandomForest`, `MLP`) + akuisisi UCB; Tahap 2 `ML-SwapNet` (`Ridge` online + Exact Incremental Rank-1 WHT/DDT + Teorema Kunci-NL Eksak $O(\text{cnt}_M)$).
- `src/fitness.py`, `src/ga_operators.py`, `src/ga_optimizer.py` (**Rozi**) — normalisasi $Q_1 \dots Q_6$, *Geometric Mean*, inisialisasi 100% `random_scratch`, operator permutasi, loop ML-MSAO 2-Tahap.
- `src/modified_aes.py`, `src/aes_modes.py` (**Farhan**) — AES-128 injeksi S-Box + mode CBC & PKCS#7.
- `src/image_pipeline.py`, `src/image_metrics.py`, `app.py` (**Daffa**) — enkripsi/dekripsi citra, Entropy/Histogram/Chi-Square/Korelasi/NPCR/UACI/Key 1-Bit, dan UI Streamlit 7 halaman.
- `outputs/sbox/best_ml_sbox.json` — S-Box terbaik hasil Machine Learning 2-Tahap (`ML_MSAO_Best_Seed303`, `NL=104`, `BIC-NL=104`, `DU=8`, `FP/OFP=0/0`, `255/256` byte berbeda dari AES).
- `outputs/charts/` — grafik konvergensi ML-MSAO, scatter plot Prediksi vs Aktual ML, Top-10 *Feature Importances*, heatmap SAC/BIC-SAC, histogram, dan scatter plot korelasi citra.

---

## 8. Persiapan Tanya-Jawab (Q&A) Dosen

1. **Q: Apakah proyek kalian memakai metode aljabar, polinomial, atau matriks affine dari paper Alamsyah?**  
   **A:** **Sama sekali tidak.** Konstruksi S-Box kami 100% berbasis *Machine Learning* 2-Tahap (`ML-SAEO` + `ML-SwapNet` memakai `scikit-learn`) yang dimulai murni dari permutasi acak (`random_scratch`) tanpa *seeding* AES. Hasil akhir kami (`ML_MSAO_Best_Seed303`) berbeda **255 dari 256 byte** dari AES dengan `Fixed Points = 0 / Opposite FP = 0`. Paper Alamsyah et al. hanya digunakan sebagai standar verifikasi rumus 6 metrik dan *benchmark* pembanding eksternal.

2. **Q: Di mana persisnya peran *Machine Learning* pada proyek ini?**  
   **A:** Di dua tahap (`src/ml_surrogate.py` dan `src/ml_memetic.py`):
   - **Tahap 1 (`ML-SAEO`):** Mengekstrak 30 fitur struktural/spektral ringan dan melatih `ExtraTreesRegressor`, `RandomForestRegressor`, dan `MLPRegressor` secara online untuk memprediksi fitness + ketidakpastian UCB ($\hat{\mu} + \beta\hat{\sigma}$), terbukti mengungguli Pure GA pada anggaran 988 evaluasi eksak (`Spearman ρ` hingga `0,8065`).
   - **Tahap 2 (`ML-SwapNet`):** Melatih model regresi `scikit-learn` secara online pada 10 fitur spektral 2-swap (`signed_log1p` target) untuk menyaring `>1,2 juta` kandidat swap per seed sebelum evaluasi eksak inkremental WHT & DDT (`Spearman ρ` hingga `0,5862`), mengakselerasi pencapaian `NL = 104`, `DU = 8`, dan `FP/OFP = 0/0` hingga **8× lebih hemat evaluasi** dibanding pencarian buta.

3. **Q: Mengapa `NL` hasil ML dari nol (`104` vectorial / `105,0–106,5` coord) tetap sedikit di bawah AES (`112`)?**  
   **A:** Itu batas fundamental kriptografi yang terkenal di literatur (Clark 2005, Picek 2016, Freyre-Echevarría 2020, Kuznetsov 2022–2024): `NL = 112` dan `DU = 4` adalah properti eksklusif fungsi invers aljabar $GF(2^8)$. Untuk pendekatan **100% non-aljabar dari permutasi acak** di ruang $256! \approx 8,5 \times 10^{506}$, menembus **`NL = 104` (Vectorial), `Coord NL` hingga `106,50`, `BIC-NL = 104`, `DU = 8`, dan `FP/OFP = 0/0`** sudah berada di **frontier publikasi internasional non-aljabar**, sekaligus mengalahkan AES & `S-box_44` pada kerataan `BIC-SAC MAE` (`0,00753` vs `0,01060`/`0,00949`), Entropy Mandrill (`7,99978` bit), dan keseragaman Chi-Square (`256,07`)!

4. **Q: Mengapa di `src/modified_aes.py` masih ada fungsi `_gf_mul` dengan `0x11B`?**  
   **A:** Fungsi `_gf_mul` itu **bukan** untuk membuat S-Box, melainkan untuk operasi `MixColumns` dan `InvMixColumns` yang memang merupakan bagian wajib dari struktur standar blok cipher AES-128 (FIPS 197). S-Box-nya sendiri 100% diinjeksi dari luar (hasil Machine Learning).
