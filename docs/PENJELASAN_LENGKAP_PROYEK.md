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

## 6. Hasil Eksperimen Aktual Lengkap (100% From-Scratch Machine Learning)

Seluruh angka berikut berasal dari eksekusi program nyata dan tersimpan di `experiments/runs/` & `outputs/`.

### A. Bukti Ablasi Pilot: Machine Learning vs. Tanpa ML (`experiments/runs/pilot_comparison.csv`)
Kondisi identik: `pop=28`, `gen=40`, `seed=42`, anggaran tepat **`988` evaluasi eksak**, 100% *from scratch* (tanpa AES):

| Varian | ML Aktif? | Fitness (Geo) | NL (Vec / Coord $\mu$) | SAC (Mean / MAE) | BIC-NL | BIC-SAC MAE | DU | Diff AES | ML Val $R^2$ | ML Spearman $\rho$ | Disaring ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_ga_no_ml` (Kontrol) | Tidak | `0.77995` | `98` / `104.00` | `0.50732` / `0.02979` | 102 | `0.00956` | 10 | `252/256` | — | — | `0` |
| **`ml_extra_trees`** | **Ya** | **`0.78258`** | `98` / `105.25` | `0.50122` / `0.02124` | 102 | `0.00851` | 10 | `253/256` | `0.5478` | `0.7580` | `4,440` |
| **`ml_random_forest`** | **Ya** | **`0.78313`** | `98` / `102.75` | `0.50293` / `0.01953` | 102 | `0.00816` | 10 | `253/256` | `0.5468` | **`0.8065`** | `4,440` |
| **`ml_mlp_neural`** | **Ya** | **`0.78514`** | `98` / `103.50` | `0.50732` / `0.02344` | **104** | **`0.00614`** | 10 | `253/256` | `0.4840` | `0.7848` | `4,440` |

> **Kesimpulan Kunci Ablasi:** Pada anggaran evaluasi eksak yang sama persis (`988` evaluasi), **seluruh 3 model Machine Learning (`ExtraTrees`, `RandomForest`, `MLP`) secara konsisten mengungguli Pure GA tanpa ML**, memangkas galat `SAC MAE` hingga **34,4%** (`0,02979 → 0,01953`), menaikkan `BIC-NL` hingga `104`, dan mencapai korelasi ranking validasi **Spearman $\rho$ hingga `0,8065`** (serta `0,8108` pada varian *arithmetic*) setelah menyaring **4.440 kandidat** per run!

### B. Hasil Final Multi-Seed ML-SAEO (`experiments/runs/multiseed_summary.csv`)
Konfigurasi: `ExtraTreesRegressor`, `pop=40`, `gen=90`, `CX`, `k=2`, **5 random seed**, menyaring **`15.660` kandidat/seed** lewat model ML:

| Seed | Fitness (Geo) | NL (Vec / Coord $\mu$) | SAC (Mean / MAE) | BIC-NL (Min / Mean) | BIC-SAC (Mean / MAE) | LAP | DAP (DU) | Diff AES | ML Val MAE | ML Spearman $\rho$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `0.79119` | `100` / `103.25` | `0.50195` / **`0.00928`** | `102` / `105.57` | `0.50446` / `0.00823` | `0.10938` | `0.03906` (10) | `253/256` | `0.00325` | `0.4950` |
| `101` | `0.79038` | `100` / **`105.25`** | `0.50293` / `0.02197` | **`104`** / **`106.00`** | **`0.50035`** / `0.00788` | `0.10938` | `0.03906` (10) | **`256/256`** | `0.00282` | `0.5014` |
| `202` | `0.78537` | `98` / `104.25` | `0.49805` / `0.01270` | `102` / `105.00` | `0.50237` / **`0.00670`** | `0.11719` | `0.03906` (10) | `255/256` | `0.00326` | `0.3334` |
| `303` | `0.78509` | `98` / `104.50` | `0.49805` / `0.01318` | `102` / `104.71` | `0.50237` / `0.00725` | `0.11719` | `0.03906` (10) | **`256/256`** | `0.00388` | `0.4062` |
| **`404`** | **`0.79251`** | **`100`** / `104.00` | **`0.49731`** / **`0.01489`** | **`104`** / `105.64` | **`0.50286`** / **`0.00719`** | **`0.10938`** | `0.03906` (10) | **`256/256`** | `0.00356` | **`0.6880`** |

**Perbandingan Langsung `ML_SAEO_Best (Seed 404)` vs. Benchmark Eksternal:**
- **Kemandirian 100%:** `256/256` byte berbeda dari AES (1.028/2.048 bit berbeda = 50,2%, ideal untuk konstruksi independen!).
- **Kualitas Avalanche Unggul:** `ML_SAEO_Best` mencapai **`SAC MAE = 0,01489`** (jauh lebih rata dibanding AES Standar `0,02637` dan `S-box_44` `0,02515`!) dan **`BIC-SAC MAE = 0,00719`** (juga lebih rendah dari AES `0,01060` dan `S-box_44` `0,00949`!).
- **Posisi terhadap Literatur (Tabel 20 Alamsyah et al.):** `Coord NL = 104,00` (dan `105,25` di seed 101), `BIC-NL Mean = 105,64` (`106,00` di seed 101), serta `SV = 30,36` (`28,75` di seed 101) — **sebanding bahkan melampaui banyak S-Box non-aljabar/chaotic yang dipublikasikan pada Tabel 20 paper** (seperti Ref [8] `SV=33,25`, [9] `31,83`, [13] `32,05`, [23] `31,97`, [27] `33,50`, [28] `34,18`, [34] `32,64`, [35] `36,78`)!
- **Catatan Diagnostik ML yang Cerdas:** Pada generasi akhir (gen 90), `ML Val MAE` sangat kecil (`0,0028–0,0036`) dan `Spearman ρ` tetap tinggi (`0,688`), sementara nilai $R^2$ mengecil (`~0,11–0,14`) semata-mata karena populasi sudah konvergen di rentang fitness sangat sempit sehingga varians target $\text{Var}(y)$ sangat kecil.

### C. Hasil Enkripsi–Dekripsi Citra Digital (`outputs/image_metrics_comparison.csv`)

| Citra Uji (USC-SIPI) | S-Box | Round-Trip | Entropy Asli → Cipher | Korelasi H Asli → Cipher | NPCR (%) | UACI (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | `AES_Standard` (Benchmark) | Identik (`MSE=0.0`) | `7.7624` → `7.99975` | `0.9231` → `0.00028` | `99.5969` | `33.4934` |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | `Alamsyah_Sbox44` (Benchmark) | Identik (`MSE=0.0`) | `7.7624` → `7.99975` | `0.9231` → `-0.00011` | `99.6054` | `33.4526` |
| **Mandrill** (`4.2.03.tiff`, 512×512 RGB) | **`ML_SAEO_Best` (Hasil ML Tim)** | **Identik (`MSE=0.0`)** | `7.7624` → **`7.99976`** | `0.9231` → **`-0.00028`** | **`99.6076`** | **`33.5185`** |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | `AES_Standard` (Benchmark) | Identik (`MSE=0.0`) | `6.7057` → `7.99759` | `0.9565` → `0.00401` | `99.5590` | `33.3432` |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | `Alamsyah_Sbox44` (Benchmark) | Identik (`MSE=0.0`) | `6.7057` → `7.99714` | `0.9565` → `0.00482` | `99.6429` | `33.4169` |
| **Clock** (`5.1.12_grayscale.tiff`, 256×256 L) | **`ML_SAEO_Best` (Hasil ML Tim)** | **Identik (`MSE=0.0`)** | `6.7057` → **`7.99739`** | `0.9565` → **`0.00087`** | **`99.5834`** | **`33.5215`** |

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
- `src/ml_surrogate.py` (**Rozi**) — ekstraksi 30 fitur ringan + model `scikit-learn` (`ExtraTrees`, `RandomForest`, `MLP`) + validasi 80/20 + akuisisi UCB.
- `src/fitness.py`, `src/ga_operators.py`, `src/ga_optimizer.py` (**Rozi**) — normalisasi $Q_1 \dots Q_6$, *Geometric Mean*, inisialisasi 100% `random_scratch`, operator permutasi, loop ML-SAEO $(\mu + \lambda)$.
- `src/modified_aes.py`, `src/aes_modes.py` (**Farhan**) — AES-128 injeksi S-Box + mode CBC & PKCS#7.
- `src/image_pipeline.py`, `src/image_metrics.py`, `app.py` (**Daffa**) — enkripsi/dekripsi citra, Entropy/Histogram/Korelasi/NPCR/UACI, dan UI Streamlit 7 halaman.
- `outputs/sbox/best_ml_sbox.json` — S-Box terbaik hasil Machine Learning (`Seed 404`, `256/256` byte berbeda dari AES).
- `outputs/charts/` — grafik konvergensi ML-SAEO, scatter plot Prediksi vs Aktual ML, Top-10 *Feature Importances*, heatmap SAC/BIC-SAC, dan histogram citra.

---

## 8. Persiapan Tanya-Jawab (Q&A) Dosen

1. **Q: Apakah proyek kalian memakai metode aljabar, polinomial, atau matriks affine dari paper Alamsyah?**  
   **A:** **Sama sekali tidak.** Konstruksi S-Box kami 100% berbasis *Machine Learning* (*Surrogate-Assisted Evolutionary Search* memakai `scikit-learn`) yang dimulai murni dari permutasi acak (`random_scratch`) tanpa *seeding* AES. Hasil akhir kami (`ML_SAEO_Best`) berbeda **256 dari 256 byte** dari AES. Paper Alamsyah et al. hanya kami gunakan sebagai standar verifikasi rumus 6 metrik dan *benchmark* pembanding eksternal.

2. **Q: Di mana persisnya peran *Machine Learning* pada proyek ini?**  
   **A:** Di `src/ml_surrogate.py` dan `src/ga_optimizer.py`: kami mengekstrak 30 fitur struktural/spektral ringan dari S-Box, lalu melatih model regresi `scikit-learn` (`ExtraTreesRegressor`, `RandomForestRegressor`, dan `MLPRegressor`) secara online untuk memprediksi fitness 6 metrik beserta ketidakpastiannya ($\hat{\mu} + \beta\hat{\sigma}$ / UCB). Model ML menyaring 5× lebih banyak kandidat (15.660 kandidat per seed) sebelum evaluasi eksak. Studi ablasi kami membuktikan bahwa ketiga model ML secara konsisten mengungguli GA tanpa ML pada anggaran evaluasi yang sama.

3. **Q: Mengapa `NL` hasil ML dari nol (`100` vectorial / `104–105,25` coord) lebih rendah dari AES (`112`)?**  
   **A:** Itu fenomena fundamental kriptografi yang jujur: `NL = 112` dan `DU = 4` pada AES/`S-box_44` berasal dari sifat aljabar khusus invers perkalian di $GF(2^8)$. Pendekatan non-aljabar *from-scratch* (seperti ML, *chaotic maps*, dan metaheuristik) memang umumnya berada di kisaran `NL = 100–108` dan `DU = 8–12` (terlihat jelas di Tabel 20 paper Alamsyah et al., di mana 25+ studi non-aljabar berada di `NL = 100,8–108,5`). Menariknya, S-Box hasil ML kami justru mencapai **`SAC MAE` (`0,01489`) dan `BIC-SAC MAE` (`0,00719`) yang lebih merata daripada AES Standar (`0,02637` dan `0,01060`)**, serta performa enkripsi citra (Entropy `7,99976`, NPCR `99,61%`, UACI `33,52%`) yang setara dengan AES Standar!

4. **Q: Mengapa di `src/modified_aes.py` masih ada fungsi `_gf_mul` dengan `0x11B`?**  
   **A:** Fungsi `_gf_mul` itu **bukan** untuk membuat S-Box, melainkan untuk operasi `MixColumns` dan `InvMixColumns` yang memang merupakan bagian wajib dari struktur standar blok cipher AES-128 (FIPS 197). S-Box-nya sendiri 100% diinjeksi dari luar (hasil Machine Learning).
