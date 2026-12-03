# Definisi Matematis Enam Metrik S-Box & Verifikasi Referensi

Dokumen ini mengunci definisi matematis yang dipakai oleh modul `src/sbox_core.py`, `src/sbox_metrics.py`, dan `src/fitness.py` agar seluruh anggota tim (Fiko, Rozi, Farhan, Daffa) memakai konvensi yang identik dan dapat diverifikasi langsung terhadap paper referensi utama:

- **Referensi Utama**: Alamsyah, A. Setiawan, A. T. Putra, K. Budiman, M. A. Muslim, S. N. Salahudin, & B. Prasetiyo (2025). *"AES S-box modification uses affine matrices exploration for increased S-box strength."* Nonlinear Dynamics, 113, 3869–3890. DOI: `10.1007/s11071-024-10414-3` (`s11071-024-10414-3.pdf`).
- **Standar AES**: NIST FIPS 197 (Updated 2023).

---

## 1. Syarat Mutlak Validitas S-Box (Hard Constraints)

Satu S-Box 8-bit direpresentasikan sebagai daftar 256 bilangan bulat $S = [S(0), S(1), \dots, S(255)]$:

1. **Bijective**: Setiap bilangan bulat $y \in \{0, 1, \dots, 255\}$ muncul tepat satu kali sebagai output, sehingga inverse $S^{-1}$ selalu ada dan unik dengan $S^{-1}(S(x)) = x$ untuk seluruh $x \in [0, 255]$.
2. **Balanced** (Alamsyah et al., Eq. 1): Untuk setiap bit keluaran $j \in \{0, \dots, 7\}$,
   $$\#\{x \in \{0,\dots,255\} \mid f_j(x) = 0\} = \#\{x \in \{0,\dots,255\} \mid f_j(x) = 1\} = 128.$$
   Untuk permutasi penuh $0..255$, sifat *balanced* otomatis terpenuhi, tetapi tetap diverifikasi secara eksplisit di `validate_sbox()`.

---

## 2. Definisi Enam Metrik Kriptografi

Misalkan $S: \{0,1\}^8 \to \{0,1\}^8$ dengan bit keluaran $f_0, f_1, \dots, f_7$ ($f_j(x) = (S(x) \gg j) \bmod 2$).

### 2.1 Nonlinearity (NL) — Eq. (5)
Untuk sembarang fungsi Boolean $g: \{0,1\}^8 \to \{0,1\}$, Walsh-Hadamard Transform (WHT) didefinisikan sebagai:
$$W_g(a) = \sum_{x=0}^{255} (-1)^{g(x) \oplus \langle a, x \rangle}, \qquad a \in \{0,\dots,255\},$$
di mana $\langle a, x \rangle = \text{popcount}(a \mathbin{\&} x) \bmod 2$. Nonlinearity fungsi Boolean $g$ adalah jarak Hamming minimum ke seluruh fungsi affine 8-variabel:
$$\text{NL}(g) = 128 - \frac{1}{2} \max_{a \in \{0,\dots,255\}} |W_g(a)|.$$
- **Vectorial NL** (`nl_vectorial`): $\min_{b \in \{1,\dots,255\}} \text{NL}(g_b)$, dengan $g_b(x) = \langle b, S(x) \rangle$ (seluruh 255 *nonzero output masks*, sesuai tuntutan Bab 5 DOCX).
- **Coordinate NL** (`nl_coord_min`, `nl_coord_mean`): minimum dan rata-rata $\text{NL}(f_j)$ atas 8 bit keluaran tunggal $j \in \{0,\dots,7\}$ (dilaporkan pula agar kompatibel dengan Tabel 20 paper).
- **Arah kualitas**: Semakin tinggi semakin baik (AES = `112`, batas teoritis *bent* 8-bit = `120`, batas terbaik diketahui untuk S-Box bijective 8-bit = `112`).

### 2.2 Strict Avalanche Criterion (SAC) — Eq. (6)
Dibentuk matriks dependensi $M \in \mathbb{R}^{8 \times 8}$, di mana entri $(i, j)$ adalah probabilitas bit keluaran ke-$j$ berubah saat bit masukan ke-$i$ dibalik ($e_i = 2^i$):
$$M[i, j] = \frac{1}{256} \sum_{x=0}^{255} \bigl(f_j(x) \oplus f_j(x \oplus e_i)\bigr).$$
- `sac_mean` = $\frac{1}{64} \sum_{i=0}^{7}\sum_{j=0}^{7} M[i, j]$ — definisi ringkasan pada Tabel 10 & 19 Alamsyah et al. (2025).
- `sac_abs_dev` = $|0.5 - \text{sac\_mean}|$.
- `sac_mae` = $\frac{1}{64} \sum_{i,j} |M[i, j] - 0.5|$ — deviasi rata-rata per sel (mencegah sel jauh dari 0.5 saling meniadakan pada rata-rata).
- `sac_max_dev` = $\max_{i,j} |M[i, j] - 0.5|$.
- **Arah kualitas**: Setiap sel matriks mendekati `0.5` (`sac_mae` dan `sac_abs_dev` mendekati `0`).

### 2.3 Bit Independence Criterion — Nonlinearity (BIC-NL)
Untuk seluruh $\binom{8}{2} = 28$ pasangan bit keluaran $(j, k)$ dengan $0 \le j < k < 8$, bentuk fungsi Boolean gabungan $h_{j,k}(x) = f_j(x) \oplus f_k(x)$, lalu hitung $\text{NL}(h_{j,k})$ dengan rumus WHT yang sama:
- `bic_nl_min` = $\min_{j<k} \text{NL}(f_j \oplus f_k)$.
- `bic_nl_mean` = $\frac{1}{28}\sum_{j<k} \text{NL}(f_j \oplus f_k)$.
- **Arah kualitas**: Semakin tinggi semakin baik (AES = `112`).

### 2.4 Bit Independence Criterion — Strict Avalanche Criterion (BIC-SAC)
Untuk setiap pasangan bit keluaran $(j, k)$ dengan $0 \le j < k < 8$, hitung nilai SAC dari fungsi $h_{j,k}(x) = f_j(x) \oplus f_k(x)$ yang dirata-ratakan terhadap seluruh 8 pembalikan bit masukan $e_i$:
$$B[j, k] = B[k, j] = \frac{1}{8} \sum_{i=0}^{7} \left( \frac{1}{256} \sum_{x=0}^{255} \bigl(h_{j,k}(x) \oplus h_{j,k}(x \oplus e_i)\bigr) \right).$$
- `bic_sac_mean` = $\frac{1}{28} \sum_{0 \le j < k < 8} B[j, k]$ — **terverifikasi cocok eksak dengan Tabel 12, 18, dan 19 Alamsyah et al. (2025)**.
- `bic_sac_abs_dev` = $|0.5 - \text{bic\_sac\_mean}|$.
- `bic_sac_mae` = $\frac{1}{28} \sum_{j<k} |B[j, k] - 0.5|$ dan `bic_sac_max_dev` = $\max_{j<k} |B[j, k] - 0.5|$.
- **Arah kualitas**: Setiap elemen off-diagonal mendekati `0.5`.

### 2.5 Linear Approximation Probability (LAP) — Eq. (7)
Menggunakan konvensi **maximum absolute linear bias**:
$$\text{LAP} = \max_{a \neq 0,\ b \neq 0} \left| \frac{\#\{x \in \{0,\dots,255\} \mid \langle a, x \rangle = \langle b, S(x) \rangle\}}{256} - \frac{1}{2} \right| = \frac{1}{512} \max_{a \neq 0,\ b \neq 0} |W_{g_b}(a)|.$$
- **Arah kualitas**: Semakin rendah semakin baik (AES = `0.0625`).
- Catatan: Konvensi ini bukan *correlation* ($2 \times \text{LAP}$) maupun *squared correlation* ($4 \times \text{LAP}^2$).

### 2.6 Differential Approximation Probability (DAP) — Eq. (8)
Dibentuk Difference Distribution Table (DDT) berukuran $256 \times 256$:
$$\text{DDT}[\Delta x, \Delta y] = \#\{x \in \{0,\dots,255\} \mid S(x) \oplus S(x \oplus \Delta x) = \Delta y\}.$$
- **Differential Uniformity (`du`)**: $\text{DU} = \max_{\Delta x \neq 0,\ \Delta y \in [0..255]} \text{DDT}[\Delta x, \Delta y]$.
- **DAP maksimum (`dap`)**: $\text{DAP} = \frac{\text{DU}}{256}$.
- **Arah kualitas**: Semakin rendah semakin baik (AES: $\text{DU} = 4$, $\text{DAP} = 4/256 = 0.015625$).

---

## 3. Metrik Komparasi Sekunder dari Alamsyah et al. (2025)

Digunakan semata-mata sebagai pembanding literatur terhadap Tabel 15 & Tabel 20 paper (bukan fungsi fitness GA):

- **Skor seleksi $S$ (Eq. 9)**:
  $$S = \frac{|\text{SAC}_{\text{mean}} - 0.5| + |\text{BIC-SAC}_{\text{mean}} - 0.5|}{2} \quad (\text{ideal} = 0).$$
- **Strength Value $SV$ (Eq. 20)**:
  $$SV = (120 - \text{NL}_{\text{coord\_mean}}) + |0.5 - \text{SAC}_{\text{mean}}| + (120 - \text{BIC-NL}_{\text{mean}}) + |0.5 - \text{BIC-SAC}_{\text{mean}}| \quad (\text{ideal} = 0).$$

---

## 4. Tabel Verifikasi Benchmark (Hasil Eksak vs. Paper Tabel 19)

| S-Box | NL | SAC (Mean) | BIC-NL | BIC-SAC (Mean) | LAP | DAP (DU) | $S$ (Eq. 9) | $SV$ (Eq. 20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AES Standard** | 112 | 0.50488 | 112 | 0.50460 | 0.0625 | 0.015625 (4) | 0.00474 | 16.00948 |
| **Alamsyah `S-box_44`** | 112 | 0.50073 | 112 | 0.50237 | 0.0625 | 0.015625 (4) | 0.00155 | 16.00310 |
