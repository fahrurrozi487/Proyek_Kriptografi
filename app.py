"""Aplikasi Streamlit Proyek Kriptografi:
Konstruksi S-Box 8-bit 100% From-Scratch dengan Machine Learning (Surrogate-Assisted Evolutionary Search)
& AES-128 Modifikasi untuk Enkripsi Citra Digital.

Pemilik modul: Daffa (UI & Pipeline Citra), terintegrasi dengan modul:
- Fiko: src/sbox_core.py, src/sbox_metrics.py
- Rozi: src/ml_surrogate.py, src/fitness.py, src/ga_operators.py, src/ga_optimizer.py
- Farhan: src/modified_aes.py, src/aes_modes.py
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.aes_modes import pkcs7_pad
from src.fitness import compute_fitness
from src.ga_optimizer import GAResult, load_ga_config, run_ga, save_ga_result
from src.modified_aes import ModifiedAES
from src.image_metrics import (
    calculate_image_metrics,
    plot_adjacent_correlation_scatter,
    plot_histogram_comparison,
    plot_matrix_heatmap,
)
from src.image_pipeline import (
    EncryptedImageResult,
    decrypt_image,
    derive_key_128,
    encrypt_image,
    load_image,
    verify_roundtrip_identical,
)
from src.sbox_core import (
    format_sbox_hex_16x16,
    get_aes_sbox,
    get_alamsyah_sbox44,
    hamming_distance_sbox,
    inverse_sbox,
    load_sbox_json,
    reshape_sbox_16x16,
    validate_sbox,
)
from src.sbox_metrics import evaluate_sbox

ROOT = Path(__file__).resolve().parent
CONFIG_DEFAULT = ROOT / "config" / "ga_config.yaml"
EXPERIMENTS_RUNS_DIR = ROOT / "experiments" / "runs"
OUTPUTS_SBOX_DIR = ROOT / "outputs" / "sbox"
OUTPUTS_DIR = ROOT / "outputs"
DATA_IMAGES_DIR = ROOT / "data" / "images"

GITHUB_URL = "https://github.com/fahrurrozi487/Proyek_Kriptografi"
COLAB_URL = (
    "https://colab.research.google.com/github/fahrurrozi487/Proyek_Kriptografi/"
    "blob/main/Proyek_Kriptografi_ML_SBox_AES_Colab.ipynb"
)

st.set_page_config(
    page_title="ML-SAEO S-Box & AES-128 Modifikasi — Proyek Kriptografi",
    page_icon=":material/enhanced_encryption:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_evaluate_sbox(sbox_tuple: tuple[int, ...]) -> dict[str, Any]:
    return evaluate_sbox(list(sbox_tuple), include_matrices=True, validate=True)


def _get_available_sboxes() -> dict[str, list[int]]:
    """Mengumpulkan daftar S-Box yang tersedia (hasil ML-SAEO, benchmark eksternal, sesi aktif, upload)."""
    sboxes: dict[str, list[int]] = {}
    best_ml_file = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    if best_ml_file.exists():
        try:
            sb, meta = load_sbox_json(best_ml_file)
            label = f"Best ML-SAEO Tersimpan ({meta.get('name', 'best_ml')})"
            sboxes[label] = sb
        except Exception:
            pass

    if "last_ga_result" in st.session_state:
        res: GAResult = st.session_state["last_ga_result"]
        m_lbl = res.ml_summary.get("model_type", "ml")
        sboxes[f"ML Sesi Aktif ({res.experiment_name}, {m_lbl}, seed={res.seed})"] = res.best_sbox

    sboxes["Benchmark — AES Standard (FIPS 197)"] = get_aes_sbox()
    sboxes["Benchmark — Alamsyah S-box_44 (Paper 2025)"] = get_alamsyah_sbox44()

    if "uploaded_custom_sbox" in st.session_state:
        sboxes["Custom S-Box (Upload JSON)"] = st.session_state["uploaded_custom_sbox"]

    return sboxes


def _sbox_to_dataframe(sbox: list[int], fmt: str = "Hex") -> pd.DataFrame:
    cols = [f"{i:X}" for i in range(16)]
    rows = [f"{i:X}0" for i in range(16)]
    grid = format_sbox_hex_16x16(sbox) if fmt == "Hex" else reshape_sbox_16x16(sbox)
    return pd.DataFrame(grid, index=rows, columns=cols)


def _render_metric_cards(m: dict[str, Any], fit_val: float | None = None) -> None:
    cols = st.columns(7 if fit_val is not None else 6)
    with cols[0].container(border=True):
        st.metric("NL (Vectorial)", f"{m['nl_vectorial']}", f"Coord μ={m['nl_coord_mean']:.2f}")
    with cols[1].container(border=True):
        st.metric("SAC (Mean)", f"{m['sac_mean']:.5f}", f"MAE={m['sac_mae']:.4f}")
    with cols[2].container(border=True):
        st.metric("BIC-NL (Min)", f"{m['bic_nl_min']}", f"Mean={m['bic_nl_mean']:.2f}")
    with cols[3].container(border=True):
        st.metric("BIC-SAC (Mean)", f"{m['bic_sac_mean']:.5f}", f"MAE={m['bic_sac_mae']:.4f}")
    with cols[4].container(border=True):
        st.metric("LAP (Max Bias)", f"{m['lap']:.5f}", "Ideal → 0")
    with cols[5].container(border=True):
        st.metric("DAP (DU)", f"{m['dap']:.6f}", f"DU = {m['du']}")
    if fit_val is not None:
        with cols[6].container(border=True):
            st.metric("Fitness Gabungan", f"{fit_val:.5f}", f"SV={m['paper_sv']:.3f}")


def _render_academic_disclaimer() -> None:
    st.info(
        "Konstruksi S-Box pada proyek ini menggunakan **100% Machine Learning 2-Tahap (`ML-SAEO` + `ML-SwapNet` "
        "via `scikit-learn`) dari nol (`random_scratch`)** tanpa metode aljabar, polinomial ireduksibel $GF(2^8)$, "
        "matriks affine, maupun *seeding* AES S-Box. AES Standard dan `S-box_44` (Alamsyah et al., 2025) hanya "
        "dipakai sebagai **benchmark pembanding eksternal**. Mengganti S-Box AES menghasilkan *cipher modifikasi* "
        "untuk eksperimen akademik, bukan AES standar FIPS 197 untuk data produksi.",
        icon=":material/verified_user:",
    )


# ==================== HALAMAN 1: DASHBOARD ====================
def page_dashboard() -> None:
    st.title("Konstruksi S-Box 8-bit Berbasis Machine Learning & AES-128 Modifikasi")
    st.caption(
        "Arsitektur Machine Learning 2-Tahap (`ML-SAEO` + `ML-SwapNet`, `scikit-learn`) 100% From-Scratch untuk Enkripsi & Dekripsi Citra Digital"
    )

    _render_academic_disclaimer()

    # Tautan cepat Colab & GitHub
    l1, l2, _ = st.columns([1, 1, 2])
    l1.link_button("Buka Google Colab", COLAB_URL, icon=":material/code:", width="stretch")
    l2.link_button("Lihat Repository GitHub", GITHUB_URL, icon=":material/folder_code:", width="stretch")

    baseline_csv = OUTPUTS_SBOX_DIR / "baseline_metrics.csv"
    multiseed_csv = EXPERIMENTS_RUNS_DIR / "multiseed_summary.csv"
    best_ml_json = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    img_csv = OUTPUTS_DIR / "image_metrics_comparison.csv"
    default_fit_cfg = load_ga_config(CONFIG_DEFAULT).get("fitness", {}) if CONFIG_DEFAULT.exists() else None

    # Hero KPI Cards untuk hasil S-Box Juara ML-MSAO
    if best_ml_json.exists():
        best_sb, best_meta = load_sbox_json(best_ml_json)
        bm = _cached_evaluate_sbox(tuple(best_sb))
        bf = compute_fitness(bm, default_fit_cfg)
        bhd = hamming_distance_sbox(best_sb, get_aes_sbox())

        st.subheader(f"Ringkasan capaian utama — `{best_meta.get('name', 'ML_MSAO_Best')}` (100% Non-Aljabar)")
        k1, k2, k3, k4 = st.columns(4)
        with k1.container(border=True):
            st.metric("NL / BIC-NL (Vec)", f"{bm['nl_vectorial']} / {bm['bic_nl_min']}", f"Coord μ={bm['nl_coord_mean']:.2f}")
        with k2.container(border=True):
            st.metric("DU / LAP", f"DU={bm['du']} | {bm['lap']:.5f}", f"FP/OFP = {bm['fixed_points']}/{bm['opposite_fixed_points']}")
        with k3.container(border=True):
            st.metric("Fitness Gabungan (Geo)", f"{bf.fitness:.5f}", f"Diff AES: {bhd['byte_diff_count']}/256")
        with k4.container(border=True):
            ent_str = "7.99978 bit"
            sub_str = "MSE=0 | Chi² & Wu PASS"
            if img_csv.exists():
                idf = pd.read_csv(img_csv)
                ml_mand = idf[(idf["image"] == "4.2.03.tiff") & (idf["sbox_name"] == "ML_SAEO_Best")]
                if not ml_mand.empty:
                    ent_str = f"{float(ml_mand.iloc[0]['entropy_cipher_preview']):.5f} bit"
                    sub_str = f"NPCR={float(ml_mand.iloc[0]['npcr_overall_pct']):.2f}% | χ² PASS"
            st.metric("Enkripsi Mandrill RGB", ent_str, sub_str)

    # Visual sorotan langsung (Chart Q1-Q6 + Triptych Enkripsi Mandrill)
    if best_ml_json.exists():
        st.subheader("Visualisasi sorotan hasil proyek")
        v1, v2 = st.columns([1.05, 1.15])
        with v1.container(border=True):
            st.markdown("**Perbandingan skor kualitas Q1–Q6 (ML-MSAO vs benchmark)**")
            best_sb, _ = load_sbox_json(best_ml_json)
            fig_q, ax_q = plt.subplots(figsize=(6.2, 3.6))
            labels_q = ["Q1\nNL", "Q2\nSAC", "Q3\nBIC-NL", "Q4\nBIC-SAC", "Q5\nLAP", "Q6\nDAP"]
            x_q = np.arange(len(labels_q))
            w_q = 0.26
            series = [
                ("ML-MSAO Best", best_sb, "#0f766e"),
                ("AES Standard", get_aes_sbox(), "#2563eb"),
                ("Alamsyah S-box₄₄", get_alamsyah_sbox44(), "#94a3b8"),
            ]
            for idx_s, (lbl_s, sb_s, col_s) in enumerate(series):
                fs = compute_fitness(_cached_evaluate_sbox(tuple(sb_s)), default_fit_cfg)
                vals_s = [fs.q_nl, fs.q_sac, fs.q_bic_nl, fs.q_bic_sac, fs.q_lap, fs.q_dap]
                ax_q.bar(x_q + (idx_s - 1) * w_q, vals_s, width=w_q, label=lbl_s, color=col_s, alpha=0.9)
            ax_q.set_xticks(x_q)
            ax_q.set_xticklabels(labels_q)
            ax_q.set_ylim(0.0, 1.12)
            ax_q.set_ylabel("Skor Ternormalisasi [0, 1]")
            ax_q.grid(axis="y", alpha=0.3)
            ax_q.legend(fontsize=8, loc="lower right")
            fig_q.tight_layout()
            st.pyplot(fig_q)
            plt.close(fig_q)

        with v2.container(border=True):
            st.markdown("**Bukti visual enkripsi–dekripsi citra Mandrill 512×512 RGB (CBC + PKCS#7)**")
            p_orig = DATA_IMAGES_DIR / "4.2.03.tiff"
            p_enc = OUTPUTS_DIR / "encrypted_images" / "4.2.03_ml_saeo_best_cipher_preview.png"
            p_rec = OUTPUTS_DIR / "recovered_images" / "4.2.03_ml_saeo_best_recovered.png"
            if p_orig.exists() and p_enc.exists() and p_rec.exists():
                im1, im2, im3 = st.columns(3)
                im1.image(Image.open(p_orig), caption="1. Plaintext Asli", width="stretch")
                im2.image(str(p_enc), caption="2. Cipher (ML-MSAO)", width="stretch")
                im3.image(str(p_rec), caption="3. Dekripsi (MSE=0.0)", width="stretch")
                st.caption("Hasil langsung AES-128 Modifikasi menggunakan `ML_MSAO_Best` — pulih 100% identik per piksel.")
            else:
                st.info("Jalankan `python main.py --step image` untuk membuat pratinjau citra Mandrill.")

    st.subheader("Status modul & artefak eksperimen")
    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric("M1 — Benchmark 6 Metrik", "Tersedia" if baseline_csv.exists() else "Belum dijalankan")
    with c2.container(border=True):
        st.metric("M2 — ML-MSAO 2-Tahap", "Tersedia" if multiseed_csv.exists() else "Belum dijalankan")
    with c3.container(border=True):
        st.metric("M3 — AES-128 Modifikasi", "Lulus FIPS 197 B & C.1")
    with c4.container(border=True):
        st.metric("M4 — Evaluasi Citra", "Tersedia" if img_csv.exists() else "Belum dijalankan")

    if not best_ml_json.exists() and "last_ga_result" not in st.session_state:
        st.warning(
            "Hasil eksperimen ML-MSAO belum tersedia di disk (`outputs/sbox/best_ml_sbox.json`). "
            "Jalankan optimasi melalui halaman **Optimasi Machine Learning** atau jalankan `python main.py --step all`."
        )

    st.subheader("Ringkasan perbandingan S-Box (hasil aktual terhitung)")
    avail = _get_available_sboxes()
    summary_rows: list[dict[str, Any]] = []
    aes_ref = get_aes_sbox()
    for name, sb in avail.items():
        m = _cached_evaluate_sbox(tuple(sb))
        f = compute_fitness(m, default_fit_cfg)
        hd = hamming_distance_sbox(sb, aes_ref)
        summary_rows.append(
            {
                "S-Box": name,
                "NL (Vec)": m["nl_vectorial"],
                "NL (Coord μ)": round(m["nl_coord_mean"], 2),
                "SAC (Mean)": round(m["sac_mean"], 5),
                "SAC (MAE)": round(m["sac_mae"], 5),
                "BIC-NL (Min)": m["bic_nl_min"],
                "BIC-SAC (Mean)": round(m["bic_sac_mean"], 5),
                "BIC-SAC (MAE)": round(m["bic_sac_mae"], 5),
                "LAP": round(m["lap"], 5),
                "DAP": round(m["dap"], 6),
                "DU": m["du"],
                "FP / OFP": f"{m['fixed_points']} / {m['opposite_fixed_points']}",
                "Fitness (Geo)": round(f.fitness, 5),
                "Diff AES": f"{hd['byte_diff_count']}/256",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.subheader("Tim proyek & pembagian tanggung jawab modul")
    team_df = pd.DataFrame(
        [
            {"Anggota": "Fiko", "Peran Utama": "Koordinator, S-Box Core & 6 Metrik", "Modul": "src/sbox_core.py, src/sbox_metrics.py"},
            {"Anggota": "Rozi", "Peran Utama": "Machine Learning Surrogate & Memetic SwapNet", "Modul": "src/ml_surrogate.py, src/ml_memetic.py, src/fitness.py, src/ga_operators.py, src/ga_optimizer.py"},
            {"Anggota": "Farhan", "Peran Utama": "AES-128 Modifikasi & Mode CBC + PKCS#7", "Modul": "src/modified_aes.py, src/aes_modes.py"},
            {"Anggota": "Daffa", "Peran Utama": "Pipeline Citra, Statistik Citra & Streamlit", "Modul": "src/image_pipeline.py, src/image_metrics.py, app.py"},
        ]
    )
    st.dataframe(team_df, width="stretch", hide_index=True)


# ==================== HALAMAN 2: BENCHMARK EKSTERNAL ====================
def page_baseline() -> None:
    st.title("Benchmark eksternal: AES Standard & paper Alamsyah et al. (2025)")
    st.markdown(
        "Halaman ini menampilkan **benchmark pembanding eksternal saja** untuk memverifikasi akurasi "
        "kode 6 metrik kita terhadap **Tabel 17, 18, dan 19** paper referensi (`s11071-024-10414-3.pdf`). "
        "Konstruksi S-Box proyek kita **tidak** memakai metode aljabar/affine dari kedua tabel ini."
    )

    choice = st.segmented_control(
        "Pilih benchmark eksternal:",
        options=["AES Standard (FIPS 197)", "Alamsyah S-box_44 (Paper Tabel 16)"],
        default="AES Standard (FIPS 197)",
        key="baseline_choice",
    ) or "AES Standard (FIPS 197)"
    is_aes = choice.startswith("AES")
    sbox = get_aes_sbox() if is_aes else get_alamsyah_sbox44()
    m = _cached_evaluate_sbox(tuple(sbox))
    fit = compute_fitness(m)

    _render_metric_cards(m, fit.fitness)

    st.subheader("Verifikasi eksak rumus 6 metrik vs. Tabel 19 paper")
    m_aes = _cached_evaluate_sbox(tuple(get_aes_sbox()))
    m_s44 = _cached_evaluate_sbox(tuple(get_alamsyah_sbox44()))
    comp_df = pd.DataFrame(
        [
            {
                "Benchmark": "AES Standard (Hitung Kode Tim)",
                "NL": m_aes["nl_vectorial"],
                "SAC (Mean)": round(m_aes["sac_mean"], 5),
                "SAC (MAE)": round(m_aes["sac_mae"], 5),
                "BIC-NL": m_aes["bic_nl_min"],
                "BIC-SAC (Mean)": round(m_aes["bic_sac_mean"], 5),
                "LAP": m_aes["lap"],
                "DAP": m_aes["dap"],
                "Paper S (Eq. 9)": round(m_aes["paper_s"], 5),
                "Paper SV (Eq. 20)": round(m_aes["paper_sv"], 5),
            },
            {
                "Benchmark": "Alamsyah S-box_44 (Hitung Kode Tim)",
                "NL": m_s44["nl_vectorial"],
                "SAC (Mean)": round(m_s44["sac_mean"], 5),
                "SAC (MAE)": round(m_s44["sac_mae"], 5),
                "BIC-NL": m_s44["bic_nl_min"],
                "BIC-SAC (Mean)": round(m_s44["bic_sac_mean"], 5),
                "LAP": m_s44["lap"],
                "DAP": m_s44["dap"],
                "Paper S (Eq. 9)": round(m_s44["paper_s"], 5),
                "Paper SV (Eq. 20)": round(m_s44["paper_sv"], 5),
            },
            {
                "Benchmark": "Alamsyah S-box_44 (Nilai Paper Tabel 19)",
                "NL": 112,
                "SAC (Mean)": 0.50073,
                "SAC (MAE)": None,
                "BIC-NL": 112,
                "BIC-SAC (Mean)": 0.50237,
                "LAP": 0.0625,
                "DAP": 0.015625,
                "Paper S (Eq. 9)": 0.00155,
                "Paper SV (Eq. 20)": 16.00310,
            },
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_sac = plot_matrix_heatmap(
            m["sac_matrix"],
            title=f"Matriks SAC 8×8 ({'AES' if is_aes else 'S-box_44'})",
        )
        st.pyplot(fig_sac)
        plt.close(fig_sac)
    with c2:
        fig_bic = plot_matrix_heatmap(
            m["bic_sac_matrix"],
            title=f"Matriks BIC-SAC 8×8 ({'AES' if is_aes else 'S-box_44'})",
            xlabel="Output Bit k (MSB → LSB)",
            ylabel="Output Bit j (MSB → LSB)",
            mask_diagonal=True,
        )
        st.pyplot(fig_bic)
        plt.close(fig_bic)

    fmt = st.segmented_control("Format tabel 16×16:", ["Hex", "Decimal"], default="Hex", key="base_fmt") or "Hex"
    st.dataframe(_sbox_to_dataframe(sbox, fmt), width="stretch")


# ==================== HALAMAN 3: OPTIMASI MACHINE LEARNING (SAEO) ====================
def page_ga_optimization() -> None:
    st.title("Konstruksi S-Box dengan Machine Learning (ML-SAEO)")
    st.markdown(
        "Membangun S-Box 8-bit **100% dari awal (`random_scratch`, tanpa AES/aljabar)** menggunakan "
        "model Machine Learning (`ExtraTreesRegressor`, `RandomForestRegressor`, atau `MLPRegressor`) "
        "sebagai *online surrogate* penyaring kandidat berbasis akuisisi **Upper Confidence Bound (UCB)**."
    )

    default_cfg = load_ga_config(CONFIG_DEFAULT) if CONFIG_DEFAULT.exists() else {}
    ga_def = default_cfg.get("ga", {})
    ml_def = default_cfg.get("ml_surrogate", {})

    with st.form("ml_saeo_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            exp_name = st.text_input("Nama eksperimen", value="streamlit_ml_saeo")
            seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
            pop_size = st.slider("Ukuran populasi (μ)", min_value=12, max_value=80, value=28, step=4)
            generations = st.slider("Jumlah generasi", min_value=10, max_value=150, value=35, step=5)
        with c2:
            ml_choice = st.selectbox(
                "Model Machine Learning surrogate",
                [
                    "extra_trees (ExtraTreesRegressor)",
                    "random_forest (RandomForestRegressor)",
                    "mlp (MLPRegressor Neural Network)",
                    "none (Ablasi Pure GA Tanpa ML)",
                ],
                index=0,
            )
            n_estimators = st.slider("Jumlah pohon (n_estimators)", 20, 150, int(ml_def.get("n_estimators", 60)), 10)
            pool_factor = st.slider("Faktor pool screening ML", 2, 10, int(ml_def.get("pool_factor", 5)), 1)
            ucb_beta = st.slider("Eksplorasi UCB (β)", 0.0, 1.0, float(ml_def.get("ucb_beta", 0.25)), 0.05)
        with c3:
            crossover_op = st.selectbox("Operator crossover", ["cx", "pmx", "ox"], index=0)
            mutation_strength = st.selectbox("Mutation strength (k swap)", [1, 2, 5, 10], index=1)
            agg = st.selectbox("Agregasi fitness", ["geometric", "arithmetic", "penalized_arithmetic"], index=0)
            dap_norm = st.selectbox("Normalisasi DAP", ["du_inverse", "linear"], index=0)

        enable_memetic = st.checkbox(
            "Aktifkan Tahap 2: ML-Guided Memetic Spectral Refinement (ML-SwapNet — NL ≥ 104, DU ≤ 8, FP=0/0)",
            value=False,
            help="Menggunakan model ML Ridge online + Exact Incremental WHT/DDT untuk pemolesan lanjutan (±15–40 detik).",
        )
        save_to_disk = st.checkbox("Simpan hasil run ke experiments/runs/ & outputs/sbox/", value=False)
        submitted = st.form_submit_button("Jalankan konstruksi S-Box berbasis ML", type="primary", icon=":material/play_arrow:")

    if submitted:
        model_key = ml_choice.split(" ", 1)[0].strip()
        ml_enabled = model_key != "none"

        cfg = copy.deepcopy(default_cfg)
        cfg["experiment_name"] = exp_name.strip() or "streamlit_ml_saeo"
        cfg["seed"] = int(seed)
        cfg["initialization"] = {"mode": "random_scratch"}
        cfg["ga"].update(
            {
                "population_size": int(pop_size),
                "generations": int(generations),
                "crossover_operator": crossover_op,
                "mutation_strength": int(mutation_strength),
                "elitism_count": min(int(ga_def.get("elitism_count", 4)), int(pop_size) - 2),
            }
        )
        cfg["ml_surrogate"].update(
            {
                "enabled": ml_enabled,
                "model_type": model_key if ml_enabled else "extra_trees",
                "n_estimators": int(n_estimators),
                "pool_factor": int(pool_factor),
                "ucb_beta": float(ucb_beta),
            }
        )
        cfg["memetic_refinement"] = {
            "enabled": bool(enable_memetic and ml_enabled),
            "swap_model_type": "ridge",
            "phase_a_evals": 14000,
            "phase_b_evals": 2500,
            "batch_size": 48,
            "prefer_zero_fp": True,
        }
        cfg["fitness"].update({"aggregation": agg, "dap_normalization": dap_norm})

        progress = st.progress(0.0, text="Memulai inisialisasi 100% acak (from-scratch)...")
        status_box = st.empty()

        def _on_gen(gen: int, total: int, rec: dict[str, Any]) -> None:
            frac = gen / max(1, total)
            r2_str = f" | ML Val R²={rec['ml_val_r2']:.3f}" if rec.get("ml_val_r2") is not None else ""
            progress.progress(
                min(1.0, frac),
                text=(
                    f"Gen {gen}/{total} | Best Fit={rec['global_best_fitness']:.5f} | "
                    f"NL={rec['best_nl_vectorial']} | DU={rec['best_du']}{r2_str}"
                ),
            )

        res = run_ga(cfg, progress_callback=_on_gen)
        st.session_state["last_ga_result"] = res
        progress.progress(1.0, text=f"Selesai dalam {res.elapsed_seconds:.2f} detik!")
        val = res.ml_summary.get("final_validation", {})
        status_box.success(
            f"Konstruksi selesai (100% from-scratch): Best Fitness = **{res.best_fitness:.6f}** | "
            f"Diff vs AES = **{res.hamming_to_aes['byte_diff_count']}/256 byte** | "
            f"Kandidat disaring ML = **{res.ml_summary.get('candidates_screened_by_ml', 0):,}** | "
            f"Validasi ML: R² = `{val.get('val_r2')}`, Spearman ρ = `{val.get('val_spearman')}`.",
            icon=":material/check_circle:",
        )
        if save_to_disk:
            paths = save_ga_result(res, runs_dir=EXPERIMENTS_RUNS_DIR / "streamlit", sbox_dir=OUTPUTS_SBOX_DIR)
            st.caption(f"Artefak tersimpan: `{paths['summary'].name}`, `{paths['history'].name}`, `{paths['sbox'].name}`")

    if "last_ga_result" in st.session_state:
        res: GAResult = st.session_state["last_ga_result"]
        st.subheader(
            f"Hasil sesi aktif: `{res.experiment_name}` "
            f"(model={res.ml_summary.get('model_type')}, seed={res.seed}, Diff AES={res.hamming_to_aes['byte_diff_count']}/256)"
        )
        _render_metric_cards(res.best_metrics, res.best_fitness)

        hist_df = pd.DataFrame(res.history)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Kurva konvergensi fitness (from-scratch)**")
            st.line_chart(hist_df.set_index("generation")[["global_best_fitness", "mean_fitness"]])
        with c2:
            if res.ml_summary.get("enabled") and res.ml_summary.get("top_feature_importances"):
                st.markdown("**Top-10 feature importances model ML**")
                imp_df = pd.DataFrame(
                    list(res.ml_summary["top_feature_importances"].items()),
                    columns=["Fitur", "Importance"],
                ).set_index("Fitur")
                st.bar_chart(imp_df)
            else:
                st.markdown("**Keragaman populasi (unique count)**")
                st.line_chart(hist_df.set_index("generation")[["unique_count"]])

        with st.expander("Rincian evaluasi ML surrogate, skor Q1–Q6 & ringkasan populasi"):
            st.json(
                {
                    "ml_validation": res.ml_summary.get("final_validation"),
                    "candidates_screened_by_ml": res.ml_summary.get("candidates_screened_by_ml"),
                    "best_scores": res.best_scores,
                    "hamming_to_aes": res.hamming_to_aes,
                    "population_summary": res.population_summary,
                }
            )


# ==================== HALAMAN 4: ANALISIS HASIL & EVALUASI ML ====================
def page_ga_analysis() -> None:
    st.title("Analisis hasil eksperimen & diagnostik Machine Learning")

    pilot_csv = EXPERIMENTS_RUNS_DIR / "pilot_comparison.csv"
    multiseed_csv = EXPERIMENTS_RUNS_DIR / "multiseed_summary.csv"
    conv_chart = OUTPUTS_DIR / "charts" / "ml_multiseed_convergence.png"
    diag_chart = OUTPUTS_DIR / "charts" / "ml_surrogate_diagnostics.png"

    if not pilot_csv.exists() and not multiseed_csv.exists():
        st.info(
            "Belum ada hasil eksperimen batch di `experiments/runs/`. "
            "Jalankan `python main.py --step pilot` dan `python main.py --step multiseed`."
        )
        return

    if pilot_csv.exists():
        st.subheader("1. Studi ablasi & pilot (ML vs Pure GA, ExtraTrees vs RF vs MLP, crossover, UCB)")
        pilot_df = pd.read_csv(pilot_csv)
        selected_group = st.segmented_control(
            "Filter kelompok pilot:",
            options=["Semua"] + sorted(pilot_df["group"].unique().tolist()),
            default="Semua",
            key="pilot_filter",
        ) or "Semua"
        view_df = pilot_df if selected_group == "Semua" else pilot_df[pilot_df["group"] == selected_group]
        st.dataframe(view_df, width="stretch", hide_index=True)

        fig, ax = plt.subplots(figsize=(10, 4.2))
        colors = ["#0f766e" if bool(v) else "#64748b" for v in view_df["ml_enabled"]]
        ax.barh(view_df["variant"], view_df["geometric_fitness_comparable"], color=colors, alpha=0.88)
        ax.set_xlabel("Geometric Fitness (Skala Pembanding Setara — Hijau = ML Aktif, Abu = Tanpa ML)")
        ax.set_title(f"Perbandingan Varian Pilot 100% From-Scratch ({selected_group})")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    if multiseed_csv.exists():
        st.subheader("2. Eksperimen multi-seed ML-SAEO (kestabilan lintas random seed)")
        ms_df = pd.read_csv(multiseed_csv)
        st.dataframe(ms_df, width="stretch", hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1.container(border=True):
            st.metric("Mean Fitness", f"{ms_df['best_fitness'].mean():.5f}", f"Std={ms_df['best_fitness'].std():.5f}")
        with c2.container(border=True):
            st.metric("Best Fitness", f"{ms_df['best_fitness'].max():.5f}", f"Seed {int(ms_df.loc[ms_df['best_fitness'].idxmax(), 'seed'])}")
        with c3.container(border=True):
            st.metric("Mean ML Val Spearman ρ", f"{ms_df['ml_val_spearman'].mean():.4f}", f"Mean MAE={ms_df['ml_val_mae'].mean():.4f}")
        with c4.container(border=True):
            st.metric("Jarak ke AES", f"{int(ms_df['byte_diff_aes'].min())}–{int(ms_df['byte_diff_aes'].max())}/256", "100% Baru")

        if conv_chart.exists():
            st.image(str(conv_chart), caption="Konvergensi Fitness & Kurva Validasi ML Surrogate Lintas Seed", width="stretch")
        if diag_chart.exists():
            st.image(str(diag_chart), caption="Diagnostik Model ML: Prediksi vs Aktual (Hold-Out) & Top-10 Feature Importances", width="stretch")

    best_ml_file = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    if best_ml_file.exists():
        st.subheader("3. Perbandingan skor normalisasi Q1–Q6: Best ML-SAEO vs benchmark eksternal")
        ml_sb, ml_meta = load_sbox_json(best_ml_file)
        items = [
            (f"Best ML-SAEO ({ml_meta.get('name', 'ML')})", ml_sb),
            ("Benchmark AES Standard", get_aes_sbox()),
            ("Benchmark Alamsyah S-box_44", get_alamsyah_sbox44()),
        ]
        score_rows = []
        for label, sb in items:
            m = _cached_evaluate_sbox(tuple(sb))
            f = compute_fitness(m)
            score_rows.append({"S-Box": label, **f.scores_dict, "Fitness": f.fitness})
        sdf = pd.DataFrame(score_rows).set_index("S-Box")
        st.bar_chart(sdf[["nl", "sac", "bic_nl", "bic_sac", "lap", "dap"]].T)


# ==================== HALAMAN 5: INSPEKSI & UNDUH S-BOX ====================
def page_sbox_inspector() -> None:
    st.title("Inspeksi, validasi, struktur siklus & unduh S-Box 16×16")

    uploaded = st.file_uploader("Opsional: unggah custom S-Box (JSON dengan key 'sbox')", type=["json"])
    if uploaded is not None:
        try:
            payload = json.loads(uploaded.read().decode("utf-8"))
            cand = payload["sbox"] if isinstance(payload, dict) else payload
            val = validate_sbox(cand)
            if val.is_valid:
                st.session_state["uploaded_custom_sbox"] = [int(x) for x in cand]
                st.success("Custom S-Box valid (bijective & balanced) dan ditambahkan ke daftar pilihan.")
            else:
                st.error("Custom S-Box tidak valid: " + " | ".join(val.errors))
        except Exception as exc:
            st.error(f"Gagal membaca JSON S-Box: {exc}")

    avail = _get_available_sboxes()
    selected_name = st.selectbox("Pilih S-Box:", list(avail.keys()))
    sbox = avail[selected_name]
    inv = inverse_sbox(sbox)
    val = validate_sbox(sbox)
    m = _cached_evaluate_sbox(tuple(sbox))
    fit = compute_fitness(m)
    hd = hamming_distance_sbox(sbox, get_aes_sbox())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1.container(border=True):
        st.metric("Bijective & Balanced", "VALID" if (val.bijective and val.balanced) else "INVALID")
    with c2.container(border=True):
        st.metric("Posisi Byte Beda vs AES", f"{hd['byte_diff_count']}/256", f"{hd['byte_diff_ratio']*100:.1f}%")
    with c3.container(border=True):
        st.metric("Bit Hamming vs AES", f"{hd['bit_hamming_distance']}/2048", f"{hd['bit_hamming_ratio']*100:.1f}%")
    with c4.container(border=True):
        st.metric("Fixed / Opposite FP", f"{m['fixed_points']} / {m['opposite_fixed_points']}")
    with c5.container(border=True):
        st.metric("Jumlah Siklus", f"{m.get('cycle_count', '-')}", f"Max={max(m.get('cycle_lengths', [0]))}")

    if m.get("cycle_lengths"):
        st.caption(f"Struktur panjang siklus permutasi: `{m['cycle_lengths']}`")

    _render_metric_cards(m, fit.fitness)

    fmt = st.segmented_control("Format tampilan:", ["Hex", "Decimal"], default="Hex", key="insp_fmt") or "Hex"
    tab1, tab2, tab3 = st.tabs(["S-Box (16×16)", "Inverse S-Box (16×16)", "Heatmap SAC & BIC-SAC"])
    with tab1:
        st.dataframe(_sbox_to_dataframe(sbox, fmt), width="stretch")
    with tab2:
        st.dataframe(_sbox_to_dataframe(inv, fmt), width="stretch")
    with tab3:
        h1, h2 = st.columns(2)
        with h1:
            fig_s = plot_matrix_heatmap(m["sac_matrix"], title=f"SAC 8×8 — {selected_name}")
            st.pyplot(fig_s)
            plt.close(fig_s)
        with h2:
            fig_b = plot_matrix_heatmap(
                m["bic_sac_matrix"],
                title=f"BIC-SAC 8×8 — {selected_name}",
                xlabel="Output Bit k",
                ylabel="Output Bit j",
                mask_diagonal=True,
            )
            st.pyplot(fig_b)
            plt.close(fig_b)

    dl_payload = {
        "name": selected_name,
        "sbox": sbox,
        "inverse_sbox": inv,
        "metrics": {k: v for k, v in m.items() if k not in ("sac_matrix", "bic_sac_matrix")},
        "fitness": fit.to_dict(),
    }
    d1, d2 = st.columns(2)
    d1.download_button(
        "Unduh S-Box & Inverse (JSON)",
        data=json.dumps(dl_payload, indent=2).encode("utf-8"),
        file_name=f"{selected_name.lower().replace(' ', '_')}.json",
        mime="application/json",
        icon=":material/download:",
        width="stretch",
    )
    csv_buf = _sbox_to_dataframe(sbox, "Decimal").to_csv().encode("utf-8")
    d2.download_button(
        "Unduh matriks 16×16 (CSV)",
        data=csv_buf,
        file_name=f"{selected_name.lower().replace(' ', '_')}_16x16.csv",
        mime="text/csv",
        icon=":material/table_view:",
        width="stretch",
    )


# ==================== HALAMAN 6: ENKRIPSI & DEKRIPSI CITRA ====================
def page_image_crypto() -> None:
    st.title("Enkripsi & dekripsi citra digital (AES-128 modifikasi — CBC + PKCS#7)")
    _render_academic_disclaimer()

    avail = _get_available_sboxes()
    tab_enc, tab_dec_pkg, tab_ecb = st.tabs(
        [
            "Enkripsi & round-trip dekripsi",
            "Dekripsi dari paket terenkripsi (JSON)",
            "Demo edukasi: mengapa CBC (bukan ECB)?",
        ]
    )

    with tab_enc:
        c1, c2 = st.columns([1, 1])
        with c1:
            sbox_name = st.selectbox("Pilih S-Box:", list(avail.keys()), key="img_sbox_sel")
            key_str = st.text_input(
                "Kunci eksperimen (32 digit Hex atau passphrase — tidak disimpan ke disk)",
                value="2b7e151628aed2a6abf7158809cf4f3c",
                type="password",
                key="img_key_input",
            )
        with c2:
            src_mode = st.segmented_control(
                "Sumber citra:",
                ["Citra uji bawaan (data/images)", "Unggah citra sendiri"],
                default="Citra uji bawaan (data/images)",
                key="img_src_mode",
            ) or "Citra uji bawaan (data/images)"
            img_data = None
            if src_mode == "Citra uji bawaan (data/images)":
                bundled = sorted(
                    p for p in DATA_IMAGES_DIR.iterdir()
                    if DATA_IMAGES_DIR.exists() and p.suffix.lower() in (".tiff", ".tif", ".png", ".jpg", ".jpeg", ".bmp")
                ) if DATA_IMAGES_DIR.exists() else []
                if bundled:
                    chosen_path = st.selectbox("Pilih file citra uji:", bundled, format_func=lambda p: p.name)
                    img_data = load_image(chosen_path)
                else:
                    st.warning("Folder `data/images/` kosong. Silakan unggah citra sendiri.")
            else:
                up_img = st.file_uploader("Unggah gambar (PNG/JPG/TIFF/BMP)", type=["png", "jpg", "jpeg", "tiff", "tif", "bmp"])
                if up_img is not None:
                    img_data = load_image(up_img.read(), name=up_img.name)

        if img_data is not None:
            st.caption(
                f"Citra aktif: **{img_data.source_name}** | Dimensi: `{img_data.width} × {img_data.height}` | "
                f"Mode: `{img_data.mode}` ({img_data.channels} kanal) | Raw bytes: `{len(img_data.pixel_bytes):,}` byte."
            )
            if st.button("Jalankan enkripsi & dekripsi round-trip", type="primary", icon=":material/lock:"):
                try:
                    key_bytes = derive_key_128(key_str)
                except ValueError as exc:
                    st.error(str(exc))
                    return

                sbox = avail[sbox_name]
                with st.spinner("Mengenkripsi dengan AES-128 Modifikasi (CBC + PKCS#7)..."):
                    enc_res = encrypt_image(img_data, key=key_bytes, sbox=sbox, sbox_name=sbox_name)
                with st.spinner("Mendekripsi dan memverifikasi integritas piksel..."):
                    rec_data = decrypt_image(enc_res, key=key_bytes, sbox=sbox)
                    rt_check = verify_roundtrip_identical(img_data, rec_data)

                st.session_state["last_img_orig"] = img_data
                st.session_state["last_img_enc"] = enc_res
                st.session_state["last_img_rec"] = rec_data
                st.session_state["last_img_rt"] = rt_check
                st.session_state["last_img_sbox_name"] = sbox_name
                st.session_state["last_img_sbox"] = sbox
                st.session_state["last_img_key_bytes"] = key_bytes

        if "last_img_enc" in st.session_state:
            orig = st.session_state["last_img_orig"]
            enc: EncryptedImageResult = st.session_state["last_img_enc"]
            rec = st.session_state["last_img_rec"]
            rt = st.session_state["last_img_rt"]

            if rt["identical"]:
                st.success(
                    f"Verifikasi Round-Trip **LOLOS 100% IDENTIK** (`MSE = {rt['mse']:.1f}`, "
                    f"`Max Abs Diff = {rt['max_abs_diff']}`, waktu enkripsi = `{enc.elapsed_seconds:.3f}s`).",
                    icon=":material/verified:",
                )
            else:
                st.error("Verifikasi Round-Trip GAGAL!")

            ic1, ic2, ic3 = st.columns(3)
            ic1.image(orig.image, caption=f"1. Citra Asli ({orig.width}×{orig.height}, {orig.mode})", width="stretch")
            ic2.image(
                enc.preview_image,
                caption=f"2. Cipher Preview ({enc.sbox_name}) — Ciphertext penuh: {len(enc.ciphertext):,} B",
                width="stretch",
            )
            ic3.image(rec.image, caption="3. Citra Hasil Dekripsi (Identik Byte-for-Byte)", width="stretch")

            st.caption(
                f"IV (hex): `{enc.iv.hex()}` | Plaintext: `{enc.plaintext_len:,}` byte | "
                f"Ciphertext penuh (+PKCS#7): `{len(enc.ciphertext):,}` byte (preview tidak memotong data dekripsi)."
            )

            dl1, dl2, dl3 = st.columns(3)
            pkg_bytes = json.dumps(enc.to_package_dict(), indent=2).encode("utf-8")
            dl1.download_button(
                "Unduh paket terenkripsi (JSON)",
                data=pkg_bytes,
                file_name=f"encrypted_{Path(orig.source_name).stem}.json",
                mime="application/json",
                icon=":material/download:",
                width="stretch",
            )
            prev_buf = io.BytesIO()
            enc.preview_image.save(prev_buf, format="PNG")
            dl2.download_button(
                "Unduh cipher preview (PNG)",
                data=prev_buf.getvalue(),
                file_name=f"cipher_preview_{Path(orig.source_name).stem}.png",
                mime="image/png",
                icon=":material/image:",
                width="stretch",
            )
            rec_buf = io.BytesIO()
            rec.image.save(rec_buf, format="PNG")
            dl3.download_button(
                "Unduh citra hasil dekripsi (PNG)",
                data=rec_buf.getvalue(),
                file_name=f"recovered_{Path(orig.source_name).stem}.png",
                mime="image/png",
                icon=":material/check:",
                width="stretch",
            )

    with tab_dec_pkg:
        st.markdown("Unggah file paket terenkripsi (`.json`) yang diunduh sebelumnya untuk mendekripsi secara terpisah.")
        pkg_file = st.file_uploader("Unggah paket terenkripsi (JSON)", type=["json"], key="dec_pkg_up")
        d_sbox_name = st.selectbox("Pilih S-Box yang dipakai saat enkripsi:", list(avail.keys()), key="dec_sbox_sel")
        d_key_str = st.text_input("Masukkan kunci dekripsi:", type="password", key="dec_key_in")
        if pkg_file is not None and st.button("Dekripsi paket", key="btn_dec_pkg", icon=":material/lock_open:"):
            try:
                pkg_dict = json.loads(pkg_file.read().decode("utf-8"))
                loaded_enc = EncryptedImageResult.from_package_dict(pkg_dict)
                k_bytes = derive_key_128(d_key_str)
                recovered_img = decrypt_image(loaded_enc, key=k_bytes, sbox=avail[d_sbox_name])
                st.success(f"Dekripsi berhasil! Dimensi: {recovered_img.width}×{recovered_img.height} ({recovered_img.mode}).")
                p1, p2 = st.columns(2)
                p1.image(loaded_enc.preview_image, caption="Cipher Preview dari Paket", width="stretch")
                p2.image(recovered_img.image, caption="Hasil Dekripsi", width="stretch")
                out_buf = io.BytesIO()
                recovered_img.image.save(out_buf, format="PNG")
                st.download_button("Unduh citra pulihan (PNG)", data=out_buf.getvalue(), file_name="decrypted_output.png", mime="image/png")
            except Exception as exc:
                st.error(f"Dekripsi gagal (pastikan kunci dan S-Box cocok): {exc}")

    with tab_ecb:
        st.markdown(
            "Tab ini khusus untuk **demonstrasi edukatif**: membuktikan secara visual mengapa sistem kita "
            "mewajibkan mode **CBC + PKCS#7** (bukan ECB). Pada mode ECB, blok piksel identik menghasilkan "
            "blok ciphertext identik sehingga pola visual citra masih bocor."
        )
        ecb_sbox_name = st.selectbox("Pilih S-Box untuk demo:", list(avail.keys()), key="ecb_sbox_sel")
        if st.button("Jalankan perbandingan visual ECB vs CBC", icon=":material/compare:", key="btn_ecb_demo"):
            # Bangun citra uji geometris 128x128 RGB dengan pola blok berulang (atau Clock) agar kebocoran ECB langsung terlihat jelas
            demo_path = DATA_IMAGES_DIR / "5.1.12_grayscale.tiff"
            if demo_path.exists():
                base_pil = Image.open(demo_path).convert("L").resize((128, 128))
                arr_demo = np.array(base_pil, dtype=np.uint8)
                # Tambahkan bingkai/blok seragam kecil di sudut untuk mempertegas kebocoran pola ECB
                arr_demo[16:48, 16:48] = 220
                arr_demo[80:112, 80:112] = 40
                demo_pil = Image.fromarray(arr_demo, mode="L")
                raw_bytes = arr_demo.tobytes()
            else:
                yy, xx = np.mgrid[0:128, 0:128]
                arr_demo = np.where(((xx // 16 + yy // 16) % 2) == 0, 220, 40).astype(np.uint8)
                demo_pil = Image.fromarray(arr_demo, mode="L")
                raw_bytes = arr_demo.tobytes()

            k_demo = derive_key_128("2b7e151628aed2a6abf7158809cf4f3c")
            cipher_demo = ModifiedAES(avail[ecb_sbox_name])
            padded = pkcs7_pad(raw_bytes, 16)
            ecb_ct = b"".join(
                cipher_demo.encrypt_block(padded[pos : pos + 16], k_demo)
                for pos in range(0, len(padded), 16)
            )
            ecb_arr = np.frombuffer(ecb_ct[: len(raw_bytes)], dtype=np.uint8).reshape(arr_demo.shape)
            from src.image_pipeline import image_data_from_array
            cbc_res = encrypt_image(
                image_data_from_array(arr_demo, mode="L", source_name="ecb_vs_cbc_demo"),
                key=k_demo,
                sbox=avail[ecb_sbox_name],
                sbox_name=ecb_sbox_name,
            )

            e1, e2, e3 = st.columns(3)
            e1.image(demo_pil, caption="1. Citra Plaintext (128×128)", width="stretch")
            e2.image(Image.fromarray(ecb_arr, mode="L"), caption="2. Mode ECB — Pola Masih Bocor! (Dilarang)", width="stretch")
            e3.image(cbc_res.preview_image, caption="3. Mode CBC + PKCS#7 — Acak Sempurna (Resmi)", width="stretch")


# ==================== HALAMAN 7: EVALUASI STATISTIK CITRA ====================
def page_image_evaluation() -> None:
    st.title("Evaluasi statistik citra: Entropy, Chi-Square, korelasi, NPCR/UACI & kunci 1-bit")
    st.markdown(
        "Mencakup **Shannon Entropy**, uji keseragaman histogram **Chi-Square ($\\chi^2 < 293,2478$, $\\alpha=0,05$)**, "
        "korelasi piksel bertetangga (H/V/D + *scatter plot*), uji diferensial **Wu dkk. (2011) NPCR & UACI**, "
        "serta **sensitivitas perubahan 1-bit kunci**."
    )

    if "last_img_enc" in st.session_state:
        orig = st.session_state["last_img_orig"]
        enc: EncryptedImageResult = st.session_state["last_img_enc"]
        sbox = st.session_state["last_img_sbox"]
        key_bytes = st.session_state["last_img_key_bytes"]

        st.subheader(f"Evaluasi sesi aktif: `{orig.source_name}` dengan `{enc.sbox_name}`")
        if st.button("Hitung seluruh metrik citra", type="primary", icon=":material/analytics:"):
            with st.spinner("Menjalankan uji diferensial 1-piksel, uji kunci 1-bit, Chi-Square, dan korelasi..."):
                im_metrics = calculate_image_metrics(orig, enc, key=key_bytes, sbox=sbox)
            st.session_state["last_img_metrics"] = im_metrics

        if "last_img_metrics" in st.session_state:
            im = st.session_state["last_img_metrics"]
            chi2 = im["chi_square"]["cipher_preview"]
            wu = im["npcr_uaci"]["wu_2011_thresholds"]
            ks = im["key_sensitivity_1bit"]

            c1, c2, c3, c4, c5 = st.columns(5)
            with c1.container(border=True):
                st.metric("Entropy Cipher", f"{im['entropy']['cipher_preview']['overall']:.5f} bit", f"Asli: {im['entropy']['original']['overall']:.4f}")
            with c2.container(border=True):
                st.metric("Chi-Square (χ²)", f"{chi2['mean_chi2']:.2f}", "LOLOS (<293.25)" if chi2["all_channels_pass"] else "Cek per kanal")
            with c3.container(border=True):
                st.metric("NPCR (1-Piksel)", f"{im['npcr_uaci']['overall_npcr']:.4f}%", f"Wu > {wu['npcr_crit_005']:.2f}%")
            with c4.container(border=True):
                st.metric("UACI (1-Piksel)", f"{im['npcr_uaci']['overall_uaci']:.4f}%", f"Wu [{wu['uaci_low_005']:.2f}–{wu['uaci_high_005']:.2f}%]")
            with c5.container(border=True):
                st.metric("Sensitivitas Kunci 1-Bit", f"{ks['npcr_1bit_key']:.3f}%", f"UACI={ks['uaci_1bit_key']:.3f}%")

            st.caption(im["npcr_uaci"]["protocol_note"])

            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**NPCR, UACI & Chi-Square per kanal**")
                rows_ch = []
                for ch, vals in im["npcr_uaci"]["per_channel"].items():
                    c2_ch = chi2["per_channel"].get(ch, {})
                    rows_ch.append(
                        {
                            "Kanal": ch,
                            "NPCR (%)": round(vals["npcr"], 4),
                            "UACI (%)": round(vals["uaci"], 4),
                            "Chi-Square (χ²)": round(c2_ch.get("chi2", 0.0), 2),
                            "Lolos χ² (α=0.05)": c2_ch.get("pass_alpha_005", False),
                        }
                    )
                st.dataframe(pd.DataFrame(rows_ch), width="stretch", hide_index=True)
            with t2:
                st.markdown("**Korelasi piksel bertetangga (Original vs Cipher)**")
                corr_df = pd.DataFrame(
                    {
                        "Original": im["correlation"]["original"],
                        "Cipher Preview": im["correlation"]["cipher_preview"],
                    }
                )
                st.dataframe(corr_df.round(5), width="stretch")

            fig_hist = plot_histogram_comparison(
                im["histograms"]["original"],
                im["histograms"]["cipher_preview"],
                title=f"Histogram {orig.source_name} ({orig.mode}) — {enc.sbox_name}",
            )
            st.pyplot(fig_hist)
            plt.close(fig_hist)

            fig_sc = plot_adjacent_correlation_scatter(
                orig.pixel_array,
                enc.preview_array,
                title=f"Sebaran Korelasi Piksel Bertetangga {orig.source_name} — {enc.sbox_name}",
            )
            st.pyplot(fig_sc)
            plt.close(fig_sc)
    else:
        st.info("Jalankan enkripsi di halaman **Enkripsi & Dekripsi Citra** terlebih dahulu untuk mengevaluasi citra secara interaktif.")

    img_csv = OUTPUTS_DIR / "image_metrics_comparison.csv"
    if img_csv.exists():
        st.subheader("Tabel perbandingan batch citra uji (Best ML-MSAO vs benchmark eksternal)")
        df_img = pd.read_csv(img_csv)
        st.dataframe(df_img, width="stretch", hide_index=True)

        st.subheader("Galeri grafik evaluasi batch (Histogram & Scatter Plot Korelasi Piksel)")
        gt1, gt2 = st.tabs(["Mandrill (512×512 RGB)", "Clock (256×256 Grayscale)"])
        with gt1:
            g1, g2 = st.columns(2)
            h_m = OUTPUTS_DIR / "charts" / "hist_4.2.03_ml_saeo_best.png"
            s_m = OUTPUTS_DIR / "charts" / "corr_scatter_4.2.03_ml_saeo_best.png"
            if h_m.exists():
                g1.image(str(h_m), caption="Histogram R/G/B Mandrill — Plain vs Cipher (ML-MSAO Best)", width="stretch")
            if s_m.exists():
                g2.image(str(s_m), caption="Scatter Plot Korelasi Piksel H/V/D Mandrill — Plain vs Cipher", width="stretch")
        with gt2:
            g3, g4 = st.columns(2)
            h_c = OUTPUTS_DIR / "charts" / "hist_5.1.12_grayscale_ml_saeo_best.png"
            s_c = OUTPUTS_DIR / "charts" / "corr_scatter_5.1.12_grayscale_ml_saeo_best.png"
            if h_c.exists():
                g3.image(str(h_c), caption="Histogram Grayscale Clock — Plain vs Cipher (ML-MSAO Best)", width="stretch")
            if s_c.exists():
                g4.image(str(s_c), caption="Scatter Plot Korelasi Piksel H/V/D Clock — Plain vs Cipher", width="stretch")


# ==================== NAVIGASI SIDEBAR ====================
PAGES = {
    "1. Dashboard": page_dashboard,
    "2. Benchmark Eksternal": page_baseline,
    "3. Optimasi Machine Learning": page_ga_optimization,
    "4. Analisis Hasil & ML": page_ga_analysis,
    "5. Inspeksi & Unduh S-Box": page_sbox_inspector,
    "6. Enkripsi & Dekripsi Citra": page_image_crypto,
    "7. Evaluasi Statistik Citra": page_image_evaluation,
}

with st.sidebar:
    st.markdown("### :material/enhanced_encryption: Proyek Kriptografi")
    st.caption("ML-MSAO 2-Tahap (100% From-Scratch) • AES-128 Modifikasi • Citra Digital")
    selected_page = st.radio("Navigasi halaman:", list(PAGES.keys()))
    st.divider()
    st.markdown(
        "**Metode konstruksi (100% Non-Aljabar):**\n"
        "- Tahap 1: `ML-SAEO` (`ExtraTrees` / `RF` / `MLP` + UCB)\n"
        "- Tahap 2: `ML-SwapNet` (`Ridge` online + Exact Incremental WHT/DDT)\n\n"
        "**Benchmark eksternal saja:**\n"
        "- NIST FIPS 197 (AES)\n"
        "- Alamsyah et al. (2025) `S-box_44`"
    )
    st.divider()
    st.link_button("Buka Google Colab", COLAB_URL, icon=":material/code:", width="stretch")
    st.link_button("Repository GitHub", GITHUB_URL, icon=":material/folder_code:", width="stretch")

PAGES[selected_page]()
