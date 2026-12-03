"""Aplikasi Streamlit Proyek Kriptografi:
Konstruksi S-Box 8-bit 100% From-Scratch dengan Machine Learning (Surrogate-Assisted Evolutionary Search)
& AES-128 Modifikasi untuk Enkripsi Citra Digital.

Pemilik modul: Daffa (UI & Pipeline Citra), terintegrasi dengan modul:
- Fiko: src/sbox_core.py, src/sbox_metrics.py
- Rozi: src/ml_surrogate.py, src/fitness.py, src/ga_operators.py, src/ga_optimizer.py
- Farhan: src/modified_aes.py, src/aes_modes.py

Catatan kepatuhan metodologi:
- Konstruksi S-Box 100% non-aljabar & from-scratch (TANPA polinomial GF(2^8), TANPA matriks affine,
  TANPA seeding AES S-Box).
- AES Standard & Alamsyah S-box_44 HANYA ditampilkan sebagai tolok ukur (benchmark) pembanding eksternal.
- Tidak ada duplikasi algoritma kriptografi, ML, maupun metrik di file ini.
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.fitness import compute_fitness
from src.ga_optimizer import GAResult, load_ga_config, run_ga, save_ga_result
from src.image_metrics import (
    calculate_image_metrics,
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

st.set_page_config(
    page_title="ML-SAEO S-Box & AES-128 Modifikasi — Proyek Kriptografi",
    page_icon="🔐",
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
    cols[0].metric("NL (Vectorial)", f"{m['nl_vectorial']}", f"Coord μ={m['nl_coord_mean']:.2f}")
    cols[1].metric("SAC (Mean)", f"{m['sac_mean']:.5f}", f"MAE={m['sac_mae']:.4f}")
    cols[2].metric("BIC-NL (Min)", f"{m['bic_nl_min']}", f"Mean={m['bic_nl_mean']:.2f}")
    cols[3].metric("BIC-SAC (Mean)", f"{m['bic_sac_mean']:.5f}", f"MAE={m['bic_sac_mae']:.4f}")
    cols[4].metric("LAP (Max Bias)", f"{m['lap']:.5f}", "Ideal → 0")
    cols[5].metric("DAP (DU)", f"{m['dap']:.6f}", f"DU = {m['du']}")
    if fit_val is not None:
        cols[6].metric("Fitness Gabungan", f"{fit_val:.5f}", f"SV={m['paper_sv']:.3f}")


def _render_academic_disclaimer() -> None:
    st.info(
        "**Kepatuhan Metodologi & Batas Klaim:** Konstruksi S-Box di proyek ini menggunakan **100% Machine Learning "
        "(Surrogate-Assisted Evolutionary Search — `scikit-learn`) dari nol (`random_scratch`)** tanpa metode aljabar, "
        "polinomial ireduksibel, matriks affine, maupun *seeding* AES S-Box. AES Standard dan `S-box_44` (Alamsyah et al., 2025) "
        "hanya dipakai sebagai **benchmark pembanding eksternal**. Mengganti S-Box AES menghasilkan *cipher modifikasi* untuk "
        "penelitian akademik, bukan AES standar FIPS 197 untuk data produksi."
    )


# ==================== HALAMAN 1: DASHBOARD ====================
def page_dashboard() -> None:
    st.title("Dashboard Proyek Kriptografi Kelompok")
    st.caption(
        "Konstruksi S-Box 8-bit Menggunakan Machine Learning (Surrogate-Assisted Evolutionary Search) "
        "& AES-128 Modifikasi untuk Enkripsi Citra Digital"
    )
    st.markdown(
        "**Tim:** Fiko (Koordinator & 6 Metrik) • Rozi (Machine Learning Surrogate & Evolusi) • "
        "Farhan (AES-128 Modifikasi) • Daffa (Pipeline Citra & Streamlit)"
    )

    _render_academic_disclaimer()

    st.subheader("Status Modul & Artefak Eksperimen")
    baseline_csv = OUTPUTS_SBOX_DIR / "baseline_metrics.csv"
    multiseed_csv = EXPERIMENTS_RUNS_DIR / "multiseed_summary.csv"
    best_ml_json = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    img_csv = OUTPUTS_DIR / "image_metrics_comparison.csv"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("M1 — Benchmark 6 Metrik", "Tersedia" if baseline_csv.exists() else "Belum dijalankan")
    c2.metric("M2 — ML Surrogate (SAEO)", "Tersedia" if multiseed_csv.exists() else "Belum dijalankan")
    c3.metric("M3 — AES-128 Modifikasi", "Siap (FIPS 197 KAT)")
    c4.metric("M4 — Uji Citra", "Tersedia" if img_csv.exists() else "Belum dijalankan")

    if not best_ml_json.exists() and "last_ga_result" not in st.session_state:
        st.warning(
            "Hasil eksperimen ML-SAEO belum tersedia di disk (`outputs/sbox/best_ml_sbox.json`). "
            "Jalankan optimasi melalui halaman **Optimasi Machine Learning** atau jalankan `python main.py --step all`."
        )

    st.subheader("Ringkasan Perbandingan S-Box (Hasil Aktual Terhitung)")
    default_fit_cfg = load_ga_config(CONFIG_DEFAULT).get("fitness", {}) if CONFIG_DEFAULT.exists() else None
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
                "LAP": round(m["lap"], 5),
                "DAP": round(m["dap"], 6),
                "DU": m["du"],
                "Paper SV": round(m["paper_sv"], 4),
                "Fitness (Geo)": round(f.fitness, 5),
                "Diff AES (byte)": f"{hd['byte_diff_count']}/256",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.subheader("Alur Sistem Machine Learning End-to-End (Non-Aljabar)")
    st.markdown(
        "1. **Inisialisasi 100% From-Scratch:** Populasi awal berupa permutasi acak murni 0–255 (tanpa AES, tanpa polinomial, tanpa matriks affine).\n"
        "2. **Ekstraksi 30 Fitur & Pelatihan Online ML (`src/ml_surrogate.py`):** Model `ExtraTreesRegressor` / `RandomForestRegressor` / `MLPRegressor` (`scikit-learn`) dilatih secara online dari arsip S-Box terevaluasi dengan validasi hold-out 80/20 ($R^2$, MAE, RMSE, Spearman $\\rho$).\n"
        "3. **Screening Kandidat Berbasis UCB:** Di setiap generasi, model ML menyaring pool kandidat $5\\times$ lebih besar memakai *Upper Confidence Bound* ($\\hat{\\mu} + \\beta\\hat{\\sigma}$) sebelum evaluasi eksak 6 metrik & seleksi $(\\mu + \\lambda)$.\n"
        "4. **AES-128 Modifikasi & Evaluasi Citra:** S-Box hasil ML diinjeksi ke `SubBytes`, `InvSubBytes`, dan `SubWord` Key Expansion pada mode CBC + PKCS#7, lalu diuji *round-trip* 100% identik, Entropy, Histogram, Korelasi, NPCR, dan UACI."
    )


# ==================== HALAMAN 2: BENCHMARK EKSTERNAL ====================
def page_baseline() -> None:
    st.title("Benchmark Eksternal: AES Standard & Paper Referensi (Alamsyah et al., 2025)")
    st.markdown(
        "Halaman ini menampilkan **benchmark pembanding eksternal saja** untuk memverifikasi keakuratan "
        "kode 6 metrik kita terhadap **Tabel 17, 18, dan 19** paper referensi (`s11071-024-10414-3.pdf`). "
        "Konstruksi S-Box proyek kita **tidak** memakai metode aljabar/affine dari kedua tabel ini."
    )

    choice = st.radio(
        "Pilih Benchmark Eksternal untuk Diinspeksi:",
        ["AES Standard (FIPS 197 / Tabel 2)", "Alamsyah Proposed S-box_44 (Tabel 16 — Pembanding Paper)"],
        horizontal=True,
    )
    is_aes = choice.startswith("AES")
    sbox = get_aes_sbox() if is_aes else get_alamsyah_sbox44()
    m = _cached_evaluate_sbox(tuple(sbox))
    fit = compute_fitness(m)

    _render_metric_cards(m, fit.fitness)

    st.markdown("#### Verifikasi Eksak Rumus 6 Metrik vs. Tabel 19 Paper")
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

    fmt = st.radio("Format Tabel 16×16:", ["Hex", "Decimal"], horizontal=True, key="base_fmt")
    st.dataframe(_sbox_to_dataframe(sbox, fmt), width="stretch")


# ==================== HALAMAN 3: OPTIMASI MACHINE LEARNING (SAEO) ====================
def page_ga_optimization() -> None:
    st.title("Konstruksi S-Box dengan Machine Learning (Surrogate-Assisted Search)")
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
            exp_name = st.text_input("Nama Eksperimen", value="streamlit_ml_saeo")
            seed = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)
            pop_size = st.slider("Ukuran Populasi (μ)", min_value=12, max_value=80, value=28, step=4)
            generations = st.slider("Jumlah Generasi", min_value=10, max_value=150, value=35, step=5)
        with c2:
            ml_choice = st.selectbox(
                "Model Machine Learning Surrogate",
                [
                    "extra_trees (ExtraTreesRegressor)",
                    "random_forest (RandomForestRegressor)",
                    "mlp (MLPRegressor Neural Network)",
                    "none (Ablasi Pure GA Tanpa ML)",
                ],
                index=0,
            )
            n_estimators = st.slider("Jumlah Pohon (n_estimators)", 20, 150, int(ml_def.get("n_estimators", 60)), 10)
            pool_factor = st.slider("Faktor Pool Screening ML", 2, 10, int(ml_def.get("pool_factor", 5)), 1)
            ucb_beta = st.slider("Eksplorasi UCB (β)", 0.0, 1.0, float(ml_def.get("ucb_beta", 0.25)), 0.05)
        with c3:
            crossover_op = st.selectbox("Operator Crossover", ["cx", "pmx", "ox"], index=0)
            mutation_strength = st.selectbox("Mutation Strength (k swap)", [1, 2, 5, 10], index=1)
            agg = st.selectbox("Agregasi Fitness", ["geometric", "arithmetic", "penalized_arithmetic"], index=0)
            dap_norm = st.selectbox("Normalisasi DAP", ["du_inverse", "linear"], index=0)

        save_to_disk = st.checkbox("Simpan hasil run ke experiments/runs/ & outputs/sbox/", value=False)
        submitted = st.form_submit_button("Jalankan Konstruksi S-Box Berbasis ML", type="primary")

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
            f"Validasi ML: R² = `{val.get('val_r2')}`, Spearman ρ = `{val.get('val_spearman')}`."
        )
        if save_to_disk:
            paths = save_ga_result(res, runs_dir=EXPERIMENTS_RUNS_DIR / "streamlit", sbox_dir=OUTPUTS_SBOX_DIR)
            st.caption(f"Artefak tersimpan: `{paths['summary'].name}`, `{paths['history'].name}`, `{paths['sbox'].name}`")

    if "last_ga_result" in st.session_state:
        res: GAResult = st.session_state["last_ga_result"]
        st.subheader(
            f"Hasil Sesi Aktif: `{res.experiment_name}` "
            f"(model={res.ml_summary.get('model_type')}, seed={res.seed}, Diff AES={res.hamming_to_aes['byte_diff_count']}/256)"
        )
        _render_metric_cards(res.best_metrics, res.best_fitness)

        hist_df = pd.DataFrame(res.history)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Kurva Konvergensi Fitness (From-Scratch)**")
            st.line_chart(hist_df.set_index("generation")[["global_best_fitness", "mean_fitness"]])
        with c2:
            if res.ml_summary.get("enabled") and res.ml_summary.get("top_feature_importances"):
                st.markdown("**Top-10 Feature Importances Model ML**")
                imp_df = pd.DataFrame(
                    list(res.ml_summary["top_feature_importances"].items()),
                    columns=["Fitur", "Importance"],
                ).set_index("Fitur")
                st.bar_chart(imp_df)
            else:
                st.markdown("**Keragaman Populasi (Unique Count)**")
                st.line_chart(hist_df.set_index("generation")[["unique_count"]])

        with st.expander("Rincian Evaluasi ML Surrogate, Skor Q1–Q6 & Ringkasan Populasi"):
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
    st.title("Analisis Hasil Eksperimen & Diagnostik Machine Learning")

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
        st.subheader("1. Studi Ablasi & Pilot (ML vs Pure GA, ExtraTrees vs RF vs MLP, Crossover, UCB)")
        pilot_df = pd.read_csv(pilot_csv)
        selected_group = st.selectbox("Filter Kelompok Pilot:", ["Semua"] + sorted(pilot_df["group"].unique().tolist()))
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
        st.subheader("2. Eksperimen Multi-Seed ML-SAEO (Kestabilan Lintas Random Seed)")
        ms_df = pd.read_csv(multiseed_csv)
        st.dataframe(ms_df, width="stretch", hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Fitness", f"{ms_df['best_fitness'].mean():.5f}", f"Std={ms_df['best_fitness'].std():.5f}")
        c2.metric("Best Fitness", f"{ms_df['best_fitness'].max():.5f}", f"Seed {int(ms_df.loc[ms_df['best_fitness'].idxmax(), 'seed'])}")
        c3.metric("Mean ML Val Spearman ρ", f"{ms_df['ml_val_spearman'].mean():.4f}", f"Mean R²={ms_df['ml_val_r2'].mean():.4f}")
        c4.metric("Jarak ke AES", f"{int(ms_df['byte_diff_aes'].min())}–{int(ms_df['byte_diff_aes'].max())}/256", "100% Baru")

        if conv_chart.exists():
            st.image(str(conv_chart), caption="Konvergensi Fitness & Kurva Validasi ML Surrogate Lintas Seed")
        if diag_chart.exists():
            st.image(str(diag_chart), caption="Diagnostik Model ML: Prediksi vs Aktual (Hold-Out) & Top-10 Feature Importances")

    best_ml_file = OUTPUTS_SBOX_DIR / "best_ml_sbox.json"
    if best_ml_file.exists():
        st.subheader("3. Perbandingan Skor Normalisasi Q1–Q6: Best ML-SAEO vs Benchmark Eksternal")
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
    st.title("Inspeksi, Validasi & Unduh S-Box 16×16")

    uploaded = st.file_uploader("Opsional: Unggah Custom S-Box (JSON dengan key 'sbox')", type=["json"])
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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bijective", "VALID" if val.bijective else "INVALID")
    c2.metric("Balanced (128/128)", "VALID" if val.balanced else "INVALID")
    c3.metric("Posisi Byte Beda vs AES", f"{hd['byte_diff_count']}/256", f"{hd['byte_diff_ratio']*100:.1f}%")
    c4.metric("Bit Hamming vs AES", f"{hd['bit_hamming_distance']}/2048", f"{hd['bit_hamming_ratio']*100:.1f}%")

    _render_metric_cards(m, fit.fitness)

    fmt = st.radio("Format Tampilan:", ["Hex", "Decimal"], horizontal=True, key="insp_fmt")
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
    )
    csv_buf = _sbox_to_dataframe(sbox, "Decimal").to_csv().encode("utf-8")
    d2.download_button(
        "Unduh Matriks 16×16 (CSV)",
        data=csv_buf,
        file_name=f"{selected_name.lower().replace(' ', '_')}_16x16.csv",
        mime="text/csv",
    )


# ==================== HALAMAN 6: ENKRIPSI & DEKRIPSI CITRA ====================
def page_image_crypto() -> None:
    st.title("Enkripsi & Dekripsi Citra Digital (AES-128 Modifikasi — CBC + PKCS#7)")
    _render_academic_disclaimer()

    avail = _get_available_sboxes()
    tab_enc, tab_dec_pkg = st.tabs(["Enkripsi & Round-Trip Dekripsi", "Dekripsi dari Paket Terenkripsi (JSON)"])

    with tab_enc:
        c1, c2 = st.columns([1, 1])
        with c1:
            sbox_name = st.selectbox("Pilih S-Box:", list(avail.keys()), key="img_sbox_sel")
            key_str = st.text_input(
                "Kunci Eksperimen (32 digit Hex atau Passphrase — tidak disimpan ke disk)",
                value="2b7e151628aed2a6abf7158809cf4f3c",
                type="password",
                key="img_key_input",
            )
        with c2:
            src_mode = st.radio("Sumber Citra:", ["Citra Uji Bawaan (data/images)", "Unggah Citra Sendiri"], horizontal=True)
            img_data = None
            if src_mode == "Citra Uji Bawaan (data/images)":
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
            if img_data.width * img_data.height > 512 * 512:
                st.warning("Citra beresolusi besar (> 512×512) akan membutuhkan waktu enkripsi beberapa detik pada AES pure-Python.")

            if st.button("Jalankan Enkripsi & Dekripsi Round-Trip", type="primary"):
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
                    f"`Max Abs Diff = {rt['max_abs_diff']}`, waktu enkripsi = `{enc.elapsed_seconds:.3f}s`)."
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
                "Unduh Paket Terenkripsi Lengkap (JSON)",
                data=pkg_bytes,
                file_name=f"encrypted_{Path(orig.source_name).stem}.json",
                mime="application/json",
            )
            prev_buf = io.BytesIO()
            enc.preview_image.save(prev_buf, format="PNG")
            dl2.download_button(
                "Unduh Visual Cipher Preview (PNG)",
                data=prev_buf.getvalue(),
                file_name=f"cipher_preview_{Path(orig.source_name).stem}.png",
                mime="image/png",
            )
            rec_buf = io.BytesIO()
            rec.image.save(rec_buf, format="PNG")
            dl3.download_button(
                "Unduh Citra Hasil Dekripsi (PNG)",
                data=rec_buf.getvalue(),
                file_name=f"recovered_{Path(orig.source_name).stem}.png",
                mime="image/png",
            )

    with tab_dec_pkg:
        st.markdown("Unggah file paket terenkripsi (`.json`) yang diunduh sebelumnya untuk mendekripsi secara terpisah.")
        pkg_file = st.file_uploader("Unggah Paket Terenkripsi (JSON)", type=["json"], key="dec_pkg_up")
        d_sbox_name = st.selectbox("Pilih S-Box yang dipakai saat enkripsi:", list(avail.keys()), key="dec_sbox_sel")
        d_key_str = st.text_input("Masukkan Kunci Dekripsi:", type="password", key="dec_key_in")
        if pkg_file is not None and st.button("Dekripsi Paket", key="btn_dec_pkg"):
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
                st.download_button("Unduh Citra Pulihan (PNG)", data=out_buf.getvalue(), file_name="decrypted_output.png", mime="image/png")
            except Exception as exc:
                st.error(f"Dekripsi gagal (pastikan kunci dan S-Box cocok): {exc}")


# ==================== HALAMAN 7: EVALUASI STATISTIK CITRA ====================
def page_image_evaluation() -> None:
    st.title("Evaluasi Statistik Citra: Entropy, Histogram, Korelasi, NPCR & UACI")
    st.markdown(
        "Uji diferensial **NPCR/UACI** dilakukan dengan mengubah tepat **1 komponen piksel** pada `(0, 0)` sebesar `+1 mod 256` "
        "dan mengenkripsi kedua plaintext dengan key & IV sama khusus untuk protokol sensitivitas terkontrol."
    )

    if "last_img_enc" in st.session_state:
        orig = st.session_state["last_img_orig"]
        enc: EncryptedImageResult = st.session_state["last_img_enc"]
        sbox = st.session_state["last_img_sbox"]
        key_bytes = st.session_state["last_img_key_bytes"]

        st.subheader(f"Evaluasi Sesi Aktif: `{orig.source_name}` dengan `{enc.sbox_name}`")
        if st.button("Hitung Metrik Citra (Entropy, Histogram, NPCR, UACI)", type="primary"):
            with st.spinner("Menjalankan uji diferensial 1-piksel dan analisis statistik..."):
                im_metrics = calculate_image_metrics(orig, enc, key=key_bytes, sbox=sbox)
            st.session_state["last_img_metrics"] = im_metrics

        if "last_img_metrics" in st.session_state:
            im = st.session_state["last_img_metrics"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Entropy Original", f"{im['entropy']['original']['overall']:.5f} bit")
            c2.metric(
                "Entropy Ciphertext",
                f"{im['entropy']['cipher_preview']['overall']:.5f} bit",
                f"Full bytes: {im['entropy']['cipher_full_bytes']:.5f}",
            )
            c3.metric("NPCR (Flattened)", f"{im['npcr_uaci']['overall_npcr']:.4f}%", "Rujukan ~99.6%")
            c4.metric("UACI (Flattened)", f"{im['npcr_uaci']['overall_uaci']:.4f}%", "Rujukan ~33.4%")

            st.caption(im["npcr_uaci"]["protocol_note"])

            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**NPCR & UACI per Kanal**")
                ch_df = pd.DataFrame(im["npcr_uaci"]["per_channel"]).T
                ch_df.columns = ["NPCR (%)", "UACI (%)"]
                st.dataframe(ch_df.round(4), width="stretch")
            with t2:
                st.markdown("**Korelasi Piksel Bertetangga (Original vs Cipher)**")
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
    else:
        st.info("Jalankan enkripsi di halaman **Enkripsi & Dekripsi Citra** terlebih dahulu untuk mengevaluasi citra secara interaktif.")

    img_csv = OUTPUTS_DIR / "image_metrics_comparison.csv"
    if img_csv.exists():
        st.subheader("Tabel Perbandingan Batch Citra Uji (Best ML-SAEO vs Benchmark Eksternal)")
        df_img = pd.read_csv(img_csv)
        st.dataframe(df_img, width="stretch", hide_index=True)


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
    st.markdown("### 🔐 Proyek Kriptografi")
    st.caption("ML-SAEO S-Box (100% From-Scratch) • AES-128 Modifikasi • Citra Digital")
    selected_page = st.radio("Navigasi Halaman:", list(PAGES.keys()))
    st.divider()
    st.markdown(
        "**Metode Konstruksi:**\n"
        "- Machine Learning Surrogate (`scikit-learn`: ExtraTrees / RandomForest / MLP)\n"
        "- 100% Non-Aljabar (tanpa AES seeding)\n\n"
        "**Benchmark Eksternal Saja:**\n"
        "- NIST FIPS 197 (AES)\n"
        "- Alamsyah et al. (2025) `S-box_44`"
    )

PAGES[selected_page]()
