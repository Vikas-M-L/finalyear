import os
import shutil
import time
import uuid
import pandas as pd
from PIL import Image
import streamlit as st

from src.config import load_config, resolve_image_path
from src.evaluation.evaluator import evaluate_sample
from src.evaluation.realism import compute_fcd_for_generated
from src.reports.report_generator import generate_report, compute_summary_statistics, export_report_to_csv
from src.vision.model_loader import get_device

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="AI Image Hallucination & Adherence Evaluator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# CACHED EVALUATION ENGINE
# -----------------------------
@st.cache_data(show_spinner=False)
def cached_evaluate(prompt: str, image_path: str, include_anatomy: bool = True):
    """Caches evaluation result for identical prompt + image path combinations."""
    try:
        return evaluate_sample(prompt, image_path, include_anatomy=include_anatomy)
    except Exception as e:
        return {
            "prompt": prompt,
            "image_path": image_path,
            "error": str(e),
            "caption": "Evaluation failed",
            "clip_score": 0.0,
            "adherence_score": 0.0,
            "hallucination_score": 0.0,
            "realism_score": 0.0,
            "final_score": 0.0,
            "matched": [],
            "missing": [],
            "extra": [],
            "color_mismatches": 0,
            "anatomy_anomaly_score": 0.0,
            "anatomy_details": str(e),
            "precision": 0.0,
            "recall": 0.0,
        }


# -----------------------------
# APPLICATION HEADER
# -----------------------------
st.markdown(
    """
    <div style="padding: 1rem 0; border-bottom: 1px solid rgba(255,255,255,0.1); margin-bottom: 1.5rem;">
        <h1 style="margin: 0; font-size: 2.2rem; font-weight: 700;">
            🧠 Automated Evaluation of Synthetically Generated Images
        </h1>
        <p style="margin: 0.3rem 0 0 0; color: #8F9CA7; font-size: 1.05rem;">
            Realism, Prompt Adherence & Visual Hallucination Quantification System
            <span style="background-color: #6C63FF; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; margin-left: 8px;">
                SRIB-PRISM CITB_25TS14
            </span>
            <span style="background-color: #2E7D32; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; margin-left: 4px;">
                v3.0.0
            </span>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# SIDEBAR CONTROLS
# -----------------------------
cfg = load_config()
st.sidebar.header("⚙️ Evaluation Control")

mode = st.sidebar.radio(
    "Select Mode",
    [
        "📁 Dataset Evaluation",
        "🔍 Single Image Inspector",
        "🖐️ Anatomy Anomaly Benchmark",
    ],
)

include_anatomy = st.sidebar.checkbox(
    "Enable MediaPipe Anatomy Analysis",
    value=True,
    help="Detects extra/missing fingers, unnatural joint angles, and facial anomalies.",
)

device_name = get_device().upper()
st.sidebar.markdown(f"**Compute Device:** `{device_name}`")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Output Management")
clean_dir = cfg.get("paths", {}).get("output_clean_dir", "outputs/clean_images")
hallucinated_dir = cfg.get("paths", {}).get("output_hallucinated_dir", "outputs/hallucinated_images")
os.makedirs(clean_dir, exist_ok=True)
os.makedirs(hallucinated_dir, exist_ok=True)


# ==============================================================================
# MODE 1: DATASET EVALUATION
# ==============================================================================
if mode == "📁 Dataset Evaluation":
    st.sidebar.subheader("Dataset Configuration")
    dataset_source = st.sidebar.radio(
        "Dataset Source",
        ["Default Dataset (DiffusionDB)", "Upload Custom CSV", "Mixed Dataset"],
    )

    df: Optional[pd.DataFrame] = None

    if dataset_source == "Default Dataset (DiffusionDB)":
        dataset_path = cfg.get("paths", {}).get("dataset_csv", "data/dataset.csv")
        resolved_csv = resolve_image_path(dataset_path)
        if os.path.exists(resolved_csv):
            df = pd.read_csv(resolved_csv)
            st.sidebar.success(f"Loaded {len(df)} samples from dataset.csv")
        else:
            st.error(f"Dataset CSV not found at {dataset_path}. Please check configuration.")

    elif dataset_source == "Upload Custom CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV (must contain prompt & image_path)", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"Uploaded {len(df)} samples")

    elif dataset_source == "Mixed Dataset":
        mixed_path = resolve_image_path("data/mixed_dataset.csv")
        if os.path.exists(mixed_path):
            df = pd.read_csv(mixed_path)
            st.sidebar.success(f"Loaded {len(df)} samples from mixed_dataset.csv")
        else:
            st.warning("mixed_dataset.csv not found. Run scripts/generate_mixed_dataset.py to generate it.")

    if df is not None and not df.empty:
        # Check required columns
        req_cols = ["prompt", "image_path"]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns in CSV: {missing_cols}")
        else:
            max_samples = min(len(df), 200)
            sample_size = st.sidebar.slider(
                "Sample Size for Evaluation",
                min_value=1,
                max_value=len(df),
                value=min(20, len(df)),
            )

            col_btn, col_fcd = st.sidebar.columns(2)
            run_eval = col_btn.button("▶ Run Batch Evaluation", type="primary")

            if run_eval:
                df_eval = df.head(sample_size).copy().reset_index(drop=True)
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()

                start_time = time.time()
                total = len(df_eval)

                for i, row in df_eval.iterrows():
                    status_text.text(f"Evaluating sample {i+1} of {total}...")
                    res = cached_evaluate(
                        row["prompt"], row["image_path"], include_anatomy=include_anatomy
                    )
                    results.append(res)
                    progress_bar.progress((i + 1) / total)

                    # Auto-sort images into clean/hallucinated folders
                    img_p = res.get("image_path", "")
                    if os.path.exists(img_p):
                        fname = f"{uuid.uuid4().hex[:8]}_{os.path.basename(img_p)}"
                        if res["hallucination_score"] >= 70.0:
                            shutil.copy(img_p, os.path.join(clean_dir, fname))
                        else:
                            shutil.copy(img_p, os.path.join(hallucinated_dir, fname))

                elapsed = round(time.time() - start_time, 2)
                status_text.success(f"✅ Evaluated {total} samples in {elapsed} seconds!")

                report_df = generate_report(results)
                st.session_state["report_df"] = report_df
                st.session_state["eval_time"] = elapsed

                # Compute FCD
                image_paths = [r["image_path"] for r in results if os.path.exists(r.get("image_path", ""))]
                if len(image_paths) >= 2:
                    with st.spinner("Computing Fréchet CLIP Distance (FCD)..."):
                        fcd_score = compute_fcd_for_generated(image_paths)
                        st.session_state["fcd_score"] = fcd_score
                else:
                    st.session_state["fcd_score"] = None

    # Display Dashboard if results exist
    if "report_df" in st.session_state:
        report_df: pd.DataFrame = st.session_state["report_df"]
        stats = compute_summary_statistics(report_df)

        tab_dash, tab_table, tab_inspect = st.tabs(
            ["📊 Executive Dashboard", "📋 Results & Filters", "🔬 Deep Sample Inspector"]
        )

        with tab_dash:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Evaluated Samples", stats["total_samples"])
            m2.metric("Avg Adherence", f"{stats['avg_adherence']:.1f} / 100")
            m3.metric("Avg Hallucination", f"{stats['avg_hallucination']:.1f} / 100")
            m4.metric("Avg Realism", f"{stats['avg_realism']:.1f} / 100")
            m5.metric("Composite Quality", f"{stats['avg_final']:.1f} / 100")

            if st.session_state.get("fcd_score") is not None:
                st.info(f"📐 **Fréchet CLIP Distance (FCD):** `{st.session_state['fcd_score']:.3f}` (lower indicates higher distribution realism against baseline)")

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.subheader("Score Distributions")
                st.bar_chart(
                    report_df[
                        ["adherence_score", "hallucination_score", "realism_score", "final_score"]
                    ]
                )

            with col_c2:
                st.subheader("Quality Classification")
                st.metric("Clean Images (Score ≥ 70)", f"{stats['clean_samples']} ({stats['clean_rate_pct']}%)")
                st.metric("Hallucinated Images (Score < 70)", f"{stats['hallucinated_samples']} ({stats['hallucinated_rate_pct']}%)")

        with tab_table:
            st.subheader("Filter and Export Results")
            min_hallucination = st.slider(
                "Filter by Min Hallucination Score (Higher = Cleaner)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
            )

            filtered_df = report_df[report_df["hallucination_score"] >= min_hallucination]
            cols_to_show = [
                "prompt",
                "final_score",
                "hallucination_score",
                "adherence_score",
                "realism_score",
                "clip_score",
                "anatomy_anomaly_score",
                "matched",
                "missing",
                "extra",
            ]
            valid_cols = [c for c in cols_to_show if c in filtered_df.columns]
            st.dataframe(filtered_df[valid_cols], use_container_width=True)

            csv_data = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Full Evaluation Report (CSV)",
                data=csv_data,
                file_name="hallucination_evaluation_report.csv",
                mime="text/csv",
            )

        with tab_inspect:
            st.subheader("Sample Inspector")
            sample_idx = st.selectbox(
                "Select Sample Index",
                options=list(range(len(report_df))),
                format_func=lambda i: f"#{i+1}: {report_df.iloc[i]['prompt'][:60]}...",
            )

            sample_row = report_df.iloc[sample_idx]
            col_img, col_diag = st.columns([1, 1])

            with col_img:
                img_path = sample_row["image_path"]
                if os.path.exists(img_path):
                    st.image(img_path, caption=f"Sample #{sample_idx+1}", use_container_width=True)
                else:
                    st.warning(f"Image not found at path: {img_path}")

            with col_diag:
                st.markdown(f"**Prompt:** {sample_row['prompt']}")
                st.markdown(f"**BLIP Generated Caption:** _{sample_row['caption']}_")
                st.markdown("---")

                d1, d2, d3 = st.columns(3)
                d1.metric("Final Score", f"{sample_row['final_score']}")
                d2.metric("Adherence", f"{sample_row['adherence_score']}")
                d3.metric("Hallucination", f"{sample_row['hallucination_score']}")

                st.markdown("##### 🔍 Semantic Object Alignment")
                st.write(f"✅ **Matched Objects:** `{sample_row.get('matched', '')}`")
                st.write(f"❌ **Missing Objects:** `{sample_row.get('missing', '')}`")
                st.write(f"⚠️ **Extra (Hallucinated):** `{sample_row.get('extra', '')}`")

                st.markdown("##### 🖐️ Anatomical & Vision Anomalies")
                st.write(f"**Anatomy Score Penalty:** `{sample_row.get('anatomy_anomaly_score', 0.0)}`")
                st.write(f"**Anatomy Details:** `{sample_row.get('anatomy_details', 'None')}`")


# ==============================================================================
# MODE 2: SINGLE IMAGE INSPECTOR
# ==============================================================================
elif mode == "🔍 Single Image Inspector":
    st.subheader("Real-Time Prompt Adherence & Hallucination Diagnostic")
    st.markdown("Enter a prompt and upload an image to run the full multimodal verification pipeline.")

    col_in1, col_in2 = st.columns([1, 1])

    with col_in1:
        custom_prompt = st.text_input(
            "Input Prompt",
            value="A realistic photo of a cute brown teddy bear sitting on a blue sofa",
        )
        uploaded_image = st.file_uploader(
            "Upload Image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"]
        )

    with col_in2:
        st.markdown("**Sample Presets**")
        if st.button("Load Finger Benchmark Sample"):
            sample_finger_path = resolve_image_path("data/finger_test/img1.jpeg")
            if os.path.exists(sample_finger_path):
                st.session_state["preset_image_path"] = sample_finger_path
                st.session_state["preset_prompt"] = "a realistic photo of a human hand showing five natural fingers"

    active_image = None
    if uploaded_image is not None:
        active_image = Image.open(uploaded_image).convert("RGB")
    elif "preset_image_path" in st.session_state and os.path.exists(st.session_state["preset_image_path"]):
        active_image = Image.open(st.session_state["preset_image_path"]).convert("RGB")
        custom_prompt = st.session_state.get("preset_prompt", custom_prompt)

    if active_image is not None and custom_prompt:
        if st.button("🚀 Analyze Sample", type="primary"):
            with st.spinner("Executing neural inspection pipeline (BLIP, OpenCLIP, spaCy, MediaPipe)..."):
                start = time.time()
                eval_res = evaluate_sample(custom_prompt, active_image, include_anatomy=include_anatomy)
                duration = round(time.time() - start, 2)

            st.success(f"Analysis completed in {duration}s!")
            c_view, c_metrics = st.columns([1, 1])

            with c_view:
                st.image(active_image, caption="Analyzed Image", use_container_width=True)

            with c_metrics:
                st.markdown(f"**Prompt:** {eval_res['prompt']}")
                st.markdown(f"**Caption:** _{eval_res['caption']}_")
                st.markdown("---")

                k1, k2, k3 = st.columns(3)
                k1.metric("Composite Score", f"{eval_res['final_score']}")
                k2.metric("Adherence Score", f"{eval_res['adherence_score']}")
                k3.metric("Hallucination Score", f"{eval_res['hallucination_score']}")

                st.markdown("#### Detailed Breakdown")
                st.write(f"• **CLIP Adherence Score:** `{eval_res['clip_score']}`")
                st.write(f"• **Realism Score:** `{eval_res['realism_score']}`")
                st.write(f"• **Matched Objects:** `{', '.join(eval_res['matched']) if eval_res['matched'] else 'None'}`")
                st.write(f"• **Missing Prompt Objects:** `{', '.join(eval_res['missing']) if eval_res['missing'] else 'None'}`")
                st.write(f"• **Extra (Hallucinated) Objects:** `{', '.join(eval_res['extra']) if eval_res['extra'] else 'None'}`")
                st.write(f"• **Color Mismatches:** `{eval_res['color_mismatches']}`")
                st.write(f"• **Anatomical Anomaly Score:** `{eval_res['anatomy_anomaly_score']}`")
                st.write(f"• **Anatomical Flags:** `{eval_res['anatomy_details']}`")


# ==============================================================================
# MODE 3: ANATOMY ANOMALY BENCHMARK
# ==============================================================================
elif mode == "🖐️ Anatomy Anomaly Benchmark":
    st.subheader("Anatomical Hand & Limb Hallucination Benchmark")
    st.markdown("Tests structural anomaly detection and finger count verification on reference test samples.")

    bench_csv = resolve_image_path("data/finger_test_dataset.csv")
    if os.path.exists(bench_csv):
        bdf = pd.read_csv(bench_csv)
        st.write(f"Benchmark contains **{len(bdf)}** test cases.")

        if st.button("▶ Run Anatomy Benchmark"):
            bench_results = []
            progress = st.progress(0)
            for idx, row in bdf.iterrows():
                res = cached_evaluate(row["prompt"], row["image_path"], include_anatomy=True)
                bench_results.append(res)
                progress.progress((idx + 1) / len(bdf))

            b_report = generate_report(bench_results)
            st.dataframe(
                b_report[
                    [
                        "prompt",
                        "hallucination_score",
                        "anatomy_anomaly_score",
                        "anatomy_details",
                        "final_score",
                    ]
                ],
                use_container_width=True,
            )
    else:
        st.warning("data/finger_test_dataset.csv not found.")
