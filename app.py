import os
import hashlib
import json
import shutil
import time
import uuid
from io import BytesIO
from html import escape
from typing import Any, Callable, Dict, List, Optional, Union
import pandas as pd
from PIL import Image
import streamlit as st

from src.config import load_config, resolve_image_path
from src.inspector_examples import InspectorExample, get_inspector_examples
from src.evaluation.evaluator import EVALUATION_VERSION, evaluate_sample
from src.evaluation.realism import compute_fcd_for_generated
from src.reports.report_generator import generate_report, compute_summary_statistics, export_report_to_csv
from src.reports.assessment import hallucination_assessment
from src.reports.charts import (
    create_gauge_chart,
    create_radar_chart,
    create_score_distribution_chart,
    create_scatter_plot,
    create_penalty_breakdown_chart,
)
from src.vision.model_loader import get_device, get_model_status

# -----------------------------------------------------------------------------
# 1. STREAMLIT PAGE SETUP & CUSTOM CSS STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Vision Hallucination & Adherence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Cyber-Clean Dark Theme CSS
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

code, pre {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Background gradient styling */
.stApp {
    background: radial-gradient(circle at 10% 10%, rgba(108, 99, 255, 0.05) 0%, transparent 40%),
                radial-gradient(circle at 90% 90%, rgba(6, 182, 212, 0.05) 0%, transparent 40%),
                #0A0D14;
}

/* Glassmorphism Cards */
.glass-panel {
    background: rgba(20, 24, 39, 0.75);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    margin-bottom: 1.25rem;
}

.kpi-card {
    background: linear-gradient(145deg, rgba(26, 31, 51, 0.8) 0%, rgba(18, 22, 36, 0.9) 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    position: relative;
    overflow: hidden;
}

.kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(108, 99, 255, 0.4);
    box-shadow: 0 12px 32px rgba(108, 99, 255, 0.2);
}

.kpi-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 4px;
    height: 100%;
}

.kpi-adherence::before { background: linear-gradient(180deg, #38BDF8, #0284C7); }
.kpi-hallucination::before { background: linear-gradient(180deg, #10B981, #059669); }
.kpi-realism::before { background: linear-gradient(180deg, #F472B6, #DB2777); }
.kpi-composite::before { background: linear-gradient(180deg, #818CF8, #6366F1); }

.kpi-title {
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.35rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.kpi-value {
    font-size: 2.1rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    margin-bottom: 0.3rem;
}

.kpi-subtext {
    font-size: 0.8rem;
    color: #64748B;
}

/* Pulsing Status Dot */
.pulse-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10B981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
    animation: pulse-green 2s infinite;
}

@keyframes pulse-green {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
    70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

/* Badge Chips */
.badge-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.7rem;
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 0.2rem 0.2rem 0.2rem 0;
}

.badge-matched {
    background: rgba(16, 185, 129, 0.15);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.badge-missing {
    background: rgba(239, 68, 68, 0.15);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.3);
}

.badge-extra {
    background: rgba(245, 158, 11, 0.15);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.badge-anatomy {
    background: rgba(139, 92, 246, 0.15);
    color: #A78BFA;
    border: 1px solid rgba(139, 92, 246, 0.3);
}

.badge-clean {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(5, 150, 105, 0.2));
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.4);
}

.badge-hallucinated {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(220, 38, 38, 0.2));
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.4);
}

/* Primary Button Styling */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6C63FF 0%, #4F46E5 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.4rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 4px 18px rgba(108, 99, 255, 0.35) !important;
    transition: all 0.25s ease !important;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(108, 99, 255, 0.5) !important;
}

/* Hero Title Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(26, 31, 56, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid rgba(108, 99, 255, 0.25);
    border-radius: 18px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 10px 40px -10px rgba(0, 0, 0, 0.6);
    position: relative;
    overflow: hidden;
}

.hero-banner::after {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(108, 99, 255, 0.15) 0%, transparent 70%);
    pointer-events: none;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. CACHED EVALUATION ENGINE
# -----------------------------------------------------------------------------
def evaluation_key(prompt: str, image_input: Union[str, bytes], include_anatomy: bool, include_grounding: bool = False):
    if isinstance(image_input, bytes):
        fingerprint = hashlib.sha256(image_input).hexdigest()
    else:
        resolved = resolve_image_path(image_input)
        try:
            metadata = os.stat(resolved)
            fingerprint = (resolved, metadata.st_mtime_ns, metadata.st_size)
        except OSError:
            fingerprint = resolved
    return (EVALUATION_VERSION, prompt, fingerprint, include_anatomy, include_grounding)


def cached_evaluate(
    prompt: str, image_input: Union[str, bytes], include_anatomy: bool = True,
    _progress_callback: Optional[Callable[[str], None]] = None,
    include_grounding: bool = False,
) -> Dict[str, Any]:
    """Reuse results for identical prompts, uploaded image bytes, and settings."""
    key = evaluation_key(prompt, image_input, include_anatomy, include_grounding)
    # Keep UI progress outside Streamlit's cached-message replay mechanism.
    cache = st.session_state.setdefault("evaluation_cache", {})
    if key in cache:
        result = cache.pop(key)
        cache[key] = result
        return {**result, "cache_hit": True}
    try:
        image = image_input
        if isinstance(image_input, bytes):
            with Image.open(BytesIO(image_input)) as source:
                image = source.convert("RGB")
        options = {"include_anatomy": include_anatomy, "progress_callback": _progress_callback}
        if include_grounding:
            options["include_grounding"] = True
        result = evaluate_sample(prompt, image, **options)
        result["cache_hit"] = False
        cache[key] = result
        if len(cache) > 128:
            cache.pop(next(iter(cache)))
        return result
    except Exception as e:
        return {
            "prompt": prompt,
            "image_path": image_input if isinstance(image_input, str) else "uploaded_image",
            "error": str(e),
            "caption": "Evaluation fallback",
            "clip_score": 0.0,
            "adherence_score": 0.0,
            "base_hallucination_score": 0.0,
            "hallucination_score": 0.0,
            "realism_score": 0.0,
            "final_score": 0.0,
            "matched": [],
            "missing": [],
            "extra": [],
            "color_mismatches": 0,
            "anatomy_anomaly_score": 0.0,
            "anatomy_details": f"Error: {e}",
            "precision": 0.0,
            "recall": 0.0,
        }


def show_evaluation_warnings(results):
    messages = set()
    for result in results:
        error = result.get("error")
        if isinstance(error, str) and error:
            st.error(error)
        warnings = result.get("warnings", [])
        if isinstance(warnings, (list, tuple)):
            messages.update(message for message in warnings if isinstance(message, str) and message)
    for message in sorted(messages):
        st.warning(message)


def select_inspector_example(example: InspectorExample):
    """Load both inputs and reset the uploader before widgets render again."""
    st.session_state["single_prompt"] = example.prompt
    st.session_state["_single_prompt_widget"] = example.prompt
    st.session_state["single_image_path"] = str(example.image_path)
    st.session_state["single_example_title"] = example.title
    st.session_state["single_upload_revision"] = st.session_state.get("single_upload_revision", 0) + 1


def remember_inspector_prompt():
    st.session_state["single_prompt"] = st.session_state["_single_prompt_widget"]


def display_object_name(value, evidence):
    """Escape input text and identify tentative detector-only matches."""
    name = str(value)
    label = escape(name)
    if isinstance(evidence, dict) and evidence.get(name) == "object detector (tentative)":
        label += " (detector: review)"
    return label


def show_hallucination_assessment(result):
    label, indicators, status = hallucination_assessment(result)
    st.subheader("Hallucination assessment")
    if status == "possible":
        st.warning(label)
    elif status == "inconclusive":
        st.warning(label)
    else:
        st.info(label)
    score_col, indicator_col, unverified_col = st.columns(3)
    unverified = result.get("unverified", [])
    unverified_count = len(unverified) if isinstance(unverified, list) else len([value for value in str(unverified).split(", ") if value])
    score_col.metric("Assessment", {"possible": "Review", "inconclusive": "Incomplete", "no_indicators": "No indicators"}[status],
                     help="The current checks are not calibrated to produce a reliable hallucination percentage.")
    indicator_col.metric("Possible hallucination indicators", len(indicators))
    unverified_col.metric("Unverified prompt objects", unverified_count)
    for indicator in indicators:
        st.write("- " + indicator)
    if status == "inconclusive":
        st.caption("Unverified details have not been established as hallucinations.")
    elif unverified_count:
        st.caption("Some prompt details remain unverified; review the possible indicators and image.")
    st.caption("A reliable hallucination percentage is not available: these checks can miss errors, even when no indicators are found.")
    detections = result.get("object_detections", [])
    if isinstance(detections, list) and detections:
        st.markdown("**Object detector evidence**")
        st.caption("Detector scores are not proof. Review candidates score below 0.25 and remain unverified. Boxes are pixel coordinates: left, top, right, bottom.")
        st.dataframe(pd.DataFrame(detections), hide_index=True, use_container_width=True)
    elif result.get("object_detection_status") == "complete":
        st.info("The object detector returned no matches above its threshold. This does not prove an object is absent.")
    elif result.get("object_detection_status") == "no_objects":
        st.info("The prompt has no concrete object terms for the object detector to check.")


# -----------------------------------------------------------------------------
# 3. HERO BANNER & HEADER
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1rem;">
            <div>
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.4rem;">
                    <span style="font-size: 1.8rem;">🧠</span>
                    <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; background: linear-gradient(135deg, #FFFFFF 30%, #A5B4FC 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                        SynthetixAI Hallucination Engine
                    </h1>
                </div>
                <p style="margin: 0; color: #94A3B8; font-size: 1.05rem; max-width: 780px; line-height: 1.5;">
                    Automated Evaluation of Synthetically Generated Images for <b>Prompt Adherence</b>, 
                    <b>Distribution Realism</b> & <b>Visual Hallucination Quantification</b>.
                </p>
            </div>
            <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 0.4rem;">
                <div style="display: flex; gap: 0.4rem;">
                    <span style="background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.4); padding: 0.25rem 0.7rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 700;">
                        v3.0.0 Pro
                    </span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.4rem; font-size: 0.8rem; color: #10B981; margin-top: 0.3rem;">
                    <span class="pulse-dot"></span> <b>Evaluation Workspace</b>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 4. SIDEBAR CONFIGURATION & SYSTEM TELEMETRY
# -----------------------------------------------------------------------------
cfg = load_config()
st.sidebar.markdown(
    """
    <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem;">
        <span style="font-size: 1.5rem;">⚙️</span>
        <h2 style="margin: 0; font-size: 1.25rem; font-weight: 700; color: #F3F4F6;">Platform Controls</h2>
    </div>
    """,
    unsafe_allow_html=True,
)

mode = st.sidebar.radio(
    "Evaluation Workspace",
    [
        "📊 Dataset Analytics & Batch Run",
        "🔍 Single Image Diagnostic Inspector",
        "🖐️ Human Anatomy Benchmark",
    ],
    index=0,
)

st.sidebar.markdown("---")

# Telemetry Hardware Card
device_type = get_device().upper()
model_status = get_model_status()
st.sidebar.markdown(
    f"""
    <div style="background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 0.9rem; margin-bottom: 1.2rem;">
        <div style="font-size: 0.75rem; text-transform: uppercase; color: #64748B; font-weight: 700; letter-spacing: 0.05em; margin-bottom: 0.4rem;">
            Hardware & Models Status
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 0.25rem;">
            <span style="color: #94A3B8;">Compute Device:</span>
            <span style="color: {'#10B981' if device_type == 'CUDA' else '#38BDF8'}; font-weight: 700;">{device_type}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 0.25rem;">
            <span style="color: #94A3B8;">CLIP ViT-B/32:</span>
            <span style="color: #94A3B8; font-weight: 600;">{model_status['clip']}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 0.25rem;">
            <span style="color: #94A3B8;">Salesforce BLIP:</span>
            <span style="color: #94A3B8; font-weight: 600;">{model_status['blip']}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem;">
            <span style="color: #94A3B8;">spaCy NLP Parser:</span>
            <span style="color: #94A3B8; font-weight: 600;">{model_status['spacy']}</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem;">
            <span style="color: #94A3B8;">MediaPipe:</span>
            <span style="color: #94A3B8; font-weight: 600;">{model_status['mediapipe']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

include_anatomy = st.sidebar.checkbox(
    "MediaPipe Anatomical Checks",
    value=True,
    help="Checks hand landmarks and joint geometry. Extended-finger counts are pose estimates.",
)
include_grounding = st.sidebar.checkbox(
    "Object detection (OWL-ViT)", value=False,
    help="Optionally check requested objects in the image. This uses extra memory, can be slow on CPU, and requires locally cached OWL-ViT weights.",
)

clean_dir = cfg.get("paths", {}).get("output_clean_dir", "outputs/clean_images")
hallucinated_dir = cfg.get("paths", {}).get("output_hallucinated_dir", "outputs/hallucinated_images")
review_dir = cfg.get("paths", {}).get("output_review_dir", "outputs/review_images")
os.makedirs(clean_dir, exist_ok=True)
os.makedirs(hallucinated_dir, exist_ok=True)
os.makedirs(review_dir, exist_ok=True)


# =============================================================================
# MODE 1: DATASET ANALYTICS & BATCH RUN
# =============================================================================
if mode == "📊 Dataset Analytics & Batch Run":
    with st.expander("Object detection validation results"):
        validation_path = os.path.join(os.path.dirname(__file__), "data", "benchmarks", "object_detection_smoke_results.json")
        try:
            with open(validation_path, encoding="utf-8") as source:
                validation = json.load(source)
            metrics = validation["metrics"]
            st.write(f"OWL-ViT smoke test: {metrics['images']} images, {metrics['labels']} labeled object checks. Threshold: {validation['threshold']}.")
            st.write(f"Correct detections: {metrics['tp']} / {metrics['tp'] + metrics['fn']} present labels. False detections: {metrics['fp']} / {metrics['fp'] + metrics['tn']} absent labels.")
            st.caption(f"Run: {validation['run_utc']} | {validation['elapsed_seconds']:.1f}s including model loading. This small manually annotated example set is not an independent accuracy benchmark and does not validate hallucination, captioning, or anatomy scores.")
        except (OSError, ValueError, KeyError, TypeError):
            st.info("No validation report is available. Run scripts/benchmark_grounding.py with --summary to generate one.")
    col_opt1, col_opt2 = st.columns([2, 1])

    with col_opt1:
        st.subheader("📁 Dataset Configuration")
        dataset_source = st.selectbox(
            "Select Evaluation Target Dataset",
            [
                "Default DiffusionDB Benchmark (data/dataset.csv)",
                "Mixed Ground-Truth Dataset (data/mixed_dataset.csv)",
                "Upload Custom CSV Dataset",
            ],
        )

    df: Optional[pd.DataFrame] = None

    if "Default DiffusionDB" in dataset_source:
        dataset_path = cfg.get("paths", {}).get("dataset_csv", "data/dataset.csv")
        resolved_csv = resolve_image_path(dataset_path)
        if os.path.exists(resolved_csv):
            df = pd.read_csv(resolved_csv)
            with col_opt2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                st.info(f"Loaded **{len(df):,}** DiffusionDB samples.")
        else:
            st.error(f"Dataset CSV not found at {dataset_path}.")

    elif "Mixed Ground-Truth" in dataset_source:
        mixed_path = resolve_image_path("data/mixed_dataset.csv")
        if os.path.exists(mixed_path):
            df = pd.read_csv(mixed_path)
            with col_opt2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                st.info(f"Loaded **{len(df):,}** mixed samples (COCO + Synthetic).")
        else:
            st.warning("mixed_dataset.csv not found. Run scripts/generate_mixed_dataset.py.")

    elif "Upload Custom" in dataset_source:
        uploaded_file = st.file_uploader("Upload CSV (must contain 'prompt' and 'image_path')", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            with col_opt2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                st.success(f"Uploaded **{len(df):,}** custom samples.")

    if df is not None and not df.empty:
        req_cols = ["prompt", "image_path"]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            st.error(f"Missing required columns in CSV: `{missing_cols}`")
        else:
            st.markdown("---")
            col_s1, col_s2, col_s3 = st.columns([2, 1, 1])

            with col_s1:
                if len(df) == 1:
                    sample_size = 1
                    st.info("This dataset contains one sample.")
                else:
                    sample_size = st.slider(
                        "Batch Evaluation Sample Size",
                        min_value=1,
                        max_value=len(df),
                        value=min(25, len(df)),
                        help="Control how many samples to run through the neural pipeline.",
                    )

            with col_s2:
                compute_fcd_toggle = st.checkbox(
                    "Compute Fréchet CLIP Distance",
                    value=True,
                    help="Calculates distributional realism against reference baseline.",
                )

            with col_s3:
                st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
                run_eval_btn = st.button("🚀 Start Evaluation", type="primary", use_container_width=True)

            if run_eval_btn:
                df_eval = df.head(sample_size).copy().reset_index(drop=True)
                results = []
                progress_bar = st.progress(0)
                status_box = st.empty()

                start_time = time.time()
                total = len(df_eval)

                for i, row in df_eval.iterrows():
                    status_box.markdown(
                        f"""
                        <div style="background: rgba(108, 99, 255, 0.1); border: 1px solid rgba(108, 99, 255, 0.3); border-radius: 8px; padding: 0.6rem 1rem;">
                            <b>Processing Sample {i+1} of {total}:</b> <i>"{escape(str(row['prompt'])[:70])}..."</i>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    res = cached_evaluate(
                        row["prompt"], row["image_path"], include_anatomy=include_anatomy,
                        _progress_callback=status_box.info,
                        include_grounding=include_grounding,
                    )
                    results.append(res)
                    progress_bar.progress((i + 1) / total)

                    # Auto-route into clean / hallucinated output folders
                    img_p = res.get("image_path", "")
                    if not res.get("error") and os.path.exists(img_p):
                        fname = f"{uuid.uuid4().hex[:8]}_{os.path.basename(img_p)}"
                        if res.get("review_required", False):
                            shutil.copy(img_p, os.path.join(review_dir, fname))
                        elif res["hallucination_score"] >= 70.0:
                            shutil.copy(img_p, os.path.join(clean_dir, fname))
                        else:
                            shutil.copy(img_p, os.path.join(hallucinated_dir, fname))

                report_df = generate_report(results)
                st.session_state["report_df"] = report_df

                # FCD Calculation
                st.session_state["fcd_score"] = None
                if compute_fcd_toggle:
                    valid_paths = [r["image_path"] for r in results
                                   if not r.get("error") and os.path.exists(r.get("image_path", ""))]
                    if len(valid_paths) >= 2:
                        with st.spinner("Computing Fréchet CLIP Distance against COCO baseline..."):
                            fcd = compute_fcd_for_generated(valid_paths)
                            st.session_state["fcd_score"] = fcd
                    else:
                        st.session_state["fcd_score"] = None
                elapsed = round(time.time() - start_time, 2)
                st.session_state["eval_time"] = elapsed
                failed = sum(bool(result.get("error")) for result in results)
                if failed:
                    status_box.warning(f"Evaluated {total - failed} of {total} samples in {elapsed}s; {failed} failed.")
                else:
                    status_box.success(f"✨ Successfully evaluated {total} samples in {elapsed}s ({round(elapsed/max(total,1), 2)}s / sample)!")

    # DISPLAY DASHBOARD IF EVALUATION COMPLETED
    if "report_df" in st.session_state:
        report_df: pd.DataFrame = st.session_state["report_df"]
        show_evaluation_warnings(report_df.to_dict("records"))
        if "error" in report_df:
            report_df = report_df[report_df["error"].isna() | report_df["error"].eq("")]
        if report_df.empty:
            st.info("No successful evaluations are available. Fix the reported errors and retry.")
            st.stop()
        stats = compute_summary_statistics(report_df)

        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
        tab_analytics, tab_explorer, tab_inspector = st.tabs(
            [
                "📊 Executive Visual Analytics",
                "📋 Data Explorer & CSV Export",
                "🔬 Deep Neural Sample Inspector",
            ]
        )

        # -----------------------------
        # TAB 1: EXECUTIVE ANALYTICS
        # -----------------------------
        with tab_analytics:
            # 4 KPI Cards
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)

            with kpi1:
                st.markdown(
                    f"""
                    <div class="kpi-card kpi-adherence">
                        <div class="kpi-title">🎯 Prompt Adherence</div>
                        <div class="kpi-value">{stats['avg_adherence']:.1f}<span style="font-size: 1.1rem; color: #64748B;">/100</span></div>
                        <div class="kpi-subtext">Precision, recall & semantic match</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with kpi2:
                st.markdown(
                    f"""
                    <div class="kpi-card kpi-hallucination">
                        <div class="kpi-title">🛡️ Needs Review</div>
                        <div class="kpi-value">{stats['hallucinated_samples']}</div>
                        <div class="kpi-subtext">Samples with unresolved flags or weak signals</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with kpi3:
                st.markdown(
                    f"""
                    <div class="kpi-card kpi-realism">
                        <div class="kpi-title">🎨 Visual Realism</div>
                        <div class="kpi-value">{stats['avg_realism']:.1f}<span style="font-size: 1.1rem; color: #64748B;">/100</span></div>
                        <div class="kpi-subtext">CLIP prompt contrast realism</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with kpi4:
                st.markdown(
                    f"""
                    <div class="kpi-card kpi-composite">
                        <div class="kpi-title">🌟 Composite Quality</div>
                        <div class="kpi-value">{stats['avg_final']:.1f}<span style="font-size: 1.1rem; color: #64748B;">/100</span></div>
                        <div class="kpi-subtext">Balanced tripartite quality index</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

            # Secondary KPI Banner
            fcd_score = st.session_state.get("fcd_score")
            fcd_badge = f"`{fcd_score:.3f}`" if fcd_score is not None else "`N/A`"

            st.markdown(
                f"""
                <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 12px; padding: 0.8rem 1.4rem; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem;">
                    <div>
                        <span style="color: #94A3B8; font-size: 0.9rem;">High Consistency, No Unresolved Flags:</span>
                        <b style="color: #10B981; font-size: 1.05rem;"> {stats['clean_samples']} of {stats['total_samples']} ({stats['clean_rate_pct']}%)</b>
                    </div>
                    <div>
                        <span style="color: #94A3B8; font-size: 0.9rem;">Needs Review:</span>
                        <b style="color: #EF4444; font-size: 1.05rem;"> {stats['hallucinated_samples']} of {stats['total_samples']} ({stats['hallucinated_rate_pct']}%)</b>
                    </div>
                    <div>
                        <span style="color: #94A3B8; font-size: 0.9rem;">Fréchet CLIP Distance (FCD):</span> 
                        <b style="color: #38BDF8; font-size: 1.05rem;"> {fcd_badge}</b>
                    </div>
                    <div>
                        <span style="color: #94A3B8; font-size: 0.9rem;">Average CLIP Alignment:</span> 
                        <b style="color: #A5B4FC; font-size: 1.05rem;"> {stats['avg_clip']:.3f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Visual Charts Row
            c_chart1, c_chart2 = st.columns(2)

            with c_chart1:
                fig_dist = create_score_distribution_chart(report_df)
                st.plotly_chart(fig_dist, use_container_width=True)

            with c_chart2:
                fig_scatter = create_scatter_plot(report_df)
                st.plotly_chart(fig_scatter, use_container_width=True)

            # Hallucination Incident Breakdown
            fig_penalty = create_penalty_breakdown_chart(report_df)
            st.plotly_chart(fig_penalty, use_container_width=True)

        # -----------------------------
        # TAB 2: DATA EXPLORER & CSV EXPORT
        # -----------------------------
        with tab_explorer:
            st.subheader("Interactive Sample Records & Filtering")

            filter_adherence = st.slider(
                "Filter by Minimum Adherence Score",
                min_value=0.0, max_value=100.0, value=0.0, step=5.0,
            )

            filtered_df = report_df[
                report_df["adherence_score"] >= filter_adherence
            ].copy()

            # Add status badge column
            review_flags = filtered_df.get("review_required", pd.Series(False, index=filtered_df.index)).fillna(False).astype(bool)
            filtered_df["Status"] = (review_flags | (filtered_df["hallucination_score"] < 70.0)).map(
                {True: "Needs review", False: "High consistency"}
            )

            display_cols = [
                "Status",
                "hallucination_status",
                "final_score",
                "adherence_score",
                "realism_score",
                "clip_score",
                "prompt",
                "matched",
                "missing",
                "unverified",
                "extra",
                "anatomy_details",
            ]
            valid_disp_cols = [c for c in display_cols if c in filtered_df.columns]

            st.dataframe(filtered_df[valid_disp_cols], use_container_width=True, height=400)

            # CSV Download Button
            csv_payload = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Full Evaluation Report (CSV)",
                data=csv_payload,
                file_name=f"hallucination_evaluation_report_{int(time.time())}.csv",
                mime="text/csv",
                type="primary",
            )

        # -----------------------------
        # TAB 3: DEEP SAMPLE INSPECTOR
        # -----------------------------
        with tab_inspector:
            st.subheader("Multi-Signal Neural Inspector")

            sample_idx = st.selectbox(
                "Select Sample to Inspect",
                options=list(range(len(report_df))),
                format_func=lambda i: f"Sample #{i+1}: {report_df.iloc[i]['prompt'][:70]}...",
            )

            sample_data = report_df.iloc[sample_idx]
            sample_evidence = sample_data.get("object_evidence", {})
            show_hallucination_assessment(sample_data.to_dict())
            col_view_img, col_view_radar, col_view_gauge = st.columns([1.1, 1.3, 1])

            with col_view_img:
                img_path = sample_data["image_path"]
                if os.path.exists(img_path):
                    st.image(img_path, caption=f"Sample #{sample_idx+1}", use_container_width=True)
                else:
                    st.warning(f"Image not found at path: {img_path}")

            with col_view_radar:
                fig_radar = create_radar_chart(sample_data.to_dict())
                st.plotly_chart(fig_radar, use_container_width=True)

            with col_view_gauge:
                fig_gauge = create_gauge_chart(sample_data["final_score"], title="Composite Quality")
                st.plotly_chart(fig_gauge, use_container_width=True)

            # Detailed Diagnostics Cards
            st.markdown(
                f"""
                <div class="glass-panel" style="margin-top: 1rem;">
                    <div style="font-size: 1.1rem; font-weight: 700; color: #FFFFFF; margin-bottom: 0.6rem;">
                        📝 Text & Visual Analysis
                    </div>
                    <div style="margin-bottom: 0.5rem;">
                        <span style="color: #94A3B8; font-weight: 600;">Original Prompt:</span> 
                        <span style="color: #F8FAFC;">"{escape(str(sample_data['prompt']))}"</span>
                    </div>
                    <div style="margin-bottom: 0.8rem;">
                        <span style="color: #94A3B8; font-weight: 600;">BLIP Generated Caption:</span> 
                        <span style="color: #A5B4FC; font-style: italic;">"{escape(str(sample_data.get('caption', 'N/A')))}"</span>
                    </div>
                    <div style="display: flex; gap: 1rem; flex-wrap: wrap;">
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">MATCHED ENTITIES</span>
                            {''.join([f'<span class="badge-chip badge-matched">✓ {display_object_name(o, sample_evidence)}</span>' for o in str(sample_data.get('matched', '')).split(', ') if o and o != 'None']) or '<span style="color: #64748B; font-size: 0.85rem;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">NOT VERIFIED</span>
                            {''.join([f'<span class="badge-chip badge-extra">? {escape(str(o))}</span>' for o in str(sample_data.get('unverified', '')).split(', ') if o and o != 'None']) or '<span style="color: #64748B; font-size: 0.85rem;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">ADDITIONAL CAPTION DETAILS</span>
                            {''.join([f'<span class="badge-chip badge-extra">! {escape(str(o))}</span>' for o in str(sample_data.get('extra', '')).split(', ') if o and o != 'None']) or '<span style="color: #64748B; font-size: 0.85rem;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">ANATOMICAL DIAGNOSTIC</span>
                            <span class="badge-chip badge-anatomy">{escape(str(sample_data.get('anatomy_details', 'None')))}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =============================================================================
# MODE 2: SINGLE IMAGE DIAGNOSTIC INSPECTOR
# =============================================================================
elif mode == "🔍 Single Image Diagnostic Inspector":
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <h2 style="margin: 0; font-size: 1.5rem; font-weight: 700;">Live Multimodal Diagnostic Inspector</h2>
            <p style="margin: 0; color: #94A3B8; font-size: 0.95rem;">
                Run real-time inference across BLIP, OpenCLIP, spaCy, and MediaPipe on any image.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("AI-generated example images and prompts")
    st.caption("Choose an AI-generated example to load its image and prompt, then edit the prompt or analyze it below.")
    examples = get_inspector_examples()
    for start in range(0, len(examples), 3):
        example_cols = st.columns(3)
        for column, example in zip(example_cols, examples[start : start + 3]):
            with column:
                st.image(str(example.image_path), caption=example.title, width="stretch")
                st.caption(example.prompt)
                st.button(
                    f"Use {example.title}", key=f"single_example_{example.id}",
                    on_click=select_inspector_example, args=(example,), use_container_width=True,
                )
    if not examples:
        st.info("No bundled examples are available. Upload an image and enter a prompt below.")

    st.session_state.setdefault("single_prompt", "")
    st.session_state.setdefault("_single_prompt_widget", st.session_state["single_prompt"])

    col_in1, col_in2 = st.columns([1.2, 1])

    with col_in1:
        custom_prompt = st.text_input(
            "Target Text Prompt", key="_single_prompt_widget",
            on_change=remember_inspector_prompt, placeholder="Describe what the image should show",
        )
        uploaded_img = st.file_uploader(
            "Upload Image to Inspect (PNG, JPG, WEBP)", type=["jpg", "jpeg", "png", "webp"],
            key=f"single_upload_{st.session_state.get('single_upload_revision', 0)}",
        )

    active_image = None
    active_image_input = None
    if uploaded_img is not None:
        active_image_input = uploaded_img.getvalue()
        active_image = Image.open(uploaded_img).convert("RGB")
    elif "single_image_path" in st.session_state and os.path.exists(st.session_state["single_image_path"]):
        active_image_input = st.session_state["single_image_path"]
        active_image = Image.open(st.session_state["single_image_path"]).convert("RGB")

    with col_in2:
        if active_image is not None:
            preview_label = "Uploaded image" if uploaded_img is not None else st.session_state.get("single_example_title", "Selected image")
            st.image(active_image, caption=preview_label, width="stretch")
        else:
            st.info("Choose an example above or upload your own image to see a preview.")

    if active_image is not None and custom_prompt:
        current_key = evaluation_key(custom_prompt, active_image_input, include_anatomy, include_grounding)
        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        analyze_btn = st.button("🚀 Analyze Image", type="primary", use_container_width=True)

        if analyze_btn:
            stage_status = st.empty()
            with st.spinner("Executing neural inspection pipeline (BLIP, OpenCLIP, spaCy, MediaPipe)..."):
                start_t = time.time()
                eval_res = cached_evaluate(
                    custom_prompt, active_image_input, include_anatomy=include_anatomy,
                    _progress_callback=stage_status.info,
                    include_grounding=include_grounding,
                )
                exec_time = round(time.time() - start_t, 2)

            stage_status.empty()
            st.session_state["single_result"] = eval_res
            st.session_state["single_result_key"] = current_key
            st.session_state["single_result_time"] = exec_time

        if st.session_state.get("single_result_key") == current_key:
            eval_res = st.session_state["single_result"]
            exec_time = st.session_state["single_result_time"]
            show_evaluation_warnings([eval_res])
            if eval_res.get("error"):
                st.stop()
            if eval_res.get("cache_hit"):
                st.info("Showing a cached result for this image, prompt, and settings.")
            else:
                st.success(f"Evaluation completed in {exec_time}s!")
            st.caption("Scores are estimates; the composite includes an uncalibrated consistency heuristic. Not verified means insufficient evidence, not a missing object. Additional caption details are not automatically hallucinations. The CSV retains the raw heuristic for analysis.")
            show_hallucination_assessment(eval_res)
            if eval_res.get("object_detections"):
                from src.vision.object_grounding import draw_detections
                with st.expander("View object detection boxes", expanded=True):
                    st.image(draw_detections(active_image, eval_res["object_detections"]),
                             caption="Cyan: tentative detection. Amber: lower-confidence review candidate.", width="stretch")
            st.download_button(
                "Download image evaluation (CSV)",
                data=generate_report([eval_res]).to_csv(index=False).encode("utf-8"),
                file_name="image_evaluation.csv", mime="text/csv",
            )
            if eval_res.get("timings"):
                with st.expander("Evaluation timing details"):
                    st.json(eval_res["timings"])

            col_c1, col_c2, col_c3 = st.columns([1, 1.2, 1])

            with col_c1:
                st.image(active_image, caption="Analyzed Image", use_container_width=True)

            with col_c2:
                fig_radar = create_radar_chart(eval_res)
                st.plotly_chart(fig_radar, use_container_width=True)

            with col_c3:
                fig_gauge = create_gauge_chart(eval_res["final_score"], title="Composite Score")
                st.plotly_chart(fig_gauge, use_container_width=True)

            # Entity Diagnostics Box
            single_evidence = eval_res.get("object_evidence", {})
            st.markdown(
                f"""
                <div class="glass-panel">
                    <div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF; margin-bottom: 0.5rem;">
                        🔍 Neural Alignment & Hallucination Breakdown
                    </div>
                    <div style="margin-bottom: 0.4rem;">
                        <span style="color: #94A3B8; font-weight: 600;">Prompt:</span> 
                        <span style="color: #F8FAFC;">"{escape(str(eval_res['prompt']))}"</span>
                    </div>
                    <div style="margin-bottom: 0.8rem;">
                        <span style="color: #94A3B8; font-weight: 600;">BLIP Generated Caption:</span> 
                        <span style="color: #A5B4FC; font-style: italic;">"{escape(str(eval_res.get('caption', 'N/A')))}"</span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem;">
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">MATCHED OBJECTS</span>
                            {''.join([f'<span class="badge-chip badge-matched">✓ {display_object_name(o, single_evidence)}</span>' for o in eval_res['matched']]) or '<span style="color: #64748B;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">NOT VERIFIED</span>
                            {''.join([f'<span class="badge-chip badge-extra">? {escape(str(o))}</span>' for o in eval_res.get('unverified', [])]) or '<span style="color: #64748B;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">ADDITIONAL CAPTION DETAILS</span>
                            {''.join([f'<span class="badge-chip badge-extra">! {escape(str(o))}</span>' for o in eval_res['extra']]) or '<span style="color: #64748B;">None</span>'}
                        </div>
                        <div>
                            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 600; display: block; margin-bottom: 0.2rem;">LANDMARK OBSERVATIONS</span>
                            <span class="badge-chip badge-anatomy">{escape(str(eval_res['anatomy_details']))}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =============================================================================
# MODE 3: HUMAN ANATOMY BENCHMARK
# =============================================================================
elif mode == "🖐️ Human Anatomy Benchmark":
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <h2 style="margin: 0; font-size: 1.5rem; font-weight: 700;">🖐️ Hand & Pose Landmark Benchmark</h2>
            <p style="margin: 0; color: #94A3B8; font-size: 0.95rem;">
                MediaPipe hand landmarks and joint geometry. Extended-finger estimates cannot establish missing or extra fingers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bench_path = resolve_image_path("data/finger_test_dataset.csv")
    if os.path.exists(bench_path):
        bdf = pd.read_csv(bench_path)
        col_b1, col_b2 = st.columns([3, 1])

        with col_b1:
            st.info(f"Loaded **{len(bdf)}** anatomical test pairs from `data/finger_test_dataset.csv`.")
        with col_b2:
            run_bench_btn = st.button("▶ Run Full Benchmark", type="primary", use_container_width=True)

        if run_bench_btn:
            b_results = []
            b_progress = st.progress(0)
            for idx, row in bdf.iterrows():
                res = cached_evaluate(row["prompt"], row["image_path"], include_anatomy=True, include_grounding=include_grounding)
                b_results.append(res)
                b_progress.progress((idx + 1) / len(bdf))

            b_report = generate_report(b_results)
            st.session_state["bench_report"] = b_report

        if "bench_report" in st.session_state:
            bench_report: pd.DataFrame = st.session_state["bench_report"]
            show_evaluation_warnings(bench_report.to_dict("records"))

            # Visual Benchmark Gallery
            st.subheader("Benchmark Test Set Gallery")
            gallery_cols = st.columns(3)
            for i in range(min(3, len(bench_report))):
                with gallery_cols[i]:
                    img_p = bench_report.iloc[i]["image_path"]
                    if os.path.exists(img_p):
                        st.image(img_p, caption=f"Test Case #{i+1}", use_container_width=True)
                        label, _, _ = hallucination_assessment(bench_report.iloc[i].to_dict())
                        st.write(f"**Assessment:** {label}")
                        st.write(f"**Flags:** `{bench_report.iloc[i]['anatomy_details']}`")

            st.subheader("Full Benchmark Records")
            st.dataframe(
                bench_report[
                    [
                        "final_score",
                        "adherence_score",
                        "anatomy_details",
                        "prompt",
                    ]
                ],
                use_container_width=True,
            )
    else:
        st.warning("data/finger_test_dataset.csv not found.")
