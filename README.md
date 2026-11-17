# 🧠 Automated Evaluation of Synthetically Generated Images for Realism and Prompt Adherence (v3)

**SRIB-PRISM Program — CITB_25TS14**

A production-grade, multimodal evaluation framework and interactive dashboard that automatically assesses AI-generated synthetic images for **prompt adherence**, **distribution realism**, and **visual hallucinations** (e.g., missing/extra objects, attribute mismatches, anatomical deformities, and synthetic artifacts).

---

## 🚀 Key Improvements in Version 3

| Area | Version 2 (Legacy) | Version 3 (Current) |
|---|---|---|
| **Architecture** | Scattered scripts (`app.py`, `app1.py`, `app2.py`, `app3.py` in root) | Modular `src/` layout (`nlp`, `vision`, `evaluation`, `reports`, `config`) |
| **Streamlit UI** | 4 fragmented apps with broken features | Single unified application (`app.py`) with 3 complete modes & tabs |
| **Scoring Bug** | `app3.py` capped hallucination score with `min(1.0, ...)` breaking 0–100 scale | Fixed scale normalization; properly calibrated 0–100 scores |
| **Model Loading** | OpenCLIP loaded twice on CPU; models loaded at import time | Lazy singleton model loader with CUDA GPU auto-detection & caching |
| **Human Anatomy** | 150 lines of MediaPipe code hardcoded in Streamlit UI | Dedicated modular `src/vision/anatomy.py` module |
| **Data Separation** | Scripts and 800MB zips mixed inside `data/` | Clear separation: `scripts/`, `data/`, `notebooks/`, and `outputs/` |
| **Configuration** | Hardcoded thresholds and magic constants across multiple files | Centralized `config/settings.yaml` with override support |
| **Testing** | No automated tests | Comprehensive pytest suite in `tests/` |

---

## 🏗️ Architecture

```
                                  ┌───────────────────────────────┐
                                  │      Streamlit Dashboard      │
                                  │           (app.py)            │
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │    src.evaluation.evaluator   │
                                  │       (evaluate_sample)       │
                                  └───────┬───────┬───────┬───────┘
                                          │       │       │
                     ┌────────────────────┘       │       └────────────────────┐
                     ▼                            ▼                            ▼
        ┌─────────────────────────┐  ┌─────────────────────────┐  ┌─────────────────────────┐
        │       NLP Parsing       │  │    Vision & Caption     │  │   Anatomy & Structural   │
        │  src.nlp.prompt_parser  │  │  src.vision.captioning  │  │   src.vision.anatomy    │
        │   (spaCy Noun/Chunks)   │  │    (Salesforce BLIP)    │  │  (MediaPipe Hands/Pose) │
        └────────────┬────────────┘  └────────────┬────────────┘  └────────────┬────────────┘
                     │                            │                            │
                     └────────────────────┐       │       ┌────────────────────┘
                                          ▼       ▼       ▼
                                  ┌───────────────────────────────┐
                                  │      Multi-Metric Engine      │
                                  │  • Object Match & Missing     │
                                  │  • Color & Attribute Align    │
                                  │  • OpenCLIP ViT-B-32 Adherence│
                                  │  • Realism & Fréchet CLIP Dist│
                                  └───────────────┬───────────────┘
                                                  │
                                                  ▼
                                  ┌───────────────────────────────┐
                                  │   Comprehensive Score (0-100) │
                                  │ Adherence / Hallucination /   │
                                  │ Realism / Composite Quality   │
                                  └───────────────────────────────┘
```

---

## 📂 Project Structure

```
hall_v3/
├── .streamlit/
│   └── config.toml               # Streamlit theme (custom dark layout)
├── config/
│   └── settings.yaml             # Centralized thresholds, model weights, and paths
├── data/
│   ├── dataset.csv               # Primary DiffusionDB dataset (1,000 samples)
│   ├── mixed_dataset.csv         # Mixed real + synthetic benchmark
│   ├── finger_test_dataset.csv   # Anatomical hand hallucination dataset
│   ├── finger_test/              # Sample images for anatomical verification
│   ├── real_stats.npz            # Precomputed CLIP embeddings for FCD realism
│   └── README.md                 # Data setup and fallback resolver guide
├── notebooks/
│   ├── README.md                 # Colab and local training guide
│   └── train_hallucination_detector_20k.ipynb  # 20k sample ML training notebook
├── outputs/
│   ├── clean_images/             # High quality images (Score >= 70)
│   ├── hallucinated_images/      # Detected hallucinated images (Score < 70)
│   └── reports/                  # Timestamped CSV evaluation exports
├── scripts/
│   ├── prepare_dataset.py        # DiffusionDB loader and formatter
│   ├── generate_mixed_dataset.py # Mixed real/synthetic generator
│   ├── generate_real_csv.py      # Reference BLIP caption generator for real images
│   └── precompute_real_stats.py  # CLIP stats precomputer for FCD baseline
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration loader and intelligent path resolver
│   ├── nlp/
│   │   ├── __init__.py
│   │   └── prompt_parser.py      # spaCy compound noun and attribute extraction
│   ├── vision/
│   │   ├── __init__.py
│   │   ├── model_loader.py       # Lazy singleton model manager (GPU/CPU)
│   │   ├── captioning.py         # BLIP image captioning pipeline
│   │   ├── clip_utils.py         # OpenCLIP similarity and batch embedding utils
│   │   └── anatomy.py            # MediaPipe hands, pose, and face anomaly detection
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py          # Unified multimodal evaluation engine
│   │   ├── metrics.py            # Precision, recall, and hallucination rates
│   │   └── realism.py            # Single-image realism and dataset-level FCD
│   └── reports/
│       ├── __init__.py
│       └── report_generator.py   # DataFrame report generation & statistical summary
├── tests/
│   ├── __init__.py
│   ├── test_config.py            # Configuration and path resolution tests
│   ├── test_metrics.py           # Precision/recall and semantic match tests
│   └── test_nlp.py               # Prompt and noun-chunk parsing tests
├── app.py                        # Unified, high-performance Streamlit dashboard
├── requirements.txt              # Categorized and deduplicated dependencies
├── pyproject.toml                # Project packaging and metadata
├── .gitignore                    # Production gitignore for ML assets
└── README.md                     # Documentation
```

---

## 📊 Scoring Methodology

### 1. Hallucination Score (0–100, Higher = Cleaner)

Measures the absence of visual hallucinations:
$$\text{penalty} = 20 \times \text{missing\_objs} + 12 \times \text{extra\_objs} + 20 \times \text{color\_mismatches} + 15 \times \text{struct\_violation} + \text{bad\_caption} + \text{low\_clip}$$

$$\text{base\_hallucination} = \max(0, 100 - \text{penalty})$$

When human subjects or hands are present, MediaPipe anatomical analysis is blended:
$$\text{anatomy\_score} = \max(0, 100 - (\text{anomaly\_score} \times 100))$$
$$\text{final\_hallucination} = 0.60 \times \text{base\_hallucination} + 0.40 \times \text{anatomy\_score}$$

### 2. Prompt Adherence Score (0–100)

Evaluates how faithfully the generated image represents what was requested in the text prompt:
$$\text{adherence} = (0.40 \times \text{recall} + 0.30 \times \text{precision} + 0.30 \times \max(0, \text{clip\_score})) \times 100$$

### 3. Realism Score (0–100)

- **Single Image**: Normalized CLIP prompt contrast between photo-realism and distorted AI artifacts.
- **Dataset Level (FCD)**: Fréchet CLIP Distance between generated embeddings and real reference distribution:
$$d^2 = \|\mu_1 - \mu_2\|^2 + \text{Tr}(\Sigma_1 + \Sigma_2 - 2\sqrt{\Sigma_1\Sigma_2})$$

### 4. Composite Quality Score (0–100)

$$\text{composite} = \frac{1}{3}\text{adherence} + \frac{1}{3}\text{hallucination} + \frac{1}{3}\text{realism}$$

---

## ⚡ Quick Start

### 1. Installation

```bash
# Clone or navigate to the repository
cd hall_v3

# Install dependencies
pip install -r requirements.txt

# Download spaCy language model
python -m spacy download en_core_web_sm
```

### 2. Run the Dashboard

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### 3. Run Automated Tests

```bash
python -m pytest tests/
```

---

## 🔧 Standalone Scripts

- **Generate Mixed Dataset**:
  ```bash
  python scripts/generate_mixed_dataset.py
  ```
- **Precompute CLIP Baseline for FCD**:
  ```bash
  python scripts/precompute_real_stats.py
  ```
- **Generate BLIP Captions for Real Images**:
  ```bash
  python scripts/generate_real_csv.py
  ```

---

## 📜 References

- Vipula Rawte et al., *"Defining and Quantifying Visual Hallucinations in Vision-Language Models"*, TrustNLP @ ACL 2025.
- SRIB-PRISM Program — Project ID: `CITB_25TS14`.
