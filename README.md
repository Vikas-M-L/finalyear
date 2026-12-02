# SynthetixAI: Image Evaluation Dashboard

This Python project helps review whether an image matches a text prompt. It uses BLIP for captions, CLIP for image–text similarity, spaCy for prompt parsing, MediaPipe for landmark observations, and optional OWL-ViT object detection. Results are estimates and require human review; an unverified object is not necessarily absent.

## Windows setup

These steps use **Windows PowerShell** and Python 3.11, the version used for this project. Install [Python 3.11](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads) first. During Python installation, select **Add Python to PATH**. You need an internet connection and several gigabytes of free disk space for packages and model weights. Downloads can take a while depending on your connection.

1. Open PowerShell and download the project:

   ```powershell
   git clone https://github.com/Vikas-M-L/finalyear.git
   cd finalyear
   ```

   Alternatively, download and extract the repository ZIP from GitHub, then open PowerShell in the extracted folder.

2. Create an isolated environment and install dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   This installs MediaPipe as well as the other Python packages. The packages and models are downloaded separately; they are not included in the repository.

3. Download the CLIP, BLIP and spaCy models once:

   ```powershell
   .\.venv\Scripts\python.exe scripts/download_models.py
   ```

   Wait for `Model setup complete`. This download can take several minutes or longer. Models are saved in your local cache, so normally you do not need to download them again. The dashboard does not automatically download missing model weights during evaluation.

4. **Optional:** download OWL-ViT if you want object-detection boxes:

   ```powershell
   .\.venv\Scripts\python.exe -c "from transformers import OwlViTProcessor, OwlViTForObjectDetection; n='google/owlvit-base-patch32'; OwlViTProcessor.from_pretrained(n); OwlViTForObjectDetection.from_pretrained(n)"
   ```

5. Start the dashboard:

   ```powershell
   .\.venv\Scripts\python.exe scripts/run_dashboard.py
   ```

   Wait for the models to load, then open [http://localhost:8501](http://localhost:8501). Keep PowerShell open while using the dashboard. Press **Ctrl+C** there to stop it. CPU startup and image analysis may take time.

## Using the dashboard

1. Select **Single Image Diagnostic Inspector** in the sidebar.
2. Choose an AI-generated example with **Use**, or upload an image and enter a prompt.
3. Optionally enable **Object detection (OWL-ViT)** in the sidebar after downloading its model.
4. Click **Analyze Image** and review the caption, matches, unverified details and any indicators. Cyan detector boxes are tentative; amber boxes are lower-confidence review candidates.

**Review** means a possible issue needs inspection. **Incomplete** means there is insufficient evidence. **No indicators** means the checks did not flag an issue, not that the image is guaranteed correct. The composite score is an uncalibrated estimate, not a probability of hallucination. MediaPipe landmarks do not prove missing or extra fingers.

## Datasets and validation

The gallery examples are bundled with the project. CSV files may reference images outside the repository: large image folders such as `data/images/` and `data/real/` are excluded from Git. To use batch evaluation, provide the referenced image files locally or upload a CSV with valid `prompt` and `image_path` columns. The original machine's fallback paths may not exist on yours; configure paths in `config/settings.yaml` if needed. The anatomy benchmark uses its own `data/finger_test_dataset.csv` and images.

The bundled object-detection smoke test uses six older images and 19 manually annotated labels. It is too small to establish general accuracy, and its results do not validate the new AI-generated gallery images. Run it with:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_grounding.py data/benchmarks/object_detection_smoke.csv
```

## Troubleshooting

- **`py` or Python 3.11 is not found:** install Python 3.11, reopen PowerShell, and retry. Check with `py -3.11 --version`.
- **Model missing or fallback caption:** connect to the internet, rerun `scripts/download_models.py` using the environment Python, then restart the dashboard.
- **OWL-ViT unavailable:** run the optional download command above and restart the dashboard. Leave the detector off if you do not need it.
- **MediaPipe unavailable:** reinstall dependencies with the requirements command above using Python 3.11. Landmark checks are optional; inspect the sidebar status.
- **Port 8501 is occupied:** run `.\.venv\Scripts\python.exe scripts/run_dashboard.py --server.port 8502` and open `http://localhost:8502`.
- **Dataset image not found:** check the CSV image path exists on your computer. The full dataset images are not included automatically.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

## Project files

- `app.py`: Streamlit dashboard.
- `src/evaluation/`: evaluation and matching logic.
- `src/vision/`: model loading, captioning, detection and landmarks.
- `src/inspector_examples.py`: gallery image and prompt pairs.
- `scripts/`: setup, launch and benchmarking scripts.
- `config/settings.yaml`: paths and evaluation settings.
