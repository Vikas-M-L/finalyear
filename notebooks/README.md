# Training Notebooks

## `train_hallucination_detector_20k.ipynb`

Research-grade Jupyter Notebook that trains an XGBoost hallucination/faithfulness classifier on ~20,000 DiffusionDB prompt-image pairs.

### Quick Start (Google Colab - Recommended)

1. Upload the notebook to [Google Colab](https://colab.research.google.com/)
2. Go to **Runtime > Change runtime type > GPU (T4)**
3. Run all cells top-to-bottom

The first cell auto-installs all dependencies when running in Colab.

### Quick Start (Local)

```bash
# Install dependencies
pip install torch torchvision transformers open_clip_torch datasets
pip install xgboost shap scikit-learn spacy pandas matplotlib seaborn
pip install mediapipe opencv-python pillow tqdm pyarrow
python -m spacy download en_core_web_sm

# Run
jupyter notebook notebooks/train_hallucination_detector_20k.ipynb
```

### What It Does

| Section | Description |
|---------|-------------|
| 1-4 | Research objective, environment setup, imports, configuration |
| 5-8 | Dataset download (DiffusionDB), inspection, cleaning, leakage-resistant splitting |
| 9-15 | Feature extraction: Prompt decomposition, CLIP, BLIP, Object, Attribute, Relation, Visual Anomaly |
| 16-18 | Feature table merge, weak label generation, human annotation export |
| 19-24 | Training: baselines (LR, RF), XGBoost, hyperparameter search, calibration, test evaluation |
| 25-29 | Error analysis, ablation study, scaling experiment, feature importance, plots |
| 30-33 | Save model, experiment config, prediction API, research summary |

### Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | None (CPU works) | T4 or better |
| RAM | 8 GB | 16 GB |
| Disk | 15 GB | 25 GB |
| Runtime | ~8-12 hrs (CPU) | ~2-3 hrs (T4 GPU) |

### Outputs

```
models/
  xgboost_hallucination_detector.json   # Trained model
  feature_schema.json                    # Feature column definitions
  calibration.pkl                        # Calibrated probability model
  scaler.pkl                             # Feature scaler

results/
  final_metrics.csv                      # Test set metrics
  ablation_results.csv                   # Feature group ablation
  data_scaling.csv                       # Training size scaling
  feature_importance.csv                 # Feature importances
  error_analysis.csv                     # FP/FN examples
  experiment_config.json                 # Full reproducibility config
  *.png                                  # All evaluation plots

data/
  features/all_features.parquet          # Complete feature table
  splits/{train,validation,test}.csv     # Data splits
  annotations/human_annotation_template.csv  # For human validation
```

### Important Notes

- **Weak Supervision**: DiffusionDB has no hallucination labels. All labels are weak labels from evidence signals.
- **Caching**: Every feature extraction step saves checkpoints. Restart the notebook without re-extracting.
- **Reproducibility**: All random seeds are fixed. Full config saved to `experiment_config.json`.
