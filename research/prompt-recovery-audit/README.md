# Caption alert audit

This directory reproduces the study of paired caption preference and single-caption alerts in SynthetixAI. It uses three frozen image–text checkpoints, the official SugarCrepe object/attribute/relation replacement labels, and the project's DiffusionDB manifest. The main evaluation holds out 360 **new** images (120 per edit type) from all 240 development and test images used in the pilot. Each benchmark image has one supported and one edited caption.

## Inputs and setup

Run from the repository root in a Python environment with the project's dependencies. Set up the environment as described in the main README. Additional packages used by these scripts include scikit-learn, SciPy and Matplotlib. See `environment.txt` for versions from the scoring environment. A CPU run can take considerable time, particularly for CLIP L/14.

1. Put the 5,000 [COCO 2017 validation images](https://cocodataset.org/#download) in one directory, with the original filenames.
2. Make the generated image paths in `data/dataset.csv` available through the project's path resolver. The dataset preparation script `scripts/prepare_dataset.py` documents the upstream DiffusionDB subset. Keep the manifest order fixed. Compare retained image hashes with the score archive if reproducing the exact original inputs.
3. Cache each model revision in the table below. For example, with the Hugging Face CLI installed, use `hf download openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Use the equivalent command for the other two checkpoints. The scoring scripts load local weights.

| Model | Checkpoint revision |
| --- | --- |
| openai/clip-vit-base-patch32 | 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 |
| openai/clip-vit-large-patch14 | 32bd64288804d66eefd0ccbe215aa642df71cc41 |
| google/siglip-base-patch16-224 | 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed |

## Reproduce from images

PowerShell example. Set `$cocoImages` to your extracted validation directory. The first command that contacts the network retrieves three public label files, verifies their pinned hashes and saves them locally.

```powershell
$env:HF_DEACTIVATE_ASYNC_LOAD = '1'
$audit = 'research/prompt-recovery-audit'
$cocoImages = 'D:/datasets/coco/val2017'
python "$audit/get_labels.py" audit-work/labels
python "$audit/group_audit.py" --out audit-work/all-generated
python "$audit/pilot.py" --src audit-work/labels --coco $cocoImages --out audit-work/pilot
python "$audit/experiment.py" --previous audit-work/pilot --labels audit-work/labels --coco $cocoImages --out audit-work/followup
python "$audit/analysis.py" --previous audit-work/pilot --out audit-work/followup --manifest data/dataset.csv
python "$audit/plot.py" --out audit-work/followup --figure audit-work/roc.png
python "$audit/figures.py" --out audit-work/followup
```

`pilot.py` and `experiment.py` accept `--models B32 L14 SigLIP`. Score all three before running the full analysis. Use `--single` with `plot.py` for the B/32 manuscript panel. To repeat statistics and figures from the accompanying score archive, start at `analysis.py` and pass its extracted `pilot` and `followup` directories.

## What the outputs measure

- **Source prompts.** The all-image B/32 result averages generations within normalized prompts. The matched encoder comparison selects the first image per prompt. `generated.csv` records these rows, lexical competitors, family identifiers and scores. A lower source score indicates a retrieval loss. Whether another prompt describes the image requires a separate annotation.
- **Fresh benchmark.** Each `*_scores.csv` identifies the original benchmark item, edit type, unique image, split, both captions and both cosine scores. Development images supply calibration only. The full test analysis resamples complete image pairs within edit category. McNemar comparisons use discordant images. An individual image supplies two caption labels but one paired-preference decision.
- **Alerts.** A caption is flagged below its cutoff. ROC AUC uses negative similarity as the alert score, with edited captions as the positive class. Raw score and embedding-centred variants use the same cases. Centering estimates reference vectors from development images and supported development captions; a development row omits itself. The exploratory equal-weight ensemble standardizes each raw cosine on the pooled development captions and averages the three standardized scores. Its low-alert setting targets a 10% observed false-alert budget on supported development captions. Thresholds are stored at full precision in the JSON.
- **Spatial wording.** `*_spatial.csv` contains 36 reciprocal configurations, two views and three descriptions per view. The 12 original configurations use the same pixels across phrasings. The 24 additional configurations vary object sizes, spacing, height and shape ordering. A configuration is solved only when both directions are correct.
- **Human adjudication.** `score_labels.py` joins two independently exported label files from the earlier blinded kit. Run `python research/prompt-recovery-audit/score_labels.py --help` for the inputs. Human labels are collected separately.

The label source is the [official SugarCrepe release](https://github.com/RAIVNLab/sugar-crepe/tree/0047054b243992f0fad63d6f64f7544862daf846). The public repository supplies code and instructions. Obtain datasets and model weights from their respective providers.

## Caption verification and review costs

The revised study pools the original and fresh test cohorts for the three-encoder comparison (480 images). It retains the 120-image development and 360-image fresh split for Table IV, shortcut controls, BLIP ITM, and operating costs. For a quick reproduction, extract the revised score archive and run these commands from its root. No model download is needed for this route.

```powershell
python code/review_analysis.py --pilot pilot --followup followup --out review
python code/review_figures.py --followup followup --out review
```

To generate all new scores from images, first complete the original pilot and follow-up commands above. In the project environment, run the following from the repository root. The photo downloader requires the Python package `requests`. The BLIP match scorer uses the COCO retrieval checkpoint, which is separate from the dashboard caption generator.

```powershell
$audit = 'research/prompt-recovery-audit'
$cocoImages = 'D:/datasets/coco/val2017'
$env:HF_DEACTIVATE_ASYNC_LOAD = '1'
python "$audit/photo_pairs.py" audit-work/photos
hf download Salesforce/blip-itm-base-coco --revision bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c --local-dir audit-work/itm --include "*.json" "*.txt" "pytorch_model.bin"
python "$audit/controls.py" --followup audit-work/followup --pilot audit-work/pilot --coco $cocoImages --photos audit-work/photos --out audit-work/review --itm audit-work/itm --models B32 SigLIP ITM
python "$audit/review_analysis.py" --pilot audit-work/pilot --followup audit-work/followup --out audit-work/review
python "$audit/review_figures.py" --followup audit-work/followup --out audit-work/review
```

The original authors' [What'sUp photo release](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/tree/373b38706ec0f20a2506f61d6e7cae92aa89da31) supplies 48 selected object pairs with independent left and right photographs. The control matrices preserve image identifiers and both caption embeddings for exact image reassignments. The twelve generic bank captions appear in `controls.py`. Photo score files include source paths, content hashes, captions and direction. The native SigLIP cosine cutoff is derived from its learned logit scale and bias at a sigmoid threshold of 0.5. The precision curve assumes class-conditional test rates transfer at the chosen deployment prevalence. Source-family recovery is reported separately in Supplement S1.

## Replicate the training-overlap and matched-cost audit

From the extracted operating-audit archive, the following commands rebuild the estimates, complete numeric ROC traces and external figure using saved scores and image membership.

```powershell
python code/operating_audit.py --followup followup --review review --out operating
python code/operating_figure.py --out operating
```

To reproduce from photographs after preparing the models and earlier scores above, run these commands from the project root. The external test includes the original 96 horizontal photographs and 48 additional on/under photographs, with reversed-subject wording and focal-object substitutions on existing photographs.

```powershell
python "$audit/external_photos.py" audit-work/photos audit-work/operating/probes.json
python "$audit/external_scores.py" --pilot audit-work/pilot --review audit-work/review --photos audit-work/photos --itm audit-work/itm --out audit-work/operating
curl.exe -fL https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json -o audit-work/coco_karpathy_train.json
python "$audit/operating_audit.py" --followup audit-work/followup --review audit-work/review --out audit-work/operating --manifest audit-work/coco_karpathy_train.json
python "$audit/operating_figure.py" --out audit-work/operating
```

The SHA-256 of Salesforce’s training annotation file used in the paper was `462663b401a451f9d1f8b9d0c7fc7dffc387b5392a8d2b5e5d5e5393e4893bfb`. The [published BLIP data loader](https://github.com/salesforce/BLIP/blob/main/data/coco_karpathy_dataset.py) identifies its source. Image ID and normalized caption membership refer specifically to the retrieval fine-tuning recipe. The three matched false-alert counts use the empirical test ROC for comparison; deployment rules use thresholds frozen on development data or supplied by the model.
