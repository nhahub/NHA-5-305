# Web Application — Streamlit

The main repository documentation is [../README.md](../README.md). This subfolder contains the **inference-only** web application.

Launch from repository root:

```bash
python -m pip install -r Web_App/requirements.txt
python Web_App/verify_package.py
streamlit run Web_App/app.py
```

For Streamlit Community Cloud, use **`Web_App/app.py`** as the entrypoint and **Python 3.11**.

The RGB V2 checkpoints and their Colab export metadata are in `checkpoints/v2/`. The 13-band checkpoint is in `checkpoints/`.

Training data and the research notebook are **not required** to run the web application.

## Classify an image

Upload a satellite patch in **Classify an Image** and click **Classify Image**. The app inspects the file contents and chooses a model before inference.

| Supported upload | Model selection |
| --- | --- |
| JPG, PNG, WebP, BMP, or 8-bit RGB TIFF | RGB model with the highest benchmark Macro F1. The RGB release predicts 11 classes, including `DesertBareLand`. |
| Compatible 13-band Sentinel-2 TIFF | ResNet50 Multispectral predicts the 10 EuroSAT classes. |

Multispectral TIFFs must use the original EuroSAT pixel scale. The app reorders labeled bands automatically. An unlabeled TIFF requires confirmation of the band order and pixel scale. Prediction scores are uncalibrated softmax values.

## Classify a location

Paste a Google Maps pin link or `latitude, longitude` into **Classify a Location**. Choose the width of a square centered on that point to run ResNet50 RGB. An internet connection is required for the [Earth Search catalog](https://github.com/Element84/earth-search) and the [Sentinel-2 image files](https://registry.opendata.aws/sentinel-2-l2a-cogs/).

The default square is 640 × 640 m, one 64 × 64 pixel patch at 10 m resolution. Larger squares are classified in tiles of that size. The model reports its most common class and the share of classified tiles per class. The preview includes the acquisition date, source scene, and number of tiles classified. Model accuracy on this location workflow has yet to be measured on a dedicated test set.


## Batch classification and Smart Review

The Batch tab provides two RGB workflows:

1. **Single-model batch** — run either ResNet50 RGB or EfficientNet-B0 RGB.
2. **Multi-model comparison** — run both models on the same batch and compare their
   per-image Top-1 predictions.

The comparison dashboard reports agreement, disagreement, partial/total model
failures, and the number of images flagged for human review. Disagreements and
model failures are always flagged. Optional rules can flag low Top-1 scores or
small Top-1-vs-Top-2 margins independently for each model.

The app exports:
- `model_comparison_results.csv` — all per-image comparison results.
- `smart_review_queue.csv` — only images requiring human review.

Model execution is sequential to reduce peak memory use. See
[`BATCH_CLASSIFICATION_GUIDE.md`](BATCH_CLASSIFICATION_GUIDE.md) for limits,
interpretation, and operating instructions.

**Important:** agreement does not establish correctness. Softmax scores are
uncalibrated and optional thresholds are review heuristics, not guarantees.
