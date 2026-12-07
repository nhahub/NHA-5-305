# Land Type Classification Using Deep Learning and Sentinel-2 Satellite Imagery

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-EuroSAT-186e63)](https://github.com/phelber/EuroSAT)

> **Digital Egypt Pioneers Initiative (DEPI) | Group NHA-5-305**
>
> End-to-end satellite land-cover classification using Sentinel-2 imagery, deep learning, Egyptian dataset development and a deployed Streamlit application.

**Supervisor:** Eng. Eslam Elready

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_App-16836b)](https://land-type-classification-nqxkpyxkjhvslp6tx7hssl.streamlit.app/) [![Presentation](https://img.shields.io/badge/Final_Presentation-PPTX-cc6633)](docs/presentation/Final_Presentation.pptx) [![Infographic](https://img.shields.io/badge/Project_Infographic-PNG-157a9c)](docs/infographic/Project_Infographic.png) [![Proposal](https://img.shields.io/badge/Project_Proposal-PDF-6741a5)](docs/proposal/Project_Proposal.pdf) [![Documentation](https://img.shields.io/badge/Project_Documentation-PDF-00796b)](docs/documentation/Project_Documentation.pdf)

## Project deliverables

| Deliverable | Access |
| --- | --- |
| **Live application** | [Open Streamlit](https://land-type-classification-nqxkpyxkjhvslp6tx7hssl.streamlit.app/) |
| Final defense presentation (V4.1, 22 slides) | [Download PowerPoint](docs/presentation/Final_Presentation.pptx) |
| Project infographic | [View full-resolution PNG](docs/infographic/Project_Infographic.png) |
| **Project Proposal** | [View PDF on GitHub](docs/proposal/Project_Proposal.pdf) · [Google Drive](https://drive.google.com/drive/folders/1iWDkz5IqcSncuI1d19qb5Ix-a5Q5qt1a?usp=sharing) |
| **Project Documentation** | [View PDF on GitHub](docs/documentation/Project_Documentation.pdf) · [Google Drive](https://drive.google.com/drive/folders/13UrE8H5JHlVqNO-xIonyPl4NG2E_Oxot?usp=sharing) |
| Project Infographic — Google Drive | [Open Google Drive folder](https://drive.google.com/drive/folders/16wndlttlNCmKbfK4BYBBtukZjKvoNM7O?usp=sharing) |
| Presentation — Google Drive | [Open Google Drive folder](https://drive.google.com/drive/folders/1kxhV-tRmP47YbsbRq3RS6XngZJ6bJ_sm?usp=drive_link) |
| V1 research notebook | [Open notebook](Land_Type_Classification_Final.ipynb) |
| RGB V2 notebook | [Open notebook](Land_Intelligence_V2_RGB_Colab.ipynb) |
| Application documentation | [Web app guide](Web_App/README.md) |

[![Project infographic](docs/infographic/Project_Infographic.png)](docs/infographic/Project_Infographic.png)

## Team members & contributions

**DEPI Graduation Project · NHA-5-305**

| Team member | Role | Contributions |
| --- | --- | --- |
| **Mohamed Fathy Elsayed Youssef** | **Team Leader & RGB Model Development** | Team coordination, transfer learning, RGB ResNet50 and EfficientNet-B0, training strategy and RGB V2 extension. |
| Mohamed Masoud Saleh Masoud | Data Collection & Exploration | EuroSAT and Egyptian imagery collection, dataset exploration, class distribution and quality assessment. |
| Mohamed Elshahat Rizk Jafar | Deployment & Final Product | Streamlit application, checkpoint integration, inference and model routing, deployment, repository organization and application testing. |
| Mohamed Nasser Elden Abdelfattah Ahmed Alam | Data Preparation & Engineering | Cleaning, labeling, class mapping, preprocessing, augmentation, dataset integration, splitting and DataLoaders. |
| Menna Allah Mahmoud Ali Abdelrazek | Multispectral & Model Evaluation | 13-band model development, experimental metrics, model comparison, confusion matrices, error analysis and Grad-CAM. |

## Project highlights

| Benchmark patches | Selected Egyptian patches | Approved desert extension | Evaluated configurations |
| ---: | ---: | ---: | ---: |
| 27,000 | 7,817 | 315 | 5 |

| Best V1 accuracy | Best RGB V2 accuracy | RGB V2 classes | Multispectral V1 bands / classes |
| ---: | ---: | ---: | ---: |
| 98.69% | 98.44% | 11 | 13 / 10 |

These are held-out benchmark observations, not estimates of performance on arbitrary satellite images or independent Egyptian locations.

## Land Intelligence V2

RGB V2 extends the original ten EuroSAT categories with `DesertBareLand`, using ResNet50 and EfficientNet-B0. The 13-band multispectral model remains a ten-class V1 model. The app routes compatible uploads using input format and channel information, supports location-based RGB classification, and includes batch classification and Smart Review. See [saved V2 results](Web_App/checkpoints/v2/rgb_test_summary.json) and the [web app guide](Web_App/README.md).

## Table of contents

- [Project deliverables](#project-deliverables) · [Team contributions](#team-members--contributions) · [Project highlights](#project-highlights)

- [Project overview](#project-overview) · [Objectives](#problem-statement-and-objectives) · [Datasets](#dataset-and-land-cover-classes) · [Egyptian dataset](#egyptian-dataset-and-desert-extension)
- [Methods](#methods-and-architectures) · [Data preparation](#data-preparation-and-reproducibility) · [Training](#training-and-evaluation-methodology) · [Results](#final-experimental-results) · [Interpretability](#interpretability-and-error-analysis)
- [Repository organization](#repository-organization) · [Run the app](#running-the-web-application) · [Deployment](#deploying-to-streamlit-community-cloud) · [Integrity](#checkpoint-integrity) · [Reproduction](#reproducing-the-notebook)
- [Limitations](#input-specifications-and-limitations) · [Troubleshooting](#troubleshooting) · [Smart Review](#smart-review--multi-model-comparison) · [Future work](#future-work) · [References](#references-and-acknowledgements)

## Project overview

The project predicts one land-cover label per satellite image patch, rather than segmenting individual pixels. It combines three components:

- **V1 research:** matched RGB and 13-band EuroSAT experiments, reproducible splits, transfer learning, evaluation, error analysis and Grad-CAM in [the original notebook](Land_Type_Classification_Final.ipynb).
- **Egyptian data development and RGB V2:** a separate Egyptian reference collection and an approved 315-image desert extension used to develop two 11-class RGB models in [the V2 notebook](Land_Intelligence_V2_RGB_Colab.ipynb).
- **Deployment:** CPU inference using saved checkpoints in [Web_App](Web_App/), without retraining or downloading EuroSAT.

### End-to-end workflow

```mermaid
flowchart TD
    A[EuroSAT RGB and MSI] --> B[EDA and quality checks]
    B --> C[Matched V1 splits and preprocessing]
    C --> D[V1 RGB and MSI training]
    E[Egyptian imagery] --> F[Reference labels and quality screening]
    G[Separate 315 approved desert patches] --> H[RGB V2 grouped split and fine-tuning]
    D --> H
    D --> I[Held-out evaluation and Grad-CAM analysis]
    H --> I
    I --> J[Export checkpoints and manifests]
    J --> K[Streamlit input compatibility and routing]
    K --> L[RGB V2: 11 classes]
    K --> M[MSI V1: 10 classes]
```

The diagram describes the conceptual workflow; Grad-CAM examples are from V1. The Egyptian reference collection is distinct from the V2 desert package.

## Problem statement and objectives

Satellite imagery contains visual and spectral patterns useful for land-cover recognition. Manually interpreting large volumes of imagery can be slow. This project investigates whether transfer learning can classify small satellite patches and whether additional spectral bands improve classification on the EuroSAT benchmark.

**Objectives:**

- Build a reproducible **10-class V1** benchmark and extend RGB to **11 classes**.
- Develop and assess Egyptian reference imagery and an approved desert extension.
- Compare two RGB transfer-learning architectures on **identical held-out RGB test samples**.
- Train a 13-channel multispectral model on the **paired** EuroSAT patches.
- Evaluate accuracy, macro precision, macro recall, macro F1, and class-level confusion.
- Explain selected RGB and multispectral decisions with Grad-CAM.
- Export self-contained, verifiable model weights for standalone inference.
- Make predictions accessible through a simple web application.

## Dataset and land-cover classes

**EuroSAT** contains **27,000** labeled satellite image patches across 10 classes. The RGB version contains 64×64 JPEG images; the multispectral version includes **13-band Sentinel-2 GeoTIFFs**. Multispectral acquisition uses the project's documented official archive, `EuroSAT_MS.zip`.

| Split | Images | Fraction |
| --- | ---: | ---: |
| Training | 18,900 | 70% |
| Validation | 4,050 | 15% |
| Held-out test | 4,050 | 15% |
| **Total** | **27,000** | **100%** |

**V1 class order (also retained as the first ten RGB V2 classes):**

| Index | Class | Description |
| ---: | --- | --- |
| 0 | `AnnualCrop` | Annual agricultural crops |
| 1 | `Forest` | Forested land |
| 2 | `HerbaceousVegetation` | Herbaceous vegetation |
| 3 | `Highway` | Major roads and highways |
| 4 | `Industrial` | Industrial facilities |
| 5 | `Pasture` | Pasture and grazing land |
| 6 | `PermanentCrop` | Permanent crops |
| 7 | `Residential` | Residential development |
| 8 | `River` | Rivers |
| 9 | `SeaLake` | Seas and lakes |
| 10 | `DesertBareLand` | Desert and bare land (RGB V2 only) |

`DesertBareLand` was added to the RGB V2 models. The original 10-class EuroSAT benchmark and the 13-band model use indices 0–9 only.

The dataset's original images and archives are **not** committed to this repository. The notebook obtains the original data through the published source and `torchvision.datasets.EuroSAT`.

## Egyptian dataset and desert extension

The Egyptian Sentinel-2 collection was developed to study local land patterns beyond EuroSAT. Of 8,319 initial patches, 7,817 were selected from 23 satellite scenes. The four reference-label categories describe the collection, not a trained four-class classifier.

| Reference category | Selected patches |
| --- | ---: |
| AgriculturalLand | 888 |
| BuiltUp | 347 |
| Desert | 5,929 |
| WaterBodies | 653 |
| **Total** | **7,817** |

Desert accounts for 75.8% of selected patches. The selected metadata records distinct patch IDs and distinct pixel SHA-256 hashes; this does not establish geographic representativeness or absence of near-duplicates.

### RGB V2 training package

A **separate** desert package contains 315 approved images: 10 individually reviewed and 305 collectively approved after screening; five flagged candidates were excluded. RGB V2 retains the original EuroSAT partitions and adds desert images grouped by source scene.

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| EuroSAT V1 | 18,900 | 4,050 | 4,050 | 27,000 |
| DesertBareLand | 192 | 75 | 48 | 315 |
| **RGB V2** | **19,092** | **4,125** | **4,098** | **27,315** |

The full Egyptian collection and separately prepared V2 input archive are not included in this repository. Independent four-class Egyptian benchmark evaluation remains pending. See the [final presentation](docs/presentation/Final_Presentation.pptx) for collection methodology and visual examples.

## Methods and architectures

| Experiment | Architecture | Channels | Input to network | Fine-tuned components |
| --- | --- | ---: | --- | --- |
| RGB baseline | ImageNet-pretrained **ResNet50** | 3 | 224×224 | `layer4`, final `fc` |
| RGB comparison | ImageNet-pretrained **EfficientNet-B0** | 3 | 224×224 | `features[-2]`, `features[-1]`, classifier |
| Multispectral extension | Modified ImageNet-pretrained **ResNet50** | 13 | 224×224 | 13-channel stem (`conv1`), `layer4`, final `fc` |

In V1, each architecture replaces the final classification head with a 10-class output layer. Multispectral ResNet50 initializes its 13-channel stem from the mean of the pretrained RGB kernels, repeated and rescaled as described in the notebook.

**The model architectures are not identical in optimization settings.** The RGB experiments use Adam with learning rate `1e-4`, while the multispectral experiment uses AdamW (`3e-4`, weight decay `1e-4`) and a validation-loss scheduler. The multispectral comparison is therefore a useful observed benchmark comparison, **not a strictly controlled proof** that spectral channels alone explain the improvement.

### RGB V2 model extension

Both RGB architectures are initialized from verified V1 checkpoints, retain the original ten classifier rows, and add a new desert output. Class-weighted fine-tuning addresses the smaller desert training class. ResNet50 has 23.53M parameters in V1, EfficientNet-B0 4.02M, and multispectral ResNet50 23.56M. Parameter count does not establish inference speed.

## Data preparation and reproducibility

### Split policy

- Seed: **42**; separate stratified training/validation/test membership.
- RGB and multispectral files are checked by **class and filename stem** to establish paired examples. The final audit reports paired RGB/multispectral test membership.
- Test data is excluded from training and validation-based checkpoint selection.
- No image index belongs to two different splits.
- Splitting is **image-level**, **not geographically independent**; neighboring patches or acquisition conditions may be correlated.

### RGB preprocessing

- Input source: original 64×64 EuroSAT RGB image.
- Train-only augmentation: random horizontal/vertical flips and ±15° rotations.
- Resize to **224×224** using the deterministic evaluation transformation.
- Convert to tensor and normalize with ImageNet statistics: mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.
- Validation, test, and website inference use **no random augmentation**.

**Resolution caveat:** Upscaling 64×64 images to 224×224 does not create new physical detail; it changes the model input representation.

### Multispectral preprocessing

- Uses Rasterio and **13 spectral bands**, in the exact order:

  ```text
  B01, B02, B03, B04, B05, B06, B07, B08,
  B09, B10, B11, B12, B8A
  ```

- Handles invalid/nodata pixels as described in the notebook.
- Computes **per-band mean and standard deviation using training images only**, then applies those saved values to validation/test/deployment inputs.
- Resizes 64×64 normalized tensors to 224×224 using bilinear interpolation (`align_corners=False`).
- Applies flips and right-angle rotations **only during training**.
- Does **not** estimate new normalization statistics from website uploads.

### Reproducibility protections

- `random`, NumPy and PyTorch seeds.
- Deterministic CuDNN settings where applicable.
- Worker-seeding and dedicated data-loader generators.
- Validation-loss selection of the best checkpoint, with early stopping.
- Independent CPU loading of saved models, six notebook-side deployment smoke checks, and SHA256 checkpoint verification.
- Machine-readable output: `deployment_manifest.json`, `final_run_audit.json`, and `final_test_metrics.csv`.

The saved run audit reports `evaluation: PASSED`, `checkpoint_hashes_verified: true`, and `smoke_test_count: 6`. See the complete notebook for the original execution logs and figures; these files are not a substitute for inspecting the saved notebook's outputs.

## Training and evaluation methodology

**V1 training:** supervised multiclass cross-entropy. The checkpoints are selected using **validation loss**, not test-set accuracy. The RGB baseline and EfficientNet use transfer learning and validation-based early stopping. The multispectral model also uses a `ReduceLROnPlateau` scheduler.

**V1 evaluation:** one fixed held-out set of 4,050 samples for each model. The notebook reports:

- Test accuracy.
- Macro precision, macro recall, and macro F1.
- Per-class precision, recall and F1 via a classification report.
- Confusion matrices and analysis of commonly confused land-cover categories.
- Correct/incorrect prediction examples and confidence scores.
- Training duration measured in the final execution, not copied from previous runs.

**Accuracy** is correct predictions / test images. **Macro F1** gives every class equal weight when averaging per-class F1 scores.

**RGB V2 training:** class-weighted fine-tuning, batch size 32, learning rate `1e-4`, up to 20 epochs and early-stopping patience 5. Checkpoint selection uses validation loss; best epochs were 13 (ResNet50) and 3 (EfficientNet-B0). The V2 test set contains 4,098 samples.

## Final experimental results

### V1 — EuroSAT benchmark (10 classes)

**Source of truth:** `Web_App/final_test_metrics.csv` and `Web_App/deployment_manifest.json` from `run_20261121_003103_UTC`.

| Model | Test samples | Accuracy | Macro precision | Macro recall | Macro F1 | Errors | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 RGB | 4,050 | **97.90%** | 97.85% | 97.89% | 97.86% | 85 | 4 |
| EfficientNet-B0 RGB | 4,050 | **97.04%** | 96.90% | 96.98% | 96.93% | 120 | 14 |
| ResNet50 Multispectral (13 bands) | 4,050 | **98.69%** | 98.63% | 98.64% | 98.63% | 53 | 20 |

The multispectral ResNet50 achieved the highest observed EuroSAT test accuracy in the final run. This **does not** establish its accuracy on new Egyptian imagery or other geographic regions.

**Final-run measured training time:** ResNet50 RGB ~746.5 s, EfficientNet-B0 ~956.0 s, multispectral ResNet50 ~5017.3 s (environment-dependent).

Previous notebook versions reported slightly different results; the table above refers **only to the final validated run**. The optional native-64×64 ablation has been removed from the final notebook; the main RGB input pipeline continues to resize 64×64 to 224×224.

### RGB V2 — extended benchmark (11 classes)

Source: [RGB V2 test summary](Web_App/checkpoints/v2/rgb_test_summary.json) and final presentation.

| Model | Test samples | Accuracy | Macro precision | Macro recall | Macro F1 | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50 RGB V2 | 4,098 | **98.44%** | 98.48% | 98.56% | **98.52%** | 13 |
| EfficientNet-B0 RGB V2 | 4,098 | 97.39% | 97.05% | 97.55% | 97.29% | 3 |

V1 and V2 differ in class count, test membership and training settings; their scores should not be treated as a controlled comparison.

### DesertBareLand held-out results

| Metric | ResNet50 V2 | EfficientNet-B0 V2 |
| --- | ---: | ---: |
| True positives | 48/48 | 48/48 |
| False positives | 0 | 3 |
| Precision | 100% | 94.12% |
| Recall | 100% | 100% |
| F1 | 100% | 96.97% |

These results apply only to the 48 actual desert samples in the V2 test set and do not demonstrate universal desert recognition.

## Interpretability and error analysis

The notebook includes:

- Class-wise confusion matrices and reports for the models.
- Examples of correctly and incorrectly classified images.
- Grad-CAM visualization for RGB and 13-band ResNet50 to examine influential image regions.
- Joint RGB versus multispectral error analysis on paired held-out samples.

Grad-CAM helps visualize regions relevant to a prediction but is **not** a proof of causality or geographic robustness. Full visual outputs are preserved in the final `.ipynb`.

## Repository organization

```text
NHA-5-305/
├── .gitignore
├── .streamlit/config.toml
├── README.md
├── Land_Type_Classification_Final.ipynb
├── Land_Intelligence_V2_RGB_Colab.ipynb
├── STREAMLIT_DEPLOYMENT_GUIDE_EN.md
├── VERIFICATION_REPORT.md
├── docs/
│   ├── presentation/Final_Presentation.pptx
│   ├── infographic/Project_Infographic.png
│   ├── proposal/Project_Proposal.pdf
│   └── documentation/Project_Documentation.pdf
└── Web_App/
    ├── app.py
    ├── inference.py
    ├── image_upload.py
    ├── location_imagery.py
    ├── location_tab.py
    ├── batch_inference.py
    ├── batch_analytics.py
    ├── smart_review.py
    ├── requirements.txt
    ├── README.md
    ├── BATCH_CLASSIFICATION_GUIDE.md
    ├── deployment_manifest.json
    ├── final_test_metrics.csv
    ├── final_run_audit.json
    ├── verify_package.py
    ├── tests/
    └── checkpoints/
        ├── best_efficientnet_b0_eurosat_two_blocks.pth
        ├── best_resnet50_eurosat.pth
        ├── best_resnet50_eurosat_multispectral.pth
        └── v2/
            ├── efficientnet_b0_11class_rgb/best.pth
            ├── resnet50_11class_rgb/best.pth
            ├── rgb_test_summary.json
            └── v2_export_manifest.json
```

Five trained checkpoint files are included. See the [deployment guide](STREAMLIT_DEPLOYMENT_GUIDE_EN.md), [verification report](VERIFICATION_REPORT.md), and [batch guide](Web_App/BATCH_CLASSIFICATION_GUIDE.md).

## Running the web application

### Prerequisites

- Python **3.11**, 64-bit (recommended for reproducible CPU installation).
- Internet on first setup to install dependencies.
- The two RGB V2 checkpoints and the 13-band checkpoint included in the repository.

Clone the official repository if needed:

```bash
git clone https://github.com/nhahub/NHA-5-305.git
cd NHA-5-305
```

From the **repository root**:

```bash
python -m pip install -r Web_App/requirements.txt
python Web_App/verify_package.py
python -m unittest discover -s Web_App/tests -v
streamlit run Web_App/app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`) in Chrome. Use **Classify an Image** to upload an RGB image or a compatible 13-band TIFF. The app identifies the input and selects a model automatically. Use **Classify a Location** to analyze recent Sentinel-2 imagery. Each prediction shows the winning class, a softmax score, and the Top 3 scores.

The app runs **on CPU**, lazily loading only the selected model and releasing duplicate weight tensors to reduce memory usage on the free cloud tier. A GPU is not required for inference.

### Testing a real image

1. Obtain a **EuroSAT RGB JPG/PNG** patch you are licensed to use.
2. Open the **Classify an Image** tab and upload the image.
3. Check the detected image type and selected model, then click **Classify Image**.
4. Examine the predicted class and Top 3 scores.
5. To test the multispectral model, upload a **13-band EuroSAT-compatible TIFF** in the same tab. Confirm the band order and pixel scale if the TIFF has no band labels.

Do not use an ordinary smartphone photo to validate EuroSAT classification accuracy.

## Deploying to Streamlit Community Cloud

**Community Cloud** runs this app from **your GitHub repository**; no Docker, Hugging Face Spaces, Colab, or continuously running personal computer is necessary. The project has a [published application](https://land-type-classification-nqxkpyxkjhvslp6tx7hssl.streamlit.app/).

### GitHub preparation

Use `git push` to publish your changes to the intended deployment branch. Each checkpoint is below GitHub's 100 MiB per-file limit. GitHub can warn about the ResNet50 weights because they exceed 50 MiB.

### Cloud deployment form

1. Open **https://share.streamlit.io/** and sign in with GitHub.
2. Choose **Create app → Yup, I have an app**.
3. Select your GitHub repository and your branch (e.g. `main`).
4. Set **Main file path** to **`Web_App/app.py`**.
5. In **Advanced settings**, select **Python 3.11**.
6. Create/deploy the app and inspect its build logs.
7. Open the resulting `*.streamlit.app` URL from another browser/device and run separate RGB and multispectral tests.

Streamlit discovers `Web_App/requirements.txt` beside the selected entrypoint. The configuration at `.streamlit/config.toml` is at the repository root, as required by Community Cloud.

**Deployment status:** the final presentation documents public application rehearsal with RGB and location inputs. The historical [V1 verification report](VERIFICATION_REPORT.md) covers its original scope (three matching hashes and six automated checks), not a new five-model verification or a guarantee of ongoing cloud availability. See the [English deployment guide](STREAMLIT_DEPLOYMENT_GUIDE_EN.md).

## Checkpoint integrity

The exported checkpoint packages are documented in the notebooks and manifests, including:

- `model_state_dict` (trained weights)
- Architecture and input channel count
- Class names and class order
- Expected network image size
- Preprocessing parameters: RGB ImageNet mean/std or multispectral per-band training mean/std, plus 13-band order

`Web_App/deployment_manifest.json` records the original model hashes, and `Web_App/checkpoints/v2/v2_export_manifest.json` records the RGB V2 hashes. `Web_App/inference.py` verifies the checkpoint's SHA256 digest before loading it.

**Never commit** personal credentials, Google Drive tokens, `secrets.toml`, or private files. Keep the deployment app public only if you intend to share the models and code publicly.

## Reproducing the notebook

The notebook is a **research/training artifact**, not a prerequisite for running the deployed application.

1. Open `Land_Type_Classification_Final.ipynb` in **Google Colab**.
2. Select a GPU runtime if retraining is needed; enable/authorize Google Drive backup.
3. Use **Runtime → Restart session and run all** for a clean execution.
4. Let the notebook download EuroSAT RGB and multispectral data, train the three networks, generate plots, and export checkpoints.
5. Check final `PASSED` audit and `final_run_audit.json`; separately review the notebook execution counts and absence of exceptions.
6. Copy the new `*.pth`, `deployment_manifest.json`, and metrics into `Web_App/` **as one consistent run**; do not mix checkpoints and manifest files from different runs.
7. Run `verify_package.py` and automated tests before committing updated checkpoints.

**Do not rerun training just to deploy the website.** The verified, supplied checkpoints are sufficient. GPU training takes considerable time, whereas CPU prediction runs from saved model files.

For RGB V2, follow [the V2 Colab notebook](Land_Intelligence_V2_RGB_Colab.ipynb) using its separately prepared input archive and verified V1 checkpoints. The archive is not committed here; full V2 retraining requires access to it. Published inference does not require this archive.

## Input specifications and limitations

| Property | RGB models | Multispectral model |
| --- | --- | --- |
| File format | JPG/JPEG, PNG | TIFF/GeoTIFF (`.tif`, `.tiff`) |
| Channels | 3 | Exactly 13 |
| Normalization | Checkpoint ImageNet mean/std | Training-only mean/std stored inside checkpoint |
| Resolution | Resized to 224×224 | Resampled to 224×224 |
| Expected source | EuroSAT-style RGB satellite patch | EuroSAT-compatible original Sentinel-2 13-band TIFF |
| Model output | 1 of 11 RGB V2 classes + Top 3 | 1 of 10 EuroSAT V1 classes + Top 3 |

Additional qualifications:

- **Limited desert evaluation:** 48 positive test patches; near-duplicate and spatial-overlap checks remain unverified for V2, and EuroSAT uses image-level splits.

- **No verified geographic transfer:** The held-out EuroSAT split does not prove generalization to independent Egyptian scenes or different countries.
- **Domain shift:** Spatial resolution, season, sensor, atmospheric correction and channel scaling can change predictions.
- **Missing `B10`:** Many Sentinel-2 Level-2A products lack band B10. Do not invent missing channels to fit the multispectral model.
- **Unknown class:** Models choose among supported categories even for out-of-distribution inputs. DesertBareLand is supported by RGB V2 only, not MSI V1.
- **Uncalibrated scores:** A 99% softmax output is not a statistical guarantee of being correct.
- **No segmentation:** This is **patch classification**, not per-pixel semantic segmentation or mapping a large geographic area.
- **No new Egyptian benchmark:** A future optional Egypt evaluation would need independently checked labels and matched inputs; it is **not** part of the reported EuroSAT accuracy.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `ModuleNotFoundError: streamlit` | Install `Web_App/requirements.txt` in Python 3.11. |
| `Checkpoint not found` | Confirm the model's `.pth` file is under `Web_App/checkpoints/` or `Web_App/checkpoints/v2/`. |
| `SHA256 mismatch` | Verify the full checkpoint matches the SHA256 digest recorded in its manifest. |
| Error about 13 bands | Use a TIFF with exactly 13 spectral channels, not ordinary RGB or 12-channel Level-2A. |
| Error about band order | Check TIFF band descriptions; for unnamed TIFFs, manually verify exact order and sensor value units. |
| Streamlit Cloud out-of-memory | The app caches at most one loaded model, but free resources vary; review Cloud logs and resource limits. |
| App does not run after deploy | Verify `Web_App/app.py` as the entrypoint, Python 3.11, the checkpoints, and `Web_App/requirements.txt`. |


## Smart Review & Multi-Model Comparison

The RGB batch workflow also supports **Multi-Model Comparison**. It runs the existing
ResNet50 RGB and EfficientNet-B0 RGB checkpoints on the same uploaded images, then
compares each pair of predictions by filename. This is an inference-only feature:
no retraining, fine-tuning, or checkpoint replacement is required.

### What it adds

- Run both trained RGB models against the same batch of JPG/PNG files or one ZIP archive.
- Load the models sequentially (one model at a time) to reduce peak memory use.
- Compare Top-1 predictions for every image and report agreement, disagreement,
  partial model failure, or total failure.
- Always place disagreements and model failures in the human-review queue.
- Optionally flag low Top-1 scores and small Top-1-vs-Top-2 margins using separate
  per-model thresholds. These optional rules are disabled unless selected.
- Filter comparison results and export all comparisons or only the review queue.

### Interpretation and limitations

- **Agreement is not proof of correctness.** Both models can make the same wrong prediction.
- The agreement rate is a consistency measure among images successfully processed
  by both models; it is not model accuracy.
- Softmax scores are uncalibrated. Optional score and margin thresholds are
  review heuristics, not calibrated confidence estimates, and scores are not
  compared directly across the two model architectures.
- Multi-model comparison currently supports RGB inputs only. The existing
  single-image 13-band multispectral workflow remains unchanged.
- A model failure is retained as a partial/failed comparison row and flagged for review.
- The comparison workflow does not modify checkpoints or train a new model.

### Run tests

```bash
python -m unittest discover -s Web_App/tests -v
python Web_App/verify_package.py
```

See the [batch classification guide](Web_App/BATCH_CLASSIFICATION_GUIDE.md) and [Smart Review test source](Web_App/tests/test_smart_review.py) for documented usage and test coverage.


## Future work

- Independent geographic evaluation on Egyptian locations and more diverse geographically reviewed data.
- Extend multispectral classification to DesertBareLand using compatible, independently reviewed spectral inputs.
- Calibrate model scores and assess domain shift and unknown-class handling.
- Investigate large-area land-cover mapping and semantic segmentation as separate tasks.

## References and acknowledgements

We acknowledge the Digital Egypt Pioneers Initiative, EuroSAT authors and the Copernicus Sentinel-2 programme.

- Helber, P. et al., **EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification** — [paper](https://arxiv.org/abs/1709.00029), [dataset repository](https://github.com/phelber/EuroSAT).
- EuroSAT multispectral archive: [Zenodo](https://zenodo.org/records/7711810).
- [Sentinel-2 mission](https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-2).
- [PyTorch](https://pytorch.org/), [Torchvision](https://pytorch.org/vision/), [Rasterio](https://rasterio.readthedocs.io/), [Scikit-learn](https://scikit-learn.org/), [Streamlit](https://streamlit.io/).
- [Streamlit Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
- [GitHub file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

The experimental findings and deployment files are derived from the **actual final run and checkpoint artifacts supplied with this project**. Metrics are benchmark observations, not guarantees of real-world performance.
