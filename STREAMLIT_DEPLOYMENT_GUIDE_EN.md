# Deployment Guide — Land Type Classification

## GitHub + Streamlit Community Cloud

**Project:** Land Type Classification Using Deep Learning and Sentinel-2 Satellite Imagery<br>
**Program:** Digital Egypt Pioneers Initiative (DEPI) — Round 5<br>
**Track:** AI & Data Science<br>
**Team:** NHA-5-305<br>
**Supervisor:** Eng. Eslam Elready<br>
**Release:** Land Intelligence V2<br>
**Last Updated:** December 7, 2026<br>
**Repository:** https://github.com/nhahub/NHA-5-305<br>
**Branch:** main<br>
**Application Entrypoint:** Web_App/app.py<br>
**Recommended Python:** 3.11<br>
**Deployment Status:** Published<br>

**Live Application:**

https://land-type-classification-nqxkpyxkjhvslp6tx7hssl.streamlit.app/

---

## 1. Deployment Overview

The project provides an end-to-end satellite land-cover classification system using trained deep learning models and an interactive Streamlit web application.

The final application supports:

- Automatic image-type detection and compatible model routing.
- RGB image classification with 11 land-cover classes.
- Multispectral classification using 13 spectral bands and 10 classes.
- Location-based classification using coordinates or Google Maps pins.
- Batch RGB image classification.
- Multi-model comparison and Smart Review.
- Top-3 predictions and CSV result exports.

The deployed application uses saved PyTorch checkpoints for CPU inference.

Model retraining, Google Colab, GPU hardware, and downloading the original training datasets are not required for application inference.

---

## 2. System Requirements

| Component | Requirement |
|---|---|
| Python | 3.11 recommended |
| Operating System | Windows or Linux |
| Inference Device | CPU |
| Deep Learning Framework | PyTorch |
| Web Framework | Streamlit |
| Image Processing | Torchvision, Pillow, Rasterio |
| Data Processing | NumPy, Pandas |
| Version Control | Git |
| Deployment Platform | Streamlit Community Cloud |
| Dependencies | Web_App/requirements.txt |

Internet access is required for dependency installation and online location imagery retrieval.

A GPU is not required for application inference.

---

## 3. Repository Structure

    NHA-5-305/
    ├── .streamlit/
    │   └── config.toml
    ├── docs/
    │   ├── documentation/
    │   │   └── Project_Documentation.pdf
    │   ├── proposal/
    │   │   └── Project_Proposal.pdf
    │   ├── presentation/
    │   │   └── Final_Presentation.pptx
    │   └── infographic/
    │       └── Project_Infographic.png
    ├── Web_App/
    │   ├── app.py
    │   ├── inference.py
    │   ├── image_upload.py
    │   ├── location_imagery.py
    │   ├── location_tab.py
    │   ├── batch_inference.py
    │   ├── batch_analytics.py
    │   ├── smart_review.py
    │   ├── requirements.txt
    │   ├── README.md
    │   ├── BATCH_CLASSIFICATION_GUIDE.md
    │   ├── deployment_manifest.json
    │   ├── final_test_metrics.csv
    │   ├── final_run_audit.json
    │   ├── verify_package.py
    │   ├── tests/
    │   └── checkpoints/
    ├── Land_Type_Classification_Final.ipynb
    ├── Land_Intelligence_V2_RGB_Colab.ipynb
    ├── README.md
    ├── VERIFICATION_REPORT.md
    ├── STREAMLIT_DEPLOYMENT_GUIDE_EN.md
    └── .gitignore

---

## 4. Model Checkpoints

The repository contains five trained model checkpoints.

| Model | Version | Input Channels | Classes |
|---|---|---:|---:|
| ResNet50 RGB | V1 | 3 | 10 |
| EfficientNet-B0 RGB | V1 | 3 | 10 |
| ResNet50 Multispectral | V1 | 13 | 10 |
| ResNet50 RGB | V2 | 3 | 11 |
| EfficientNet-B0 RGB | V2 | 3 | 11 |

Checkpoint locations:

- `Web_App/checkpoints/best_resnet50_eurosat.pth`
- `Web_App/checkpoints/best_efficientnet_b0_eurosat_two_blocks.pth`
- `Web_App/checkpoints/best_resnet50_eurosat_multispectral.pth`
- `Web_App/checkpoints/v2/resnet50_11class_rgb/best.pth`
- `Web_App/checkpoints/v2/efficientnet_b0_11class_rgb/best.pth`

The original V1 models are retained for reproducibility.

The final RGB application workflows use the extended V2 models, while multispectral classification uses the original 13-band V1 model.

Model metadata and integrity information are recorded in:

- `Web_App/deployment_manifest.json`
- `Web_App/checkpoints/v2/v2_export_manifest.json`

The five checkpoint paths were confirmed as tracked by Git on December 7, 2026.

---

## 5. Local Installation

These instructions apply when setting up the project on a new computer. An existing working environment does not need to be recreated.

### Step 1 — Clone the repository

    git clone https://github.com/nhahub/NHA-5-305.git
    cd NHA-5-305

### Step 2 — Create a Python environment

Windows PowerShell:

    py -3.11 -m venv .venv

### Step 3 — Install dependencies

    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r Web_App\requirements.txt

### Step 4 — Launch the application

    .\.venv\Scripts\python.exe -m streamlit run Web_App\app.py

Open the local URL displayed in the terminal:

    http://localhost:8501

The trained checkpoints are loaded directly during inference.

---

## 6. Application Workflows

### 6.1 Single Image Classification

1. Open the Classify an Image interface.
2. Upload a supported RGB image or compatible 13-band TIFF.
3. Allow the system to detect the input type and route it to a compatible model.
4. Run classification.
5. Review the predicted land-cover class and Top-3 scores.

Manual neural-network selection is not required in the normal single-image workflow.

### 6.2 Multispectral Classification

1. Upload a compatible 13-band Sentinel-2 or EuroSAT GeoTIFF.
2. Confirm spectral band ordering and pixel scale when required.
3. Run classification.
4. Review the predicted class.

The multispectral model supports the original ten EuroSAT categories.

Images with incompatible channel counts must not be treated as valid 13-band inputs.

### 6.3 Location Classification

1. Open Classify a Location.
2. Enter geographic coordinates or a supported Google Maps pin.
3. Retrieve recent Sentinel-2 RGB imagery.
4. Run land-cover classification.
5. Review the retrieved image and prediction.

Location classification depends on imagery availability and online retrieval services.

### 6.4 Batch Classification

1. Open the batch classification interface.
2. Upload multiple compatible RGB images or a ZIP archive.
3. Run batch inference.
4. Review the classification results and summary analytics.
5. Export available results to CSV.

### 6.5 Smart Review

The multi-model comparison workflow evaluates the same RGB images using both V2 RGB models.

The system identifies:

- Model agreement.
- Model disagreement.
- Partial model failure.
- Complete model failure.
- Optional score-based review conditions.

Disagreements and failures are flagged for human review.

Model agreement does not establish prediction correctness.

---

## 7. Streamlit Community Cloud Deployment

The application is already published. The following instructions support future maintenance or redeployment.

1. Open https://share.streamlit.io/
2. Sign in using an authorized GitHub account.
3. Select the application repository.
4. Configure the application using the settings below.
5. Deploy the application and inspect the build logs.
6. Verify application startup and supported classification workflows.

| Deployment Setting | Value |
|---|---|
| Repository | nhahub/NHA-5-305 |
| Branch | main |
| Main File Path | Web_App/app.py |
| Recommended Python | 3.11 |
| Requirements File | Web_App/requirements.txt |
| Configuration | .streamlit/config.toml |
| Inference Device | CPU |

The deployment environment must have access to the repository and required checkpoint files.

No Docker container, separate backend server, or continuously running personal computer is required.

---

## 8. Model Storage and Resource Management

The project uses saved PyTorch checkpoint files stored within the Git repository.

The application uses CPU inference and loads selected models as required to reduce unnecessary memory consumption.

The multi-model comparison workflow runs models sequentially to reduce peak memory requirements.

Do not:

- Replace checkpoints with files from unrelated training runs.
- Mix checkpoints with incompatible manifests.
- Bypass checkpoint integrity validation.
- Commit private credentials or API keys.
- Upload unnecessary datasets or virtual environments.
- Rewrite the existing Git history using force-push.

Streamlit Community Cloud resource limits and application availability depend on the hosting environment.

---

## 9. Testing and Verification

Run the following commands in a compatible Python environment.

### Automated tests

    python -m unittest discover -s Web_App/tests -v

### Checkpoint verification

    python Web_App/verify_package.py

### Check tracked model files

    git ls-files "*.pth"

### Check Git status

    git status

The verification script's checkpoint scope must be reviewed before interpreting its results as validation of all five models.

### Recorded Verification Status

| Verification Area | Status |
|---|---|
| Five checkpoint files tracked in Git | Confirmed |
| Historical V1 checkpoint verification | Passed |
| Historical V1 automated tests | Six passed |
| Latest Smart Review tests | 11/11 passed |
| Final application workflows | Team-confirmed |
| Public deployment | Published |
| Complete final automated test rerun | Blocked by local dependencies |
| Final five-checkpoint integrity rerun | Not independently reverified |

The December 7, 2026 local test attempt encountered missing torch and rasterio dependencies under Python 3.14.

These import errors prevented four test modules from executing. They do not establish application logic defects.

See [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) for detailed results and verification limitations.

---

## 10. Troubleshooting

| Issue | Recommended Action |
|---|---|
| Python dependency errors | Use Python 3.11 and install the supplied requirements. |
| Missing torch or rasterio | Install dependencies in the intended Python environment. |
| Missing checkpoint | Check the checkpoint directory and Git-tracked paths. |
| Checkpoint integrity mismatch | Restore the matching checkpoint and manifest. |
| Unsupported image format | Upload a supported RGB image or compatible TIFF. |
| Invalid TIFF channel count | Use compatible imagery with exactly 13 spectral bands. |
| Location imagery unavailable | Check coordinates, internet access and imagery availability. |
| Cloud memory limitations | Inspect runtime logs and model-loading behavior. |
| Application startup failure | Check the entrypoint, dependencies and Streamlit configuration. |
| GitHub permission error | Confirm repository access and authorization. |

---

## 11. Final Handover Checklist

- [x] Source code available in the team repository.
- [x] Original V1 and RGB V2 notebooks included.
- [x] Five trained checkpoint paths tracked by Git.
- [x] Public Streamlit application published.
- [x] Automatic model routing implemented.
- [x] Final application features tested according to the team.
- [x] Final presentation prepared.
- [x] Project infographic prepared.
- [x] Project proposal prepared.
- [x] Project documentation prepared.
- [ ] Complete final automated test suite reverified in a compatible environment.
- [ ] Final five-checkpoint integrity rerun independently verified.
- [ ] Cloud performance and response times independently measured.

---

## 12. Known Limitations

- RGB V2 supports 11 classes, while multispectral V1 supports 10 classes.
- Benchmark results do not guarantee accuracy on independent Egyptian imagery.
- Prediction scores are not calibrated probabilities.
- The application performs satellite-patch classification, not pixel-level segmentation.
- Location imagery availability depends on external services.
- Application uptime and cloud performance are not guaranteed.
- The original training datasets are not required for deployed inference.

---

## 13. Supporting Documentation

- [Project README](README.md)
- [Project Documentation](docs/documentation/Project_Documentation.pdf)
- [Verification Report](VERIFICATION_REPORT.md)
- [Project Proposal](docs/proposal/Project_Proposal.pdf)
- [Final Presentation](docs/presentation/Final_Presentation.pptx)
- [Project Infographic](docs/infographic/Project_Infographic.png)
- [Web Application Guide](Web_App/README.md)
- [Batch Classification Guide](Web_App/BATCH_CLASSIFICATION_GUIDE.md)

### Official Technical References

- Streamlit Documentation: https://docs.streamlit.io/
- PyTorch Documentation: https://pytorch.org/docs/
- GitHub Documentation: https://docs.github.com/
- EuroSAT Dataset: https://github.com/phelber/EuroSAT

---

**Final Note:** This guide documents the final Land Intelligence V2
application and its deployment configuration. Historical verification,
team-confirmed testing and outstanding independent verification tasks
are reported separately.