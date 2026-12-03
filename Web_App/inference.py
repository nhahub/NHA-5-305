"""Checkpoint-only EuroSAT inference: no training data, notebook, or network required.

The 13-channel TIFF preprocessing mirrors the executed final training notebook.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    import torch
    from torch import nn

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
MANIFEST_PATH = ROOT / "deployment_manifest.json"

MODEL_RGB_RESNET = "ResNet50 RGB"
MODEL_RGB_EFFICIENT = "EfficientNet-B0 RGB"
MODEL_MS = "ResNet50 Multispectral"
EXPECTED_MODELS = (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT, MODEL_MS)
RGB_V2_ARCHITECTURES = {MODEL_RGB_RESNET: "resnet50", MODEL_RGB_EFFICIENT: "efficientnet_b0"}
BAND_ORDER = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08",
    "B09", "B10", "B11", "B12", "B8A",
)

@lru_cache(maxsize=1)
def get_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest.get("models"), dict):
        raise ValueError("deployment_manifest.json is missing its models section")
    if set(manifest["models"]) != set(EXPECTED_MODELS):
        raise ValueError("The manifest must contain exactly the three trained EuroSAT models")
    release_dir = CHECKPOINT_DIR / "v2"
    export_path = release_dir / "v2_export_manifest.json"
    if not export_path.is_file():
        return manifest
    return apply_rgb_v2_release(manifest, release_dir, export_path)


def apply_rgb_v2_release(manifest: dict[str, Any], release_dir: Path, export_path: Path) -> dict[str, Any]:
    export = json.loads(export_path.read_text(encoding="utf-8"))
    rows = export.get("models", [])
    expected = set(RGB_V2_ARCHITECTURES.values())
    if export.get("format_version") != 3 or len(rows) != len(expected):
        raise ValueError("Expected an RGB V2 export manifest with two models")
    records = {row["architecture"]: row for row in rows}
    if set(records) != expected:
        raise ValueError("RGB V2 export must contain ResNet50 and EfficientNet-B0")
    fingerprints = {row.get("dataset_fingerprint") for row in rows}
    if len(fingerprints) != 1 or not re.fullmatch(r"[0-9a-f]{64}", str(next(iter(fingerprints)))):
        raise ValueError("RGB V2 weights must come from the same dataset export")

    summary = json.loads((release_dir / "rgb_test_summary.json").read_text(encoding="utf-8"))
    if set(summary) != expected:
        raise ValueError("The test summary must cover both exported RGB models")
    classes = [*manifest["classes"], "DesertBareLand"]
    metrics = [row for row in manifest.get("metrics", []) if row["Model"] == MODEL_MS]
    for label, architecture in RGB_V2_ARCHITECTURES.items():
        record = records[architecture]
        model_folder = f"{architecture}_11class_rgb"
        if (
            record.get("name") != model_folder
            or record.get("filename") != "best.pth"
            or record.get("task") != "classification"
            or record.get("input_channels") != 3
            or record.get("num_classes") != len(classes)
            or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256")))
        ):
            raise ValueError(f"Invalid RGB V2 export entry for {label}")
        if not (release_dir / model_folder / "best.pth").is_file():
            raise FileNotFoundError(f"RGB V2 checkpoint missing: {model_folder}/best.pth")

        evaluation = summary[architecture]
        test_images = int(evaluation["classification_report"]["macro avg"]["support"])
        accuracy, macro_f1 = (float(evaluation[key]) for key in ("test_accuracy", "macro_f1"))
        if test_images < 1 or not (0 <= accuracy <= 1 and 0 <= macro_f1 <= 1):
            raise ValueError(f"Invalid RGB V2 evaluation metrics for {label}")
        manifest["models"][label] = {
            **record, "class_names": classes, "image_size": 224, "release": "rgb_v2",
        }
        metrics.append({
            "Model": label, "Test images": test_images,
            "Test accuracy": accuracy, "Macro F1": macro_f1,
        })

    return {**manifest, "classes": classes, "metrics": metrics, "rgb_release": "V2"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_info(model_label: str) -> dict[str, Any]:
    if model_label not in EXPECTED_MODELS:
        raise ValueError(f"Unknown model selection: {model_label}")
    return get_manifest()["models"][model_label]


def checkpoint_path(model_label: str) -> Path:
    details = model_info(model_label)
    filename = details.get("filename")
    if not isinstance(filename, str) or filename != Path(filename).name:
        raise ValueError("Invalid checkpoint filename in manifest")
    if details.get("release") == "rgb_v2":
        return CHECKPOINT_DIR / "v2" / details["name"] / filename
    return CHECKPOINT_DIR / filename


def validate_checkpoint_file(model_label: str) -> Path:
    details = model_info(model_label)
    path = checkpoint_path(model_label)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path.name}")
    if sha256_file(path).lower() != str(details["sha256"]).lower():
        raise ValueError(f"Checkpoint integrity check failed: {path.name} (SHA256 mismatch)")
    return path


def build_model(architecture: str, input_channels: int, num_classes: int) -> nn.Module:
    from torch import nn
    from torchvision import models

    if architecture == "resnet50" and input_channels == 3:
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "efficientnet_b0" and input_channels == 3:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif architecture == "resnet50_multispectral" and input_channels == 13:
        model = models.resnet50(weights=None)
        old_stem = model.conv1
        model.conv1 = nn.Conv2d(
            13, old_stem.out_channels, kernel_size=old_stem.kernel_size,
            stride=old_stem.stride, padding=old_stem.padding, bias=False,
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported checkpoint architecture/channels: {architecture}/{input_channels}")
    return model


@lru_cache(maxsize=1)
def load_model(model_label: str) -> tuple[nn.Module, dict[str, Any]]:
    """Verify SHA256 and lazily load one CPU model at a time (low-memory hosting)."""
    path = validate_checkpoint_file(model_label)
    import torch

    # Keep home-page rendering independent of PyTorch startup.
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    info = model_info(model_label)
    for key in ("architecture", "input_channels", "image_size", "class_names", "model_state_dict"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint {path.name} missing {key}")
    for key in ("architecture", "input_channels", "image_size"):
        if checkpoint[key] != info[key]:
            raise ValueError(f"Manifest/checkpoint mismatch in {key}")
    if list(checkpoint["class_names"]) != list(info["class_names"]):
        raise ValueError("Class label order differs from verified training run")
    if info.get("release") == "rgb_v2":
        for key in ("format_version", "task", "num_classes", "dataset_fingerprint"):
            expected = 3 if key == "format_version" else info[key]
            if checkpoint.get(key) != expected:
                raise ValueError(f"RGB V2 checkpoint mismatch in {key}")
    elif len(checkpoint["class_names"]) != 10:
        raise ValueError("Expected ten EuroSAT classes for this checkpoint")
    if int(checkpoint["input_channels"]) == 13:
        if list(checkpoint.get("band_order", [])) != list(BAND_ORDER):
            raise ValueError("The multispectral band order differs from the training contract")
        if not all(len(checkpoint.get(key, [])) == 13 for key in ("normalization_mean", "normalization_std")):
            raise ValueError("Multispectral checkpoint missing 13-channel normalization")
    else:
        if not all(len(checkpoint.get(key, [])) == 3 for key in ("imagenet_mean", "imagenet_std")):
            raise ValueError("RGB checkpoint missing ImageNet normalization")

    model = build_model(
        str(checkpoint["architecture"]), int(checkpoint["input_channels"]),
        len(checkpoint["class_names"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    # The model now owns the weights. Drop duplicated tensors from the saved payload
    # to reduce RAM usage on Streamlit Community Cloud.
    del checkpoint["model_state_dict"]
    model.eval()
    return model, checkpoint


def preprocess_rgb(image: Image.Image, checkpoint: dict[str, Any]) -> torch.Tensor:
    if image is None:
        raise ValueError("Upload an RGB satellite image first")
    if not isinstance(image, Image.Image):
        raise TypeError("RGB input must be a Pillow image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("Image is empty")
    if image.width * image.height > 16_000_000:
        raise ValueError("Image is too large; please use a satellite patch")
    if int(checkpoint["input_channels"]) != 3:
        raise ValueError("Selected model needs a 13-band TIFF, not an RGB image")
    from torchvision import transforms

    # Exact eval preprocessing from final notebook (including PIL Resize interpolation).
    pipeline = transforms.Compose([
        transforms.Resize((int(checkpoint["image_size"]), int(checkpoint["image_size"]))),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=list(checkpoint["imagenet_mean"]),
            std=list(checkpoint["imagenet_std"]),
        ),
    ])
    return pipeline(image.convert("RGB")).unsqueeze(0)


def _parse_band_name(description: str | None) -> str | None:
    if not description:
        return None
    match = re.search(r"(?<![A-Z0-9])B(8A|1[0-2]|0?[1-9])(?![A-Z0-9])", description.upper())
    if match is None:
        return None
    band = match.group(1)
    return "B8A" if band == "8A" else f"B{int(band):02d}"


def multispectral_band_indices(
    descriptions: Sequence[str | None], expected_order: Sequence[str],
) -> list[int] | None:
    """Validate labeled bands and return the indices in the model's expected order."""
    bands = [_parse_band_name(description) for description in descriptions]
    if not any(bands):
        return None
    if not all(bands):
        raise ValueError("TIFF has incomplete band names; band order cannot be verified")
    if len(bands) != len(expected_order) or set(bands) != set(expected_order):
        raise ValueError("TIFF band names do not match the 13 EuroSAT bands")
    return [bands.index(name) for name in expected_order]


def preprocess_ms(tiff_path: str | Path, checkpoint: dict[str, Any], *,
                  confirm_unlabeled_band_order: bool = False) -> torch.Tensor:
    """Mirror final notebook: re-order named bands, handle nodata, normalize, bilinear upsample."""
    if int(checkpoint["input_channels"]) != 13:
        raise ValueError("Selected model needs an RGB image, not a multispectral TIFF")
    file_path = Path(tiff_path) if tiff_path else None
    if file_path is None or not file_path.is_file():
        raise ValueError("Upload a 13-band TIFF file first")
    if file_path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Expected a .tif or .tiff file")
    if file_path.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("TIFF is too large; upload a small satellite patch")

    import numpy as np
    import rasterio
    import torch
    from torch.nn import functional as F

    with rasterio.open(file_path) as src:
        if src.count != 13:
            raise ValueError(f"Expected exactly 13 spectral bands; received {src.count}")
        if src.width * src.height > 1_048_576:
            raise ValueError("TIFF exceeds 1024×1024 pixels; crop it to a satellite patch")
        data = src.read(out_dtype="float32")
        masks = src.read_masks()
        nodata_values = list(src.nodatavals)
        descriptions = list(src.descriptions)

    reorder = multispectral_band_indices(descriptions, checkpoint["band_order"])
    if reorder is not None:
        data, masks = data[reorder], masks[reorder]
        nodata_values = [nodata_values[idx] for idx in reorder]
    elif not confirm_unlabeled_band_order:
        raise ValueError(
            "This TIFF has no band names. Confirm that its band order is B01–B12, B8A "
            "and its values use the same Sentinel-2 scale as the EuroSAT training data."
        )

    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)[:, None, None]
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid multispectral normalization parameters")
    valid = np.isfinite(data) & (masks > 0)
    for i, nodata in enumerate(nodata_values):
        if nodata is not None and np.isfinite(nodata):
            valid[i] &= data[i] != nodata
    # Mirror the source notebook's special handling for all-zero pixels.
    valid &= ~np.all(data == 0, axis=0)[None, :, :]
    clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    clean[~valid] = np.broadcast_to(mean, clean.shape)[~valid]
    normalized = (clean - mean) / std
    normalized[~valid] = 0.0
    tensor = torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32)).unsqueeze(0)
    return F.interpolate(
        tensor, size=(int(checkpoint["image_size"]), int(checkpoint["image_size"])),
        mode="bilinear", align_corners=False,
    )


def predict_tensors(model: nn.Module, checkpoint: dict[str, Any], tensors: torch.Tensor) -> list[dict[str, Any]]:
    """Run a real tensor batch using the same checkpoint and score contract as single-image inference."""
    import torch

    channels = int(checkpoint["input_channels"])
    size = int(checkpoint["image_size"])
    if tensors.ndim != 4 or tensors.shape[0] < 1 or tuple(tensors.shape[1:]) != (channels, size, size):
        raise ValueError(f"Expected tensor batch shape (N, {channels}, {size}, {size}), N >= 1")
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensors), dim=1).cpu()
    names = checkpoint["class_names"]
    if tuple(probabilities.shape) != (tensors.shape[0], len(names)):
        raise ValueError("Model returned unexpected output shape")
    results = []
    for probabilities_one in probabilities:
        if not torch.isfinite(probabilities_one).all():
            raise ValueError("Model returned a non-finite prediction")
        scores, indexes = torch.topk(probabilities_one, k=3)
        top3 = [
            {"class_name": names[int(i)], "score": float(score)}
            for score, i in zip(scores.tolist(), indexes.tolist())
        ]
        results.append({
            "prediction": top3[0]["class_name"],
            "model_score": top3[0]["score"],
            "top3": top3,
        })
    return results


def predict_tensor(model: nn.Module, checkpoint: dict[str, Any], tensor: torch.Tensor) -> dict[str, Any]:
    """Keep the single-image API and its strict (1, C, H, W) input contract."""
    channels = int(checkpoint["input_channels"])
    size = int(checkpoint["image_size"])
    if tensor.ndim != 4 or tuple(tensor.shape) != (1, channels, size, size):
        raise ValueError(f"Expected tensor shape (1, {channels}, {size}, {size})")
    return predict_tensors(model, checkpoint, tensor)[0]


def predict_rgb(image: Image.Image, model_label: str) -> dict[str, Any]:
    if model_label not in (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT):
        raise ValueError("Select an RGB model")
    model, checkpoint = load_model(model_label)
    return predict_tensor(model, checkpoint, preprocess_rgb(image, checkpoint))


def predict_ms(tiff_path: str | Path, *, confirm_unlabeled_band_order: bool = False) -> dict[str, Any]:
    model, checkpoint = load_model(MODEL_MS)
    return predict_tensor(
        model, checkpoint,
        preprocess_ms(tiff_path, checkpoint,
                      confirm_unlabeled_band_order=confirm_unlabeled_band_order),
    )


def verify_all_checkpoints() -> dict[str, str]:
    """Check verified model weights and metadata; does not re-train."""
    report = {}
    for name in EXPECTED_MODELS:
        model, ckpt = load_model(name)
        report[name] = (
            f"OK: {ckpt['architecture']}, {ckpt['input_channels']} channels, "
            f"{len(ckpt['class_names'])} classes, {sum(p.numel() for p in model.parameters()):,} parameters"
        )
    return report
