"""Inspect a single satellite upload before selecting an inference model."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from inference import BAND_ORDER, multispectral_band_indices

RGB_MAX_BYTES = 10 * 1024 * 1024
TIFF_MAX_BYTES = 25 * 1024 * 1024
RGB_MAX_PIXELS = 16_000_000
MS_MAX_PIXELS = 1_048_576
VISUAL_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
TIFF_HEADERS = (b"II\x2a\x00", b"MM\x00\x2a", b"II\x2b\x00", b"MM\x00\x2b")


@dataclass(frozen=True)
class SatelliteUpload:
    format_name: str
    width: int
    height: int
    rgb_image: Image.Image | None = None
    needs_band_order_confirmation: bool = False


def inspect_satellite_upload(content: bytes) -> SatelliteUpload:
    """Identify supported formats from file bytes, regardless of the filename."""
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > TIFF_MAX_BYTES:
        raise ValueError("The uploaded file exceeds the 25 MiB limit.")
    if content.startswith(TIFF_HEADERS):
        return inspect_tiff(content)
    if len(content) > RGB_MAX_BYTES:
        raise ValueError("JPG, PNG, WebP, and BMP images must be 10 MiB or smaller.")
    try:
        with Image.open(BytesIO(content), formats=list(VISUAL_FORMATS)) as source:
            if source.width * source.height > RGB_MAX_PIXELS:
                raise ValueError("The image exceeds 16 million pixels. Crop it to a satellite patch.")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Upload a single still image.")
            if source.mode in {"I", "F"} or source.mode.startswith("I;16"):
                raise ValueError("Export the image as a standard 8-bit visual image before uploading.")
            return SatelliteUpload(source.format, source.width, source.height, source.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise ValueError("The image is too large. Crop it to a satellite patch.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Upload a readable JPG, PNG, WebP, BMP, or supported TIFF image.") from exc


def inspect_tiff(content: bytes) -> SatelliteUpload:
    import numpy as np
    from rasterio.enums import ColorInterp
    from rasterio.errors import RasterioError
    from rasterio.io import MemoryFile

    try:
        with MemoryFile(content) as file, file.open() as raster:
            width, height = raster.width, raster.height
            if raster.count == len(BAND_ORDER):
                if width * height > MS_MAX_PIXELS:
                    raise ValueError("The 13-band TIFF exceeds 1,048,576 pixels. Crop it to a satellite patch.")
                band_indices = multispectral_band_indices(raster.descriptions, BAND_ORDER)
                return SatelliteUpload(
                    "TIFF", width, height, needs_band_order_confirmation=band_indices is None,
                )

            color_channels = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            colors = raster.colorinterp
            if raster.count not in (3, 4) or not all(colors.count(channel) == 1 for channel in color_channels):
                raise ValueError(
                    f"Unsupported TIFF with {raster.count} bands. Upload an 8-bit RGB TIFF or a compatible "
                    "13-band Sentinel-2 TIFF."
                )
            if raster.count == 4 and ColorInterp.alpha not in colors:
                raise ValueError("A four-band TIFF must have three RGB channels and one alpha channel.")
            indexes = [colors.index(channel) + 1 for channel in color_channels]
            if any(raster.dtypes[index - 1] != "uint8" for index in indexes):
                raise ValueError("The TIFF color channels must be unsigned 8-bit RGB.")
            if width * height > RGB_MAX_PIXELS:
                raise ValueError("The TIFF exceeds 16 million pixels. Crop it to a satellite patch.")
            rgb = Image.fromarray(np.moveaxis(raster.read(indexes), 0, -1))
            return SatelliteUpload("TIFF", width, height, rgb)
    except RasterioError as exc:
        raise ValueError("The uploaded TIFF could not be read.") from exc
