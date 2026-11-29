"""Resolve map coordinates and read a bounded, quality-screened Sentinel-2 RGB patch."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite
import re
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import requests

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from numpy import bool_, uint8


SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-l2a"
PIXEL_SIZE_M = 10
TILE_PIXELS = 64
TILE_METERS = TILE_PIXELS * PIXEL_SIZE_M
AREA_WIDTHS_M = (640, 1280, 1920, 2560)
SHORT_HOSTS = {"maps.app.goo.gl", "goo.gl"}
MAP_HOSTS = {"google.com", "www.google.com", "maps.google.com", "google.com.eg", "www.google.com.eg", "maps.google.com.eg"}
COG_HOSTS = {"sentinel-cogs.s3.us-west-2.amazonaws.com", "sentinel-cogs.s3.amazonaws.com"}
NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
COORDS = rf"({NUMBER})\s*,\s*({NUMBER})"


@dataclass(frozen=True)
class Location:
    lat: float
    lon: float
    source: str


@dataclass(frozen=True)
class SatellitePatch:
    rgb: NDArray[uint8]
    clear: NDArray[bool_]
    scene_id: str
    captured: str


def validated_location(lat, lon, source):
    lat, lon = float(lat), float(lon)
    if not (isfinite(lat) and isfinite(lon) and -80 <= lat <= 84 and -180 <= lon <= 180):
        raise ValueError("Use latitude between −80 and 84 and longitude between −180 and 180.")
    return Location(lat, lon, source)


def validate_url(url, hosts):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in hosts
            or parsed.username is not None or parsed.password is not None or parsed.port not in (None, 443)):
        raise ValueError("Use coordinates or a supported HTTPS Google Maps link.")
    return parsed


def parse_location(value):
    value = value.strip()
    if not value or len(value) > 4096 or any(ord(char) < 32 for char in value):
        raise ValueError("Enter a latitude, longitude pair or paste a Google Maps link.")
    direct = re.fullmatch(COORDS, value)
    if direct:
        return validated_location(*direct.groups(), "Coordinates")

    for _ in range(5):
        parsed = validate_url(value, MAP_HOSTS | SHORT_HOSTS)
        if parsed.hostname in MAP_HOSTS:
            break
        if parsed.hostname == "goo.gl" and not parsed.path.startswith("/maps/"):
            raise ValueError("Paste a Google Maps sharing link.")
        try:
            with requests.get(value, allow_redirects=False, stream=True, timeout=(4, 6)) as response:
                target = response.headers.get("Location")
                if not response.is_redirect or not target:
                    raise ValueError("Open the short link in Maps and copy the latitude and longitude.")
                value = urljoin(value, target)
        except requests.RequestException as exc:
            raise ValueError("Could not open the short Maps link. Paste the coordinates directly.") from exc
    else:
        raise ValueError("The Maps link had too many redirects. Paste the coordinates directly.")

    if parsed.hostname not in {"maps.google.com", "maps.google.com.eg"} and not parsed.path.startswith("/maps"):
        raise ValueError("Paste a Google Maps link or the coordinates directly.")
    path = unquote(parsed.path)
    if path.startswith("/maps/dir"):
        raise ValueError("Paste a location pin or coordinates instead of a directions link.")
    query = parse_qs(parsed.query)
    for key in ("query", "q", "ll", "center"):
        pair = re.fullmatch(COORDS, query.get(key, [""])[0].strip())
        if pair:
            source = "Google Maps center" if key in {"ll", "center"} else "Google Maps pin"
            return validated_location(*pair.groups(), source)
    pin = re.search(rf"!3d({NUMBER})!4d({NUMBER})(?=!|$)", path)
    if pin:
        return validated_location(*pin.groups(), "Google Maps pin")
    center = re.search(rf"/@{COORDS}(?=,|/|$)", path)
    if center:
        return validated_location(*center.groups(), "Google Maps center")
    raise ValueError("This link does not contain coordinates. Right-click the location in Maps and copy its coordinates.")


def crop_grid(location, width_m):
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import transform, transform_bounds

    if width_m not in AREA_WIDTHS_M:
        raise ValueError("Choose a supported area width.")
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={location.lat} +lon_0={location.lon} +datum=WGS84 +units=m +no_defs"
    )
    half = width_m / 2
    box = transform_bounds(crs, "EPSG:4326", -half, -half, half, half, densify_pts=9)
    boundary_lon, _ = transform(crs, "EPSG:4326", [-half, half], [0, 0])
    if box[0] >= box[2] or abs(boundary_lon[1] - boundary_lon[0]) > 180:
        raise ValueError("Choose an area that does not cross the 180° meridian.")
    return crs, from_origin(-half, half, PIXEL_SIZE_M, PIXEL_SIZE_M), width_m // PIXEL_SIZE_M, box


def find_scenes(bbox, today):
    start = today - timedelta(days=120)
    params = {
        "collections": COLLECTION,
        "bbox": ",".join(f"{value:.9f}" for value in bbox),
        "datetime": f"{start}T00:00:00Z/{today}T23:59:59Z",
        "sortby": "-properties.datetime",
        "limit": 36,
    }
    try:
        with requests.get(SEARCH_URL, params=params, allow_redirects=False, timeout=(5, 14)) as response:
            if response.status_code != 200:
                response.raise_for_status()
                raise ValueError("Unexpected satellite catalog response.")
            features = response.json()["features"]
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Could not reach the Sentinel-2 catalog. Check the internet connection and try again.") from exc
    return features


def asset_href(assets, name, filename):
    href = assets.get(name, {}).get("href", "")
    parsed = validate_url(href, COG_HOSTS)
    if (not parsed.path.startswith("/sentinel-s2-l2a-cogs/") or not parsed.path.endswith(f"/{filename}")
            or parsed.query or parsed.fragment or ".." in unquote(parsed.path).split("/")):
        raise ValueError("This scene has no supported satellite image asset.")
    return href


def read_crop(rgb_href, scl_href, crs, grid, pixels):
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    options = {"crs": crs, "transform": grid, "width": pixels, "height": pixels}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_CONNECTTIMEOUT="5", GDAL_HTTP_TIMEOUT="9", GDAL_HTTP_MAX_RETRY="0"):
        with rasterio.open(scl_href) as source, WarpedVRT(source, nodata=0, resampling=Resampling.nearest, **options) as raster:
            scl = raster.read(1)
        # Keep surface and unclassified pixels. Exclude invalid data, shadows, and flagged cloud, cirrus or snow.
        clear = np.isin(scl, (4, 5, 6, 7))
        if not any(valid_tiles(clear)):
            return None, clear
        with rasterio.open(rgb_href) as source:
            if source.count < 3 or source.dtypes[:3] != ("uint8",) * 3:
                raise ValueError("Unexpected Sentinel-2 true-color image format.")
            with WarpedVRT(source, resampling=Resampling.bilinear, **options) as raster:
                rgb = raster.read((1, 2, 3), masked=True)
        clear &= ~np.ma.getmaskarray(rgb).any(axis=0)
    return np.moveaxis(rgb.filled(0), 0, -1), clear


def valid_tiles(clear):
    for row in range(0, clear.shape[0], TILE_PIXELS):
        for col in range(0, clear.shape[1], TILE_PIXELS):
            tile = clear[row:row + TILE_PIXELS, col:col + TILE_PIXELS]
            if tile.mean() >= 0.95:
                yield row, col


def fetch_satellite_patch(location, width_m, *, today=None):
    from rasterio.errors import RasterioError

    crs, grid, pixels, bbox = crop_grid(location, width_m)
    today = today or date.today()
    features = find_scenes(bbox, today)
    candidates = []
    for feature in features:
        try:
            assets = feature["assets"]
            rgb = asset_href(assets, "visual", "TCI.tif")
            scl = asset_href(assets, "scl", "SCL.tif")
            properties = feature["properties"]
            scene_id, captured = feature["id"], properties["datetime"]
            if date.fromisoformat(captured[:10]) > today:
                continue
            cloud = properties.get("eo:cloud_cover")
            mostly_cloudy = not isinstance(cloud, (float, int)) or cloud >= 35
            candidates.append((mostly_cloudy, scene_id, captured, rgb, scl))
        except (ValueError, KeyError, TypeError):
            continue
    # Start with recent, relatively clear scenes and still check the exact crop.
    candidates.sort(key=lambda item: item[0])
    best = None
    best_count = 0
    failed = 0
    for _, scene_id, captured, rgb, scl in candidates[:5]:
        try:
            picture, clear = read_crop(rgb, scl, crs, grid, pixels)
        except (OSError, RasterioError, ValueError):
            failed += 1
            continue
        count = sum(1 for _ in valid_tiles(clear)) if picture is not None else 0
        if count > best_count:
            best = SatellitePatch(picture, clear, scene_id, captured)
            best_count = count
            if count == (pixels // TILE_PIXELS) ** 2:
                break
    if best is None:
        if failed and failed == min(5, len(candidates)):
            raise ValueError("The satellite images could not be downloaded. Please try again shortly.")
        raise ValueError("No recent Sentinel-2 patch with enough clear coverage was found for this location. Try a nearby point.")
    return best
