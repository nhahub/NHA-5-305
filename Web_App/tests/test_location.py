from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import rasterio

from location_imagery import SatellitePatch, crop_grid, fetch_satellite_patch, parse_location, read_crop, valid_tiles


class LocationTests(unittest.TestCase):
    def test_coordinates_and_map_pin_take_precedence_over_view_center(self):
        direct = parse_location("29.9792 , 31.1342")
        url = "https://www.google.com/maps/place/Example/@30.0,32.0,14z/data=!3d29.9792!4d31.1342!16sExample"
        pin = parse_location(url)
        self.assertEqual((pin.lat, pin.lon, pin.source), (direct.lat, direct.lon, "Google Maps pin"))
        query = parse_location("https://www.google.com/maps/search/?api=1&query=29.9792%2C31.1342")
        self.assertEqual(pin, query)

    def test_short_link_resolves_only_to_supported_hosts(self):
        response = MagicMock(is_redirect=True)
        response.__enter__.return_value = response
        response.headers = {"Location": "https://www.google.com/maps/@29.9792,31.1342,13z"}
        with patch("location_imagery.requests.get", return_value=response) as get:
            result = parse_location("https://maps.app.goo.gl/example")
            self.assertEqual(result.source, "Google Maps center")
            self.assertFalse(get.call_args.kwargs["allow_redirects"])
            response.headers = {"Location": "http://127.0.0.1/private"}
            with self.assertRaises(ValueError):
                parse_location("https://maps.app.goo.gl/example")
            self.assertEqual(get.call_count, 2)

    def test_grid_and_cloudy_tile_are_checked_at_the_requested_location(self):
        crs, transform, pixels, bounds = crop_grid(parse_location("29.9792,31.1342"), 1280)
        self.assertEqual(pixels, 128)
        self.assertEqual(transform * (64, 64), (0, 0))
        self.assertTrue(bounds[0] < 31.1342 < bounds[2])
        self.assertTrue(bounds[1] < 29.9792 < bounds[3])
        rgb_values = np.full((3, 128, 128), 120, dtype=np.uint8)
        scl_transform = transform * transform.scale(2, 2)
        scl_values = np.full((64, 64), 5, dtype=np.uint8)
        scl_values[:32, 32:] = 9
        with TemporaryDirectory() as folder:
            rgb_path = Path(folder) / "RGB.tif"
            scl_path = Path(folder) / "SCL.tif"
            with rasterio.open(rgb_path, "w", driver="GTiff", width=pixels, height=pixels,
                               count=3, dtype="uint8", crs=crs, transform=transform) as target:
                target.write(rgb_values)
            with rasterio.open(scl_path, "w", driver="GTiff", width=64, height=64,
                               count=1, dtype="uint8", crs=crs, transform=scl_transform) as target:
                target.write(scl_values, 1)
            array, clear = read_crop(str(rgb_path), str(scl_path), crs, transform, pixels)
        self.assertEqual(array.shape, (128, 128, 3))
        self.assertTrue(np.all(array == 120))
        self.assertEqual(list(valid_tiles(clear)), [(0, 0), (64, 0), (64, 64)])

    def test_scene_selection_uses_the_local_crop_coverage(self):
        base = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/example"
        assets = {"visual": {"href": base + "/TCI.tif"}, "scl": {"href": base + "/SCL.tif"}}
        date_string = "2026-11-27T08:00:00Z"
        features = [
            {"id": name, "assets": assets, "properties": {"datetime": date_string, "eo:cloud_cover": 2}}
            for name in ("cloud-over-target", "clear-target")
        ]
        cloudy = np.zeros((64, 64), dtype=bool)
        clear = np.ones((64, 64), dtype=bool)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        with patch("location_imagery.find_scenes", return_value=features), \
                patch("location_imagery.read_crop", side_effect=[(None, cloudy), (rgb, clear)]):
            result = fetch_satellite_patch(parse_location("29.9792,31.1342"), 640, today=date(2026, 11, 28))
        self.assertIsInstance(result, SatellitePatch)
        self.assertEqual(result.scene_id, "clear-target")
