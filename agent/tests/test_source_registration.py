"""Independent transmission checks on synthetic images, with no API client."""

import numpy as np
import pytest
from PIL import Image

from scripts.audit_source_tiles import audit, registration
from streetops.contracts import tiles
from streetops.provider import pixels


def texture():
    return Image.fromarray(
        np.random.default_rng(17).integers(0, 256, (576, 640), dtype=np.uint8)
    ).convert("RGB")


def test_native_registration_distinguishes_missing_texture_from_zero_displacement(tmp_path):
    image = texture()
    file = tmp_path / "sample.png"
    image.save(file)
    result = audit(file)
    assert result["windows"] == result["textured_windows"] == 1
    assert result["exact_peak"] == result["patches"] == 9
    assert result["max_offset_px"] == 0 and result["weakest_peak"] > 0.99
    Image.new("RGB", image.size, "white").save(file)
    blank = audit(file)
    assert blank["patches"] == blank["textured_windows"] == 0
    assert blank["max_offset_px"] is None and blank["weakest_peak"] is None


def test_a_known_translation_is_visible_in_a_reconstructed_request():
    image = texture()
    tile = tiles(*image.size)[0]
    shifted = Image.fromarray(np.roll(np.array(image), 37, axis=0))
    result = registration(image, tile, pixels(shifted, tile), centers=[(300, 220)])
    assert result["patches"] == 1 and result["exact_peak"] == 0
    assert result["max_offset_px"] == 37 and result["weakest_peak"] > 0.99


def test_wrong_coordinates_or_dimensions_are_not_treated_as_a_match():
    image = texture()
    tile = tiles(*image.size)[0]
    with pytest.raises(ValueError, match="caption"):
        registration(image, tile, pixels(image, {**tile, "id": "other"}))
    with pytest.raises(ValueError, match="dimensions"):
        registration(image, tile, pixels(image.resize((320, 288)), tile))
    with pytest.raises(ValueError, match="outside"):
        registration(image, tile, pixels(image, tile), centers=[(32, 32)])
