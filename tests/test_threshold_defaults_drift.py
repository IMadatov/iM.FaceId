from pathlib import Path
import re
from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
TS_FILE = ROOT / "web" / "src" / "app" / "api" / "threshold-defaults.ts"
LIVENESS_COMPONENT = ROOT / "web" / "src" / "app" / "panels" / "liveness" / "liveness.component.ts"
CAMERA_SERVICE = ROOT / "web" / "src" / "app" / "camera" / "camera.service.ts"

# Mapping from UI field name to Settings attribute
FIELD_MAPPING = {
    "blur_min_variance": "face_blur_min_variance",
    "brightness_min": "face_brightness_min",
    "brightness_max": "face_brightness_max",
    "min_side_px": "face_min_side_px",
    "liveness_threshold": "liveness_threshold",
    "match_threshold": "face_match_threshold",
    "liveness_min_distance": "liveness_min_distance",
    "liveness_min_planarity": "liveness_min_planarity",
    "liveness_min_view_change": "liveness_min_view_change",
    "center_tolerance": "challenge_center_tolerance",
    "fill_ratio_far_min": "challenge_fill_far_min",
    "fill_ratio_far_max": "challenge_fill_far_max",
    "fill_ratio_near_min": "challenge_fill_near_min",
    "fill_ratio_near_max": "challenge_fill_near_max",
    "min_scale_growth": "challenge_min_scale_growth",
    "same_subject_max_distance": "challenge_same_subject_max_distance",
    "min_distance": "liveness_min_distance",
}

def test_every_ui_default_matches_settings():
    """UI defaults in TypeScript must match Settings() values."""
    settings = Settings()
    ts_text = TS_FILE.read_text(encoding="utf-8")

    # Extract all number values from SHIPPED_DEFAULTS object
    shipped_defaults = {}
    # Match pattern: field_name: 123.456,
    for match in re.finditer(r'(\w+):\s*([\d.]+)', ts_text):
        field_name = match.group(1)
        value_str = match.group(2)
        if field_name in FIELD_MAPPING:
            shipped_defaults[field_name] = float(value_str)

    # Assert each value matches Settings
    for ui_field, settings_attr in FIELD_MAPPING.items():
        assert ui_field in shipped_defaults, f"UI field {ui_field} not in SHIPPED_DEFAULTS"
        expected = getattr(settings, settings_attr)
        actual = shipped_defaults[ui_field]
        assert actual == expected, (
            f"{ui_field} mismatch: TypeScript has {actual}, "
            f"Settings.{settings_attr} has {expected}"
        )

def test_server_limits_match_settings():
    """SERVER_LIMITS in TypeScript must match Settings limits."""
    settings = Settings()
    ts_text = TS_FILE.read_text(encoding="utf-8")

    # Extract maxFrames and maxImageSide
    max_frames_match = re.search(r'maxFrames:\s*(\d+)', ts_text)
    max_side_match = re.search(r'maxImageSide:\s*(\d+)', ts_text)

    assert max_frames_match, "maxFrames not found in threshold-defaults.ts"
    assert max_side_match, "maxImageSide not found in threshold-defaults.ts"

    assert int(max_frames_match.group(1)) == settings.liveness_max_frames
    assert int(max_side_match.group(1)) == settings.max_image_side

def test_ui_constants_match_server_limits():
    """MAX_FRAMES and MAX_CAPTURE_SIDE in component files must match Settings."""
    settings = Settings()
    ts_text = TS_FILE.read_text(encoding="utf-8")

    # Get the SERVER_LIMITS from the TS file
    max_frames_match = re.search(r'maxFrames:\s*(\d+)', ts_text)
    max_side_match = re.search(r'maxImageSide:\s*(\d+)', ts_text)

    expected_frames = int(max_frames_match.group(1)) if max_frames_match else None
    expected_side = int(max_side_match.group(1)) if max_side_match else None

    # Check MAX_FRAMES in liveness component
    liveness_text = LIVENESS_COMPONENT.read_text(encoding="utf-8")
    max_frames_component = re.search(r'MAX_FRAMES\s*=\s*(\d+)', liveness_text)
    assert max_frames_component, "MAX_FRAMES not found in liveness.component.ts"
    assert int(max_frames_component.group(1)) == expected_frames

    # Check MAX_CAPTURE_SIDE in camera service
    camera_text = CAMERA_SERVICE.read_text(encoding="utf-8")
    max_side_service = re.search(r'MAX_CAPTURE_SIDE\s*=\s*(\d+)', camera_text)
    assert max_side_service, "MAX_CAPTURE_SIDE not found in camera.service.ts"
    assert int(max_side_service.group(1)) == expected_side
