import pytest
from pydantic import ValidationError

from app.config import Settings


def test_multiframe_liveness_defaults():
    s = Settings()
    assert s.liveness_max_frames == 5
    assert s.liveness_min_distance == 0.05


def test_challenge_defaults():
    s = Settings()
    assert s.challenge_center_tolerance == 0.08
    assert s.challenge_fill_far_min == 0.30
    assert s.challenge_fill_far_max == 0.45
    assert s.challenge_fill_near_min == 0.60
    assert s.challenge_fill_near_max == 0.85
    assert s.challenge_min_scale_growth == 1.30


def test_same_subject_max_distance_is_derived_from_the_match_threshold():
    assert Settings().challenge_same_subject_max_distance == pytest.approx(0.60)
    tight = Settings(face_match_threshold=0.50)
    assert tight.challenge_same_subject_max_distance == pytest.approx(0.50)


def test_same_subject_max_distance_is_not_a_settable_field():
    # It must not become an independent knob that can drift from matching.
    assert "challenge_same_subject_max_distance" not in Settings.model_fields


def test_default_challenge_bands_are_mutually_satisfiable():
    s = Settings()
    worst_case = s.challenge_fill_near_min / s.challenge_fill_far_max
    assert worst_case >= s.challenge_min_scale_growth


def test_inconsistent_challenge_bands_are_rejected():
    with pytest.raises(ValidationError) as exc:
        Settings(challenge_fill_far_max=0.55, challenge_fill_near_min=0.60,
                 challenge_min_scale_growth=1.30)
    assert "inconsistent challenge bands" in str(exc.value)


def test_zero_far_max_is_rejected_before_dividing():
    with pytest.raises(ValidationError) as exc:
        Settings(challenge_fill_far_max=0.0)
    assert "challenge_fill_far_max must be > 0" in str(exc.value)


def test_distance_floor_above_same_subject_ceiling_is_rejected():
    # face_match_threshold=0.96 -> ceiling 0.04, below the 0.05 default floor.
    with pytest.raises(ValidationError) as exc:
        Settings(face_match_threshold=0.96)
    assert "inconsistent challenge distance band" in str(exc.value)


def test_log_level_defaults_to_info():
    # The challenge tuning line in docs/LIVENESS_API.md is logged at INFO;
    # a WARNING default would silence the documented workflow.
    assert Settings().log_level == "INFO"


def test_unknown_log_level_is_rejected():
    with pytest.raises(ValidationError) as exc:
        Settings(log_level="VERBOSE")
    assert "LOG_LEVEL" in str(exc.value)


def test_log_level_is_accepted_case_insensitively():
    assert Settings(log_level="debug").log_level == "debug"
