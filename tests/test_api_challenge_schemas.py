import pytest
from pydantic import ValidationError

from app.api.challenge_schemas import (
    EXPECTED_ORDER,
    ChallengeLivenessRequest,
    ChallengeName,
)


def _body(labels=("fit_oval", "approach"), **over) -> dict:
    body = {
        "steps": [
            {"challenge": label, "image_base64": "aGVsbG8="} for label in labels
        ]
    }
    body.update(over)
    return body


def test_expected_order_is_oval_then_approach():
    assert EXPECTED_ORDER == (ChallengeName.fit_oval, ChallengeName.approach)


def test_valid_body_parses():
    request = ChallengeLivenessRequest.model_validate(_body())
    assert [s.challenge for s in request.steps] == list(EXPECTED_ORDER)
    assert request.center_tolerance is None, "overrides default to None"


# --- Review Focus #1 -------------------------------------------------------
def test_reversed_steps_are_rejected():
    """Right labels, wrong order: must not be silently evaluated backwards."""
    with pytest.raises(ValidationError) as exc:
        ChallengeLivenessRequest.model_validate(_body(("approach", "fit_oval")))
    assert "steps must be exactly ['fit_oval', 'approach'] in that order" in str(exc.value)


# --- Review Focus #2 -------------------------------------------------------
def test_duplicate_labels_are_rejected():
    with pytest.raises(ValidationError) as exc:
        ChallengeLivenessRequest.model_validate(_body(("fit_oval", "fit_oval")))
    assert "steps must be exactly ['fit_oval', 'approach'] in that order" in str(exc.value)


def test_one_step_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(("fit_oval",)))


def test_three_steps_are_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(
            _body(("fit_oval", "approach", "approach"))
        )


def test_unknown_challenge_label_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(("fit_oval", "turn_head")))


def test_unknown_top_level_field_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(session_id="abc"))


def test_unknown_step_field_is_rejected():
    body = _body()
    body["steps"][0]["timestamp"] = 1
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(body)


def test_all_thirteen_overrides_are_accepted():
    request = ChallengeLivenessRequest.model_validate(_body(
        blur_min_variance=1.0,
        brightness_min=2.0,
        brightness_max=3.0,
        min_side_px=4.0,
        liveness_threshold=0.5,
        center_tolerance=0.2,
        fill_ratio_far_min=0.1,
        fill_ratio_far_max=0.9,
        fill_ratio_near_min=0.1,
        fill_ratio_near_max=0.9,
        min_scale_growth=1.1,
        min_distance=0.0,
        same_subject_max_distance=1.5,
    ))
    assert request.same_subject_max_distance == 1.5
    assert request.fill_ratio_far_max == 0.9
