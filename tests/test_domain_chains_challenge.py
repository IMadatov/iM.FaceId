import pytest

from app.application.params import (
    ChallengeParams,
    ChallengeRequest,
    ChallengeStepRequest,
    GateParams,
    ImageLimits,
)
from app.domain.checks.chains import (
    build_approach_chain,
    build_cross_step_chain,
    build_fit_oval_chain,
)


def _params(**over) -> ChallengeParams:
    base = dict(
        gate=GateParams(
            blur_min_variance=50.0,
            brightness_min=40.0,
            brightness_max=220.0,
            min_side_px=80.0,
            liveness_threshold=0.5,
        ),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08,
        fill_far_min=0.30,
        fill_far_max=0.45,
        fill_near_min=0.60,
        fill_near_max=0.85,
        min_scale_growth=1.30,
        min_distance=0.05,
        same_subject_max_distance=0.60,
    )
    base.update(over)
    return ChallengeParams(**base)


def test_fit_oval_chain_order():
    assert [c.name for c in build_fit_oval_chain(_params())] == [
        "min_side", "face_crop", "blur", "brightness_min", "brightness_max",
        "centered", "fill_ratio", "liveness_ready", "liveness_score",
    ]


def test_approach_chain_order_matches_fit_oval():
    far = [c.name for c in build_fit_oval_chain(_params())]
    near = [c.name for c in build_approach_chain(_params())]
    assert near == far, "both steps judge the same things, with different bands"


def test_fit_oval_uses_the_far_band_and_approach_uses_the_near_band():
    far = next(c for c in build_fit_oval_chain(_params()) if c.name == "fill_ratio")
    near = next(c for c in build_approach_chain(_params()) if c.name == "fill_ratio")
    assert (far.minimum, far.maximum) == (0.30, 0.45)
    assert (near.minimum, near.maximum) == (0.60, 0.85)


def test_liveness_ready_runs_before_the_score_is_read():
    names = [c.name for c in build_fit_oval_chain(_params())]
    assert names.index("liveness_ready") < names.index("liveness_score")


def test_quality_checks_run_before_framing_checks():
    """face_crop must precede anything that reads frame.gray, and the
    framing checks should not pre-empt a plain unusable-image verdict."""
    names = [c.name for c in build_fit_oval_chain(_params())]
    assert names.index("face_crop") < names.index("blur")
    assert names.index("brightness_max") < names.index("centered")


def test_cross_step_chain_order():
    assert [c.name for c in build_cross_step_chain(_params())] == [
        "scale_growth", "inter_frame_distance", "same_subject",
    ]


def test_cross_step_chain_has_no_planarity_check():
    """A centred approach produces zero parallax for a real face too.

    See design section 2: both a live face and a flat print score 0.0000 at
    every distance, so a planarity gate here would reject everyone.
    """
    names = [c.name for c in build_cross_step_chain(_params())]
    assert "planarity" not in names
    assert "view_change" not in names
    assert "keypoints_available" not in names


def test_relaxed_gate_still_keeps_the_mandatory_checks():
    relaxed = _params(gate=GateParams(
        blur_min_variance=0.0, brightness_min=0.0, brightness_max=255.0,
        min_side_px=0.0, liveness_threshold=0.5,
    ))
    assert [c.name for c in build_fit_oval_chain(relaxed)] == [
        "face_crop", "centered", "fill_ratio", "liveness_ready", "liveness_score",
    ]


def test_challenge_request_is_frozen():
    request = ChallengeRequest(
        steps=[
            ChallengeStepRequest(challenge="fit_oval", image_base64="aaa"),
            ChallengeStepRequest(challenge="approach", image_base64="bbb"),
        ],
        params=_params(),
    )
    assert request.steps[0].challenge == "fit_oval"
    with pytest.raises(Exception):
        request.params = _params()  # type: ignore[misc]
