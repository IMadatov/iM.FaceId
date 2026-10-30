import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

URL = "/v1/faces/liveness/challenge"

# FakeFacePipeline's bbox always covers the centre half, so fill_ratio is
# always 0.5 and its embeddings are near-orthogonal between images. Widen
# both bands around 0.5 and lift the subject ceiling so the fake can pass.
WIDE = {
    "fill_ratio_far_min": 0.4,
    "fill_ratio_far_max": 0.6,
    "fill_ratio_near_min": 0.4,
    "fill_ratio_near_max": 0.6,
    "same_subject_max_distance": 1.5,
}


def _textured_b64(size: int) -> str:
    rng = np.random.default_rng(size)
    image = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _black_b64(size: int = 200) -> str:
    ok, buf = cv2.imencode(".png", np.zeros((size, size, 3), dtype=np.uint8))
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _flat_gray_b64(size: int = 200) -> str:
    """Detectable (mean >= 1.0) but edge-free, so BlurCheck fires.

    A uniform mid-gray fill has Laplacian variance 0.0 -- well under any
    blur floor -- while still clearing FakeFacePipeline's near-black
    face_detection cutoff.
    """
    ok, buf = cv2.imencode(".png", np.full((size, size, 3), 128, dtype=np.uint8))
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _body(*, far=None, near=None, **over) -> dict:
    body = {
        "steps": [
            {"challenge": "fit_oval", "image_base64": far or _textured_b64(200)},
            {"challenge": "approach", "image_base64": near or _textured_b64(400)},
        ],
        **WIDE,
    }
    body.update(over)
    return body


def _client(**app_state) -> TestClient:
    app = create_app(testing=True)
    for key, value in app_state.items():
        setattr(app.state, key, value)
    return TestClient(app)


def test_happy_path_returns_measurements_for_both_steps():
    with _client() as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ok"] is True
    assert [s["challenge"] for s in data["steps"]] == ["fit_oval", "approach"]
    assert all(s["ok"] for s in data["steps"])
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)
    assert data["steps"][0]["measurements"]["min_side_px"] == pytest.approx(100.0)
    assert data["steps"][1]["measurements"]["min_side_px"] == pytest.approx(200.0)
    assert data["cross_step"]["scale_growth"] == pytest.approx(2.0)
    assert data["cross_step"]["inter_frame_distance"] is not None
    assert data["liveness_score"] == pytest.approx(0.95)


def test_response_does_not_leak_an_identity():
    """Spec section 11: this endpoint binds to no face_id and no embedding."""
    with _client() as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 200
    data = response.json()
    assert "face_id" not in data
    assert "embedding" not in data


# --- Review Focus #1 -------------------------------------------------------
def test_reversed_steps_are_rejected_with_422():
    body = _body()
    body["steps"] = [body["steps"][1], body["steps"][0]]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


def test_validation_error_body_does_not_echo_the_request_images():
    """F7: pydantic normally attaches the whole validated input to each
    error. Both frames here are biometric PII and this service has no
    authentication layer, so a reversed-step-order (or any other)
    validation failure must not echo either image's base64 back to the
    caller, while still letting the client branch on `loc`/`msg`/`type`.
    """
    far = _textured_b64(200)
    near = _textured_b64(400)
    body = _body(far=far, near=near)
    body["steps"] = [body["steps"][1], body["steps"][0]]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    assert far not in response.text
    assert near not in response.text
    data = response.json()
    assert isinstance(data["detail"], list)
    error = data["detail"][0]
    assert error["loc"] == ["body"]
    assert "steps must be exactly" in error["msg"]
    assert error["type"] == "value_error"
    assert "input" not in error
    assert "ctx" not in error


def test_request_validation_422_uses_the_standard_detail_list_shape():
    """A 422 from pydantic carries a different body than a challenge rejection.

    The declared 422 model is ChallengeRejectedResponse, which replaces
    FastAPI's auto-generated HTTPValidationError for this operation. Both
    shapes really do come back with this status, so the route's 422
    description tells clients to branch on the type of `detail` -- this test
    is what keeps that promise true.
    """
    body = _body()
    body["steps"] = [body["steps"][1], body["steps"][0]]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    data = response.json()
    assert isinstance(data["detail"], list)
    assert "failed_check" not in data
    assert "steps" not in data
    assert "cross_step" not in data


# --- Review Focus #2 -------------------------------------------------------
def test_duplicate_labels_are_rejected_with_422():
    body = _body()
    body["steps"][1]["challenge"] = "fit_oval"
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


def test_single_step_is_rejected_with_422():
    body = _body()
    body["steps"] = body["steps"][:1]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


def test_default_bands_reject_the_fake_pipelines_mid_range_framing():
    """Without the overrides, fill_ratio 0.5 is outside the far band."""
    body = _body()
    for key in WIDE:
        body.pop(key)
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "fit_oval.fill_ratio"
    assert "face too close" in data["detail"]
    # The rejection still carries the numbers the client coaches from.
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)
    assert data["steps"][0]["ok"] is False
    assert len(data["steps"]) == 1, "step 2 was never reached"


def test_insufficient_growth_is_reported_as_a_cross_step_failure():
    # Same size twice -> growth 1.0, below the 1.30 floor.
    with _client() as client:
        response = client.post(URL, json=_body(near=_textured_b64(201)))
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "cross_step.scale_growth"
    assert data["cross_step"]["scale_growth"] == pytest.approx(201.0 / 200.0, rel=1e-3)
    assert [s["ok"] for s in data["steps"]] == [True, True]


def test_spoof_score_is_reported_on_the_first_step():
    from app.pipeline.fake_liveness import FakeLivenessChecker

    with _client(liveness=FakeLivenessChecker(force_spoof=True)) as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 422
    assert response.json()["failed_check"] == "fit_oval.liveness_score"


def test_blur_check_rejects_with_422_and_fit_oval_blur():
    """F14: ImageQualityError -> 422 was unexercised in the challenge flow.

    A flat (edge-free) but detectable frame fails BlurCheck before any
    framing check runs, so this pins both the status code and the
    failed_check value for that row of the status map.
    """
    with _client() as client:
        response = client.post(URL, json=_body(far=_flat_gray_b64(200)))
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "fit_oval.blur"
    assert data["steps"][0]["ok"] is False


# --- Review Focus #4 -------------------------------------------------------
def test_unavailable_liveness_model_returns_503_not_500():
    from app.pipeline.fake_liveness import UnavailableLivenessChecker

    with _client(liveness=UnavailableLivenessChecker()) as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 503
    data = response.json()
    assert data["failed_check"] == "fit_oval.liveness_ready"
    assert data["steps"][0]["measurements"]["liveness_score"] is None
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)


def test_undetectable_face_reports_an_all_none_step():
    with _client() as client:
        response = client.post(URL, json=_body(far=_black_b64()))
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "fit_oval.face_detection"
    assert data["steps"][0]["measurements"] == {
        "min_side_px": None, "blur_variance": None, "brightness": None,
        "center_offset": None, "fill_ratio": None, "liveness_score": None,
    }


def test_invalid_base64_returns_400_with_the_plain_detail_body():
    """400 has no failed_check: nothing was measurable, so there is
    nothing for the client to coach from -- only "that image is unusable"."""
    with _client() as client:
        response = client.post(URL, json=_body(far="not-base64-at-all!!"))
    assert response.status_code == 400
    data = response.json()
    assert data == {"detail": "fit_oval: invalid image_base64"}


def test_the_endpoint_writes_nothing_to_the_store():
    """Spec section 3: no store side effects."""
    app = create_app(testing=True)
    with TestClient(app) as client:
        before = client.get("/v1/faces/count").json()["count"]
        assert client.post(URL, json=_body()).status_code == 200
        after = client.get("/v1/faces/count").json()["count"]
    assert before == after == 0


def test_every_failable_check_has_a_documented_failed_check_value():
    """Spec section 12 contract row: the enum must stay exhaustive.

    If a future check is added to a challenge chain, this fails until the
    value is added here AND to the table in docs/CLIENT_API.md.
    """
    from app.application.params import ChallengeParams, GateParams, ImageLimits
    from app.domain.checks.chains import (
        build_approach_chain,
        build_cross_step_chain,
        build_fit_oval_chain,
    )

    params = ChallengeParams(
        gate=GateParams(blur_min_variance=50.0, brightness_min=40.0,
                        brightness_max=220.0, min_side_px=80.0,
                        liveness_threshold=0.5),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08, fill_far_min=0.30, fill_far_max=0.45,
        fill_near_min=0.60, fill_near_max=0.85, min_scale_growth=1.30,
        min_distance=0.05, same_subject_max_distance=0.60,
    )
    produced = {f"fit_oval.{c.name}" for c in build_fit_oval_chain(params)}
    produced |= {f"approach.{c.name}" for c in build_approach_chain(params)}
    produced |= {f"cross_step.{c.name}" for c in build_cross_step_chain(params)}
    produced |= {"fit_oval.face_detection", "approach.face_detection"}

    per_step = (
        "face_detection", "min_side", "face_crop", "blur", "brightness_min",
        "brightness_max", "centered", "fill_ratio", "liveness_ready",
        "liveness_score",
    )
    documented = {f"{step}.{name}" for step in ("fit_oval", "approach")
                  for name in per_step}
    documented |= {
        "cross_step.scale_growth",
        "cross_step.inter_frame_distance",
        "cross_step.same_subject",
    }
    assert produced == documented


def test_far_near_band_swap_in_challenge_params_is_caught():
    """Guard against a far/near parameter swap in `_challenge_params`.

    FakeFacePipeline's fill_ratio is 0.5 for both frames regardless of
    size, so every happy-path test above uses WIDE, whose far and near
    bands are identical (0.4-0.6) -- a far/near swap would not fail a
    single one of them. Here the bands are asymmetric and chosen so that
    0.5 sits inside the far band but outside the near band: a correct
    mapping passes fit_oval and fails approach, while a swapped mapping
    (far params applied to approach, near params applied to fit_oval)
    fails fit_oval instead. The two mappings land on different
    failed_check values, which is what this test pins down.
    """
    body = _body(
        fill_ratio_far_min=0.4,
        fill_ratio_far_max=0.6,
        fill_ratio_near_min=0.7,
        fill_ratio_near_max=0.9,
    )
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "approach.fill_ratio"


def test_no_image_data_is_logged(caplog):
    far = _textured_b64(200)
    with caplog.at_level("INFO"):
        with _client() as client:
            assert client.post(URL, json=_body(far=far)).status_code == 200
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert far[:32] not in logged, "base64 must never reach the logs"
    assert "image_base64" not in logged
    # F8: flat dotted keys, e.g. "fit_oval.blur_variance=143.2000" -- pin the
    # new format so a future regression to a raw-dict dump is caught here,
    # not just by the absence assertions above.
    assert "challenge outcome=ok" in logged
    assert "fit_oval.fill_ratio=" in logged
    assert "approach.min_side_px=" in logged
    assert "fit_oval[ok]=" not in logged, "old step[ok]=k=v,k=v format must be gone"
