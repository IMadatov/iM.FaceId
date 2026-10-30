import base64

import cv2
import numpy as np
import pytest

from app.application.errors import ChallengeFailedError
from app.application.image_loader import Base64ImageLoader
from app.application.params import (
    ChallengeParams,
    ChallengeRequest,
    ChallengeStepRequest,
    GateParams,
    ImageLimits,
)
from app.application.results import ChallengeReport, StepReport
from app.application.use_cases.verify_challenge import VerifyChallengeUseCase
from app.domain.errors import FaceDetectionError
from app.domain.face import DetectedFace
from app.infrastructure.imaging import OpenCvImageDecoder
from app.infrastructure.pipeline.fake_liveness import (
    FakeLivenessChecker,
    UnavailableLivenessChecker,
)
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics


def _textured_b64(size: int) -> str:
    """A noisy square: passes blur and brightness with real metrics."""
    rng = np.random.default_rng(size)  # deterministic per size
    image = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class _ScriptedDetector:
    """Returns a bbox whose height is a fixed fraction of the image height."""

    def __init__(self, fractions, *, embeddings=None, fail_on=None) -> None:
        self._fractions = list(fractions)
        self._embeddings = list(embeddings) if embeddings else None
        self._fail_on = fail_on or ()
        self.calls = 0

    def detect_bgr(self, image_bgr) -> DetectedFace:
        index = self.calls
        self.calls += 1
        if index in self._fail_on:
            raise FaceDetectionError("no face detected")
        h, w = image_bgr.shape[:2]
        side = self._fractions[index] * h
        cx, cy = w / 2.0, h / 2.0
        if self._embeddings is not None:
            embedding = np.asarray(self._embeddings[index], dtype=np.float32)
        else:
            # Cosine distance between the two frames lands at ~0.041:
            # above min_distance (not a still replay), far below the
            # same-subject ceiling. A smaller perturbation would trip
            # InterFrameDistanceCheck instead.
            embedding = np.ones(512, dtype=np.float32)
            embedding[:64] = 1.0 + index
        return DetectedFace(
            embedding=embedding,
            bbox=np.asarray(
                [cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0],
                dtype=np.float32,
            ),
            kps=None,
        )


def _params(**over) -> ChallengeParams:
    base = dict(
        gate=GateParams(
            blur_min_variance=10.0,
            brightness_min=20.0,
            brightness_max=240.0,
            min_side_px=40.0,
            liveness_threshold=0.5,
        ),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08,
        fill_far_min=0.30,
        fill_far_max=0.45,
        fill_near_min=0.60,
        fill_near_max=0.85,
        min_scale_growth=1.30,
        min_distance=0.01,
        same_subject_max_distance=0.60,
    )
    base.update(over)
    return ChallengeParams(**base)


def _use_case(detector, scorer=None) -> VerifyChallengeUseCase:
    return VerifyChallengeUseCase(
        loader=Base64ImageLoader(OpenCvImageDecoder()),
        detector=detector,
        metrics=OpenCvFaceImageMetrics(),
        scorer=scorer if scorer is not None else FakeLivenessChecker(score=0.95),
    )


def _request(*, far_size=200, near_size=400, params=None, steps=None) -> ChallengeRequest:
    if steps is None:
        steps = [
            ChallengeStepRequest(challenge="fit_oval", image_base64=_textured_b64(far_size)),
            ChallengeStepRequest(challenge="approach", image_base64=_textured_b64(near_size)),
        ]
    return ChallengeRequest(steps=steps, params=params or _params())


def test_happy_path_reports_both_steps_and_cross_step_numbers():
    # 0.40 of a 200px frame = 80px; 0.70 of a 400px frame = 280px -> growth 3.5
    detector = _ScriptedDetector([0.40, 0.70])
    report = _use_case(detector).execute(_request())

    assert [s.challenge for s in report.steps] == ["fit_oval", "approach"]
    assert all(s.ok for s in report.steps)
    assert report.steps[0].measurements["fill_ratio"] == pytest.approx(0.40)
    assert report.steps[1].measurements["fill_ratio"] == pytest.approx(0.70)
    assert report.steps[0].measurements["min_side_px"] == pytest.approx(80.0)
    assert report.scale_growth == pytest.approx(3.5)
    assert report.inter_frame_distance is not None
    assert report.liveness_score == pytest.approx(0.95)


def test_every_measurement_key_is_always_present():
    detector = _ScriptedDetector([0.40, 0.70])
    report = _use_case(detector).execute(_request())
    assert set(report.steps[0].measurements) == {
        "min_side_px", "blur_variance", "brightness",
        "center_offset", "fill_ratio", "liveness_score",
    }


def test_liveness_score_is_the_minimum_not_the_mean():
    """Two frames: a mean would let one good frame carry a weak one."""
    report = ChallengeReport(steps=[
        StepReport(challenge="fit_oval", ok=True, measurements={"liveness_score": 0.95}),
        StepReport(challenge="approach", ok=True, measurements={"liveness_score": 0.55}),
    ])
    assert report.liveness_score == pytest.approx(0.55)


def test_liveness_score_is_none_when_no_step_scored():
    report = ChallengeReport(steps=[
        StepReport(challenge="fit_oval", ok=False, measurements={"liveness_score": None}),
    ])
    assert report.liveness_score is None


def test_far_step_out_of_band_fails_with_the_step_scoped_check_name():
    detector = _ScriptedDetector([0.70, 0.70])  # too close for the far band
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "fit_oval.fill_ratio"
    assert "face too close" in str(exc.value)
    # The failing step is still reported, so the client can coach.
    assert [s.challenge for s in exc.value.report.steps] == ["fit_oval"]
    assert exc.value.report.steps[0].ok is False
    assert exc.value.report.steps[0].measurements["fill_ratio"] == pytest.approx(0.70)


def test_a_failing_first_step_stops_before_decoding_the_second():
    detector = _ScriptedDetector([0.70, 0.70])
    with pytest.raises(ChallengeFailedError):
        _use_case(detector).execute(_request())
    assert detector.calls == 1, "must not run detection on step 2 after step 1 failed"


def test_insufficient_growth_fails_as_a_cross_step_check():
    # 0.40*200 = 80px, 0.60*400 = 240px -> growth 3.0 passes; use a smaller
    # near frame so growth is below the floor while both bands still pass.
    detector = _ScriptedDetector([0.40, 0.70])
    request = _request(far_size=400, near_size=240)
    # 0.40*400 = 160px, 0.70*240 = 168px -> growth 1.05
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(request)
    assert exc.value.failed_check == "cross_step.scale_growth"
    assert exc.value.report.scale_growth == pytest.approx(1.05)
    # Both step reports survive, and both say ok.
    assert [s.ok for s in exc.value.report.steps] == [True, True]


def test_different_subjects_fail_as_a_cross_step_check():
    a = np.zeros(512, dtype=np.float32); a[0] = 1.0
    b = np.zeros(512, dtype=np.float32); b[1] = 1.0
    detector = _ScriptedDetector([0.40, 0.70], embeddings=[a, b])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "cross_step.same_subject"
    assert exc.value.report.inter_frame_distance == pytest.approx(1.0)


def test_spoof_score_fails_on_the_first_step():
    detector = _ScriptedDetector([0.40, 0.70])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector, FakeLivenessChecker(force_spoof=True)).execute(_request())
    assert exc.value.failed_check == "fit_oval.liveness_score"


def test_unavailable_scorer_fails_on_liveness_ready_not_on_the_score():
    detector = _ScriptedDetector([0.40, 0.70])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector, UnavailableLivenessChecker()).execute(_request())
    assert exc.value.failed_check == "fit_oval.liveness_ready"
    # No score was obtainable, but the framing numbers still are.
    measurements = exc.value.report.steps[0].measurements
    assert measurements["liveness_score"] is None
    assert measurements["fill_ratio"] == pytest.approx(0.40)


def test_no_face_reports_an_all_none_step():
    detector = _ScriptedDetector([0.40, 0.70], fail_on=(0,))
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "fit_oval.face_detection"
    assert exc.value.report.steps[0].measurements == {
        "min_side_px": None, "blur_variance": None, "brightness": None,
        "center_offset": None, "fill_ratio": None, "liveness_score": None,
    }


def test_invalid_base64_is_labelled_with_the_step():
    detector = _ScriptedDetector([0.40, 0.70])
    from app.domain.errors import InvalidImageError

    steps = [
        ChallengeStepRequest(challenge="fit_oval", image_base64="not-base64!!"),
        ChallengeStepRequest(challenge="approach", image_base64=_textured_b64(400)),
    ]
    with pytest.raises(InvalidImageError) as exc:
        _use_case(detector).execute(_request(steps=steps))
    assert str(exc.value) == "fit_oval: invalid image_base64"
