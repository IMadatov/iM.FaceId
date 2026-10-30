import numpy as np
import pytest

from app.domain.checks.base import Frame, FrameSequence
from app.domain.checks.motion import SameSubjectCheck, ScaleGrowthCheck
from app.domain.errors import LivenessFailedError
from app.domain.face import DetectedFace
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics

METRICS = OpenCvFaceImageMetrics()


def _frame(side: float, *, embedding=None) -> Frame:
    if embedding is None:
        embedding = np.ones(512, dtype=np.float32)
    detected = DetectedFace(
        embedding=np.asarray(embedding, dtype=np.float32),
        bbox=np.asarray([0.0, 0.0, side, side], dtype=np.float32),
        kps=None,
    )
    return Frame(
        image_bgr=np.full((400, 400, 3), 128, dtype=np.uint8),
        detected=detected,
        metrics=METRICS,
    )


def test_scale_growth_is_last_over_first():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(150.0)])
    assert sequence.scale_growth == pytest.approx(1.5)


def test_scale_growth_below_one_when_the_face_shrank():
    sequence = FrameSequence(frames=[_frame(150.0), _frame(100.0)])
    assert sequence.scale_growth == pytest.approx(2.0 / 3.0)


# --- Review Focus #3 -------------------------------------------------------
def test_scale_growth_denies_instead_of_dividing_by_zero():
    """A degenerate first bbox must deny, not raise and not free-pass.

    0.0 fails every positive min_growth. Returning inf (or letting the
    division raise) would turn a broken detection into a pass or a 500 —
    the same reasoning the planarity code records for its own degeneracy.
    """
    sequence = FrameSequence(frames=[_frame(0.0), _frame(150.0)])
    assert sequence.scale_growth == pytest.approx(0.0)
    with pytest.raises(LivenessFailedError):
        ScaleGrowthCheck(min_growth=1.30).verify(sequence)


def test_scale_growth_check_passes_when_the_face_grew_enough():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(140.0)])
    ScaleGrowthCheck(min_growth=1.30).verify(sequence)  # must not raise


def test_scale_growth_check_message_is_verbatim():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(110.0)])
    with pytest.raises(LivenessFailedError) as exc:
        ScaleGrowthCheck(min_growth=1.30).verify(sequence)
    assert str(exc.value) == (
        "liveness check failed (face did not grow enough: "
        "scale_growth=1.1000 < 1.3000)"
    )


def test_same_subject_check_passes_for_one_person():
    base = np.ones(512, dtype=np.float32)
    near = base.copy()
    near[0] = 1.2
    sequence = FrameSequence(
        frames=[_frame(100.0, embedding=base), _frame(140.0, embedding=near)]
    )
    SameSubjectCheck(max_distance=0.60).verify(sequence)  # must not raise


def test_same_subject_check_rejects_two_different_people():
    a = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(512, dtype=np.float32)
    b[1] = 1.0  # orthogonal -> cosine distance 1.0
    sequence = FrameSequence(
        frames=[_frame(100.0, embedding=a), _frame(140.0, embedding=b)]
    )
    with pytest.raises(LivenessFailedError) as exc:
        SameSubjectCheck(max_distance=0.60).verify(sequence)
    assert str(exc.value) == (
        "liveness check failed (frames show different subjects: "
        "distance=1.0000 > 0.6000)"
    )


def test_cross_step_check_names_are_stable():
    assert ScaleGrowthCheck(min_growth=1.3).name == "scale_growth"
    assert SameSubjectCheck(max_distance=0.6).name == "same_subject"


# --- The honest-geometry pin ----------------------------------------------
def test_scale_growth_is_identical_for_a_real_face_and_a_flat_photo():
    """Approach measures compliance, not depth.

    Projecting the synthetic 3D face model at 500mm then 350mm gives bboxes
    of 72px and ~102.86px -- growth 1.4286. Zeroing the nose protrusion
    (a flat print) gives the *same* numbers, because the nose never extends
    the bbox. So this check must never be described as anti-spoof: that job
    belongs to LivenessScoreCheck / MiniFASNet. See design section 2.
    """
    from tests.synthetic_face import FOCAL_PX, face_model, project

    def _min_side(nose_mm: float, dist_mm: float) -> float:
        points = face_model(nose_protrusion=nose_mm)
        # Project at an explicit camera distance, no yaw.
        projected = project(points, 0.0, f=FOCAL_PX, dist=dist_mm)
        xs, ys = projected[:, 0], projected[:, 1]
        return min(float(np.ptp(xs)), float(np.ptp(ys)))

    for nose_mm in (25.0, 0.0):
        far = _min_side(nose_mm, 500.0)
        near = _min_side(nose_mm, 350.0)
        assert near / far == pytest.approx(500.0 / 350.0, rel=1e-6)
