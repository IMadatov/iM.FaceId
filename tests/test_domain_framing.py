import numpy as np
import pytest

from app.domain.checks.base import Frame
from app.domain.checks.framing import FaceCenteredCheck, FaceFillRatioCheck
from app.domain.errors import FaceFramingError
from app.domain.face import DetectedFace
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics

METRICS = OpenCvFaceImageMetrics()


def _frame(shape, bbox) -> Frame:
    h, w = shape
    detected = DetectedFace(
        embedding=np.ones(512, dtype=np.float32),
        bbox=np.asarray(bbox, dtype=np.float32),
        kps=None,
    )
    return Frame(
        image_bgr=np.full((h, w, 3), 128, dtype=np.uint8),
        detected=detected,
        metrics=METRICS,
    )


def test_fill_ratio_is_bbox_height_over_image_height():
    frame = _frame((400, 400), [100.0, 100.0, 260.0, 260.0])
    assert frame.fill_ratio == pytest.approx(0.4)


def test_center_offset_is_zero_for_a_centred_face():
    frame = _frame((400, 400), [150.0, 150.0, 250.0, 250.0])
    assert frame.center_offset == pytest.approx(0.0)


# --- Review Focus #5 -------------------------------------------------------
def test_wide_frame_with_centred_face_reads_as_centred_and_correctly_sized():
    """A 640x360 landscape preview must not read as off-centre.

    Both measurements normalise by *height*, so the extra width contributes
    nothing: the bbox centre still sits on the image centre, and a face
    144px tall in a 360px-tall frame is still 0.40 of the frame.
    """
    frame = _frame((360, 640), [248.0, 108.0, 392.0, 252.0])
    assert frame.center_offset == pytest.approx(0.0)
    assert frame.fill_ratio == pytest.approx(0.4)


def test_center_offset_normalises_a_vertical_shift_by_height():
    # bbox centre is 36px below the image centre of a 360px-tall frame.
    frame = _frame((360, 640), [248.0, 144.0, 392.0, 288.0])
    assert frame.center_offset == pytest.approx(0.1)


def test_centered_check_passes_within_tolerance():
    frame = _frame((400, 400), [150.0, 150.0, 250.0, 250.0])
    FaceCenteredCheck(tolerance=0.08).verify(frame)  # must not raise


def test_centered_check_message_is_verbatim():
    # Centre is 50px below the frame centre of a 400px-tall frame: 0.125.
    frame = _frame((400, 400), [150.0, 200.0, 250.0, 300.0])
    with pytest.raises(FaceFramingError) as exc:
        FaceCenteredCheck(tolerance=0.08).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face off centre (offset=0.125 > 0.080)"
    )


def test_fill_ratio_check_passes_inside_the_band():
    frame = _frame((400, 400), [120.0, 120.0, 280.0, 280.0])  # 0.40
    FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)  # must not raise


def test_fill_ratio_check_rejects_too_far():
    frame = _frame((400, 400), [150.0, 150.0, 230.0, 230.0])  # 0.20
    with pytest.raises(FaceFramingError) as exc:
        FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face too far (fill_ratio=0.200 < 0.300)"
    )


def test_fill_ratio_check_rejects_too_close():
    frame = _frame((400, 400), [40.0, 40.0, 360.0, 360.0])  # 0.80
    with pytest.raises(FaceFramingError) as exc:
        FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face too close (fill_ratio=0.800 > 0.450)"
    )


def test_check_names_are_stable():
    # These strings become the API's `failed_check` values.
    assert FaceCenteredCheck(tolerance=0.08).name == "centered"
    assert FaceFillRatioCheck(minimum=0.3, maximum=0.45).name == "fill_ratio"
