from dataclasses import dataclass

from app.domain.checks.base import Frame
from app.domain.errors import FaceFramingError


@dataclass(frozen=True)
class FaceCenteredCheck:
    """Require the face to sit near the middle of the frame."""

    tolerance: float
    name: str = "centered"

    def verify(self, frame: Frame) -> None:
        offset = frame.center_offset
        if offset > self.tolerance:
            raise FaceFramingError(
                f"face framing failed: face off centre "
                f"(offset={offset:.3f} > {self.tolerance:.3f})"
            )


@dataclass(frozen=True)
class FaceFillRatioCheck:
    """Require the face to fill a given band of the frame height.

    Both the too-far and the too-close branch report `failed_check ==
    "fill_ratio"`; the message text is what tells the two apart.
    """

    minimum: float
    maximum: float
    name: str = "fill_ratio"

    def verify(self, frame: Frame) -> None:
        ratio = frame.fill_ratio
        if ratio < self.minimum:
            raise FaceFramingError(
                f"face framing failed: face too far "
                f"(fill_ratio={ratio:.3f} < {self.minimum:.3f})"
            )
        if ratio > self.maximum:
            raise FaceFramingError(
                f"face framing failed: face too close "
                f"(fill_ratio={ratio:.3f} > {self.maximum:.3f})"
            )
