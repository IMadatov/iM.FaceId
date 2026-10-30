class InvalidImageError(Exception):
    """Bad or oversized image upload."""


class FaceDetectionError(Exception):
    """No face or multiple faces."""

    def __init__(self, message: str, *, code: str = "face_detection"):
        super().__init__(message)
        self.code = code


class FaceNotFoundError(Exception):
    """Unknown face_id."""


class LivenessFailedError(Exception):
    """Image failed anti-spoof / liveness check."""


class ImageQualityError(Exception):
    """Face crop failed blur / brightness / size quality checks."""


class DependencyUnavailableError(Exception):
    """Model or Qdrant unavailable."""


class FaceFramingError(Exception):
    """The face is present and sharp, but not where the challenge wants it.

    Distinct from ImageQualityError because it is the one failure class the
    user can always fix by moving, so the client shows coaching copy rather
    than a retake prompt.
    """
