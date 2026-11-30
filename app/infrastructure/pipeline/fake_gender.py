import numpy as np

from app.domain.errors import DependencyUnavailableError


class FakeGenderScorer:
    """Test double: returns probability by default; set force_failure=True to raise."""

    def __init__(self, probability: float = 0.82, *, force_failure: bool = False) -> None:
        self.probability = probability
        self.force_failure = force_failure

    def ready(self) -> bool:
        return True

    def score_male_bgr(
        self, image_bgr: np.ndarray, bbox: np.ndarray | None = None
    ) -> float:
        if self.force_failure:
            raise DependencyUnavailableError("gender model not available")
        return float(self.probability)


class UnavailableGenderScorer:
    """Used when the gender model is not installed."""

    def ready(self) -> bool:
        return False

    def score_male_bgr(
        self, image_bgr: np.ndarray, bbox: np.ndarray | None = None
    ) -> float:
        raise DependencyUnavailableError("gender model not available")
