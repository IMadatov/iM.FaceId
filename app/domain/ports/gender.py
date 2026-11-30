from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class GenderScorer(Protocol):
    def ready(self) -> bool: ...

    # bbox is positional-or-keyword to match OnnxGenderScorer.score_male_bgr.
    def score_male_bgr(
        self, image_bgr: np.ndarray, bbox: np.ndarray | None = None
    ) -> float: ...
