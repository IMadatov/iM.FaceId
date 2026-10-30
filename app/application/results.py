from dataclasses import dataclass


@dataclass(frozen=True)
class EnrollResult:
    face_id: str
    liveness_score: float | None


@dataclass(frozen=True)
class CheckResult:
    liveness_score: float | None


@dataclass(frozen=True)
class UpdateResult:
    face_id: str
    liveness_score: float | None


@dataclass(frozen=True)
class VerifyResult:
    face_id: str
    match: bool
    score: float
    threshold: float
    liveness_score: float | None


@dataclass(frozen=True)
class SearchResult:
    hits: list[tuple[str, float]]
    threshold: float
    liveness_score: float | None


@dataclass(frozen=True)
class LivenessResult:
    mean_score: float
    frame_count: int
    inter_frame_distance: float
    planarity_residual: float | None


@dataclass(frozen=True)
class StepReport:
    """What one challenge step measured, and whether it passed."""

    challenge: str
    ok: bool
    measurements: dict[str, float | None]


@dataclass(frozen=True)
class ChallengeReport:
    steps: list[StepReport]
    scale_growth: float | None = None
    inter_frame_distance: float | None = None

    @property
    def liveness_score(self) -> float | None:
        """The *minimum* step score, not the mean.

        With only two frames a mean lets one convincing frame carry a weak
        one. The minimum makes the summary number mean "every step cleared
        this", which is what the per-frame check already enforces.
        """
        present = [
            s.measurements.get("liveness_score")
            for s in self.steps
            if s.measurements.get("liveness_score") is not None
        ]
        return min(present) if present else None
