from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChallengeName(str, Enum):
    """The two steps, in the order the client must perform them."""

    fit_oval = "fit_oval"
    approach = "approach"


EXPECTED_ORDER: tuple[ChallengeName, ...] = (
    ChallengeName.fit_oval,
    ChallengeName.approach,
)


class ChallengeStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    challenge: ChallengeName
    image_base64: str


class ChallengeLivenessRequest(BaseModel):
    """Two labelled frames plus optional per-request threshold overrides.

    Stateless: there is no session id and no server-issued nonce. Every
    override is None by default, meaning "use the configured value".
    """

    model_config = ConfigDict(extra="forbid")

    steps: list[ChallengeStep] = Field(..., min_length=2, max_length=2)

    # Shared image-quality gate (same names as the other endpoints).
    blur_min_variance: float | None = None
    brightness_min: float | None = None
    brightness_max: float | None = None
    min_side_px: float | None = None
    liveness_threshold: float | None = None

    # Challenge-specific.
    center_tolerance: float | None = None
    fill_ratio_far_min: float | None = None
    fill_ratio_far_max: float | None = None
    fill_ratio_near_min: float | None = None
    fill_ratio_near_max: float | None = None
    min_scale_growth: float | None = None
    min_distance: float | None = None
    same_subject_max_distance: float | None = None

    @model_validator(mode="after")
    def _check_step_order(self) -> "ChallengeLivenessRequest":
        """Compare the whole label list, not each label independently.

        A per-item check would accept the labels reversed and would accept
        the same label twice; both would be evaluated against the wrong
        bands and produce a meaningless scale_growth.
        """
        labels = tuple(step.challenge for step in self.steps)
        if labels != EXPECTED_ORDER:
            expected = [name.value for name in EXPECTED_ORDER]
            raise ValueError(f"steps must be exactly {expected} in that order")
        return self


class StepMeasurements(BaseModel):
    """What was measured on one frame. None means "not obtainable"."""

    min_side_px: float | None = None
    blur_variance: float | None = None
    brightness: float | None = None
    center_offset: float | None = None
    fill_ratio: float | None = None
    liveness_score: float | None = None


class StepResult(BaseModel):
    challenge: ChallengeName
    ok: bool
    measurements: StepMeasurements


class CrossStepMeasurements(BaseModel):
    scale_growth: float | None = None
    inter_frame_distance: float | None = None


class ChallengeLivenessResponse(BaseModel):
    """A pass.

    Note what this does NOT say: there is no face_id and no embedding. It
    asserts that a live face was in front of this camera for these two
    frames, and binds to nothing else.
    """

    ok: bool = True
    liveness_score: float
    steps: list[StepResult]
    cross_step: CrossStepMeasurements


class ChallengeRejectedResponse(BaseModel):
    """A rejection, deliberately richer than the service-wide {"detail"}.

    The client needs failed_check to pick coaching copy and the
    measurements to show progress, so this endpoint's 422/503 body carries
    both. Steps never reached are simply absent from `steps`.
    """

    detail: str
    failed_check: str
    steps: list[StepResult]
    cross_step: CrossStepMeasurements
