import logging

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.challenge_schemas import (
    ChallengeLivenessRequest,
    ChallengeLivenessResponse,
    ChallengeRejectedResponse,
    CrossStepMeasurements,
    StepMeasurements,
    StepResult,
)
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
from app.config import Settings
from app.deps import liveness_dep, pipeline_dep, settings_dep
from app.domain.errors import (
    DependencyUnavailableError,
    FaceDetectionError,
    FaceFramingError,
    ImageQualityError,
    LivenessFailedError,
)
from app.infrastructure.imaging import OpenCvImageDecoder
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics

logger = logging.getLogger(__name__)

router = APIRouter()

# First match wins. DependencyUnavailableError is checked first because it
# means "this server cannot answer", not "this user failed".
_STATUS_BY_CAUSE: tuple[tuple[type[Exception], int], ...] = (
    (DependencyUnavailableError, 503),
    (FaceDetectionError, 422),
    (ImageQualityError, 422),
    (FaceFramingError, 422),
    (LivenessFailedError, 422),
)


def _resolve(client: float | None, default: float) -> float:
    return default if client is None else client


def _challenge_params(
    body: ChallengeLivenessRequest, settings: Settings
) -> ChallengeParams:
    """Map request overrides onto configured defaults.

    Note: the band-consistency invariant is enforced on Settings, not here.
    A client that overrides the bands into a contradictory combination gets
    a flow nobody can pass — a deliberate debugging affordance, documented
    in docs/CLIENT_API.md.
    """
    return ChallengeParams(
        gate=GateParams(
            blur_min_variance=_resolve(
                body.blur_min_variance, settings.face_blur_min_variance
            ),
            brightness_min=_resolve(body.brightness_min, settings.face_brightness_min),
            brightness_max=_resolve(body.brightness_max, settings.face_brightness_max),
            min_side_px=_resolve(body.min_side_px, settings.face_min_side_px),
            liveness_threshold=_resolve(
                body.liveness_threshold, settings.liveness_threshold
            ),
        ),
        limits=ImageLimits(
            max_side=settings.max_image_side, max_bytes=settings.max_upload_bytes
        ),
        center_tolerance=_resolve(
            body.center_tolerance, settings.challenge_center_tolerance
        ),
        fill_far_min=_resolve(body.fill_ratio_far_min, settings.challenge_fill_far_min),
        fill_far_max=_resolve(body.fill_ratio_far_max, settings.challenge_fill_far_max),
        fill_near_min=_resolve(
            body.fill_ratio_near_min, settings.challenge_fill_near_min
        ),
        fill_near_max=_resolve(
            body.fill_ratio_near_max, settings.challenge_fill_near_max
        ),
        min_scale_growth=_resolve(
            body.min_scale_growth, settings.challenge_min_scale_growth
        ),
        min_distance=_resolve(body.min_distance, settings.liveness_min_distance),
        same_subject_max_distance=_resolve(
            body.same_subject_max_distance,
            settings.challenge_same_subject_max_distance,
        ),
    )


def _steps(reports: list[StepReport]) -> list[StepResult]:
    return [
        StepResult(
            challenge=report.challenge,
            ok=report.ok,
            measurements=StepMeasurements(**report.measurements),
        )
        for report in reports
    ]


def _cross_step(report: ChallengeReport) -> CrossStepMeasurements:
    return CrossStepMeasurements(
        scale_growth=report.scale_growth,
        inter_frame_distance=report.inter_frame_distance,
    )


def _fmt(value: float | None) -> str:
    """Render a measurement at fixed precision, matching the error messages."""
    return "None" if value is None else f"{value:.4f}"


def _log(outcome: str, report: ChallengeReport, failed_check: str | None = None) -> None:
    """One line per request, every measurement, numbers only.

    This line is the sole dataset for retuning the thresholds, so it
    carries each step's measurements and not just the summary.

    The frames are biometric PII and this service has no authentication
    layer, so nothing derived from the image bytes — not the base64, not
    its length, not a hash — goes into a log line. The measurements are
    routed through StepMeasurements before logging, so the schema -- not
    a convention -- decides which fields can be emitted.

    Fields are flat dotted keys (`fit_oval.blur_variance=...`), not the
    old `step[ok]=k=v,k=v` block: that format reused `=` as both the step
    separator and the key/value separator, which is parse-hostile for a
    line whose stated purpose is machine consumption.
    """
    per_step = " ".join(
        f"{report_.challenge}.{k}={_fmt(v)}"
        for report_ in report.steps
        for k, v in sorted(
            StepMeasurements(**report_.measurements).model_dump().items()
        )
    )
    step_ok = " ".join(
        f"{report_.challenge}.ok={str(report_.ok).lower()}" for report_ in report.steps
    )
    logger.info(
        "challenge outcome=%s failed_check=%s steps=%d growth=%s distance=%s "
        "score=%s %s %s",
        outcome,
        failed_check or "-",
        len(report.steps),
        _fmt(report.scale_growth),
        _fmt(report.inter_frame_distance),
        _fmt(report.liveness_score),
        step_ok,
        per_step,
    )


async def challenge_failed_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Turn a ChallengeFailedError into the enriched rejection body."""
    if not isinstance(exc, ChallengeFailedError):
        raise exc
    status = 422
    for cause_type, candidate in _STATUS_BY_CAUSE:
        if isinstance(exc.cause, cause_type):
            status = candidate
            break
    _log("rejected", exc.report, exc.failed_check)
    body = ChallengeRejectedResponse(
        detail=str(exc),
        failed_check=exc.failed_check,
        steps=_steps(exc.report.steps),
        cross_step=_cross_step(exc.report),
    )
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


@router.post(
    "/v1/faces/liveness/challenge",
    response_model=ChallengeLivenessResponse,
    responses={
        422: {
            "model": ChallengeRejectedResponse,
            "description": (
                "Two different bodies share this status. A challenge "
                "rejection returns the documented model, where `detail` is a "
                "string and `failed_check` names the check that failed. A "
                "request-validation failure (wrong step order, duplicate "
                "labels, wrong number of steps) never reaches the checks and "
                "returns FastAPI's standard shape instead, where `detail` is "
                "a list of errors and `failed_check` is absent. Branch on the "
                "type of `detail`."
            ),
        },
        503: {"model": ChallengeRejectedResponse},
    },
    summary="Two-step challenge-response liveness check",
)
def challenge_liveness(
    body: ChallengeLivenessRequest,
    settings: Settings = Depends(settings_dep),
    pipeline=Depends(pipeline_dep),
    checker=Depends(liveness_dep),
) -> ChallengeLivenessResponse:
    params = _challenge_params(body, settings)
    use_case = VerifyChallengeUseCase(
        loader=Base64ImageLoader(OpenCvImageDecoder()),
        detector=pipeline,
        metrics=OpenCvFaceImageMetrics(),
        scorer=checker,
    )
    report = use_case.execute(
        ChallengeRequest(
            steps=[
                ChallengeStepRequest(
                    challenge=step.challenge.value, image_base64=step.image_base64
                )
                for step in body.steps
            ],
            params=params,
        )
    )
    score = report.liveness_score
    if score is None:  # pragma: no cover - the chain requires a score to pass
        raise DependencyUnavailableError("liveness score unavailable")
    _log("ok", report)
    return ChallengeLivenessResponse(
        liveness_score=score,
        steps=_steps(report.steps),
        cross_step=_cross_step(report),
    )
