from app.application.errors import ChallengeFailedError
from app.application.image_loader import Base64ImageLoader
from app.application.params import ChallengeParams, ChallengeRequest, ChallengeStepRequest
from app.application.results import ChallengeReport, StepReport
from app.domain.checks.base import Frame, FrameCheck, FrameSequence
from app.domain.checks.chains import (
    build_approach_chain,
    build_cross_step_chain,
    build_fit_oval_chain,
)
from app.domain.errors import (
    DependencyUnavailableError,
    FaceDetectionError,
    FaceFramingError,
    ImageQualityError,
    InvalidImageError,
    LivenessFailedError,
)
from app.domain.ports.liveness import LivenessScorer
from app.domain.ports.metrics import FaceImageMetrics
from app.domain.ports.pipeline import FaceDetector

# Everything a check is allowed to raise. Caught so the measurements taken
# before the failure can still reach the client.
CHECK_FAILURES = (
    ImageQualityError,
    FaceFramingError,
    LivenessFailedError,
    DependencyUnavailableError,
)

_EMPTY_MEASUREMENTS: dict[str, float | None] = {
    "min_side_px": None,
    "blur_variance": None,
    "brightness": None,
    "center_offset": None,
    "fill_ratio": None,
    "liveness_score": None,
}


class VerifyChallengeUseCase:
    """Judge a two-step challenge: frame in the oval, then move closer.

    Stateless. The whole decision comes from the two images in one
    request — there is no session, so there is nothing to replay against.
    """

    def __init__(
        self,
        *,
        loader: Base64ImageLoader,
        detector: FaceDetector,
        metrics: FaceImageMetrics,
        scorer: LivenessScorer | None = None,
    ) -> None:
        self._loader = loader
        self._detector = detector
        self._metrics = metrics
        self._scorer = scorer

    def execute(self, request: ChallengeRequest) -> ChallengeReport:
        params = request.params
        chains = (build_fit_oval_chain(params), build_approach_chain(params))
        reports: list[StepReport] = []
        frames: list[Frame] = []

        for step, chain in zip(request.steps, chains, strict=True):
            frame = self._frame(step, params, reports)
            self._verify_step(step, chain, frame, reports)
            frames.append(frame)

        return self._verify_cross_step(FrameSequence(frames=frames), params, reports)

    # --- internals --------------------------------------------------------
    def _frame(
        self,
        step: ChallengeStepRequest,
        params: ChallengeParams,
        reports: list[StepReport],
    ) -> Frame:
        try:
            image = self._loader.load(step.image_base64, limits=params.limits)
        except InvalidImageError as exc:
            # No measurements exist yet, so this keeps the service-wide
            # 400 body shape; the label says which step was unreadable.
            raise InvalidImageError(f"{step.challenge}: {exc}") from exc

        try:
            detected = self._detector.detect_bgr(image)
        except FaceDetectionError as exc:
            reports.append(
                StepReport(
                    challenge=step.challenge,
                    ok=False,
                    measurements=dict(_EMPTY_MEASUREMENTS),
                )
            )
            raise ChallengeFailedError(
                report=ChallengeReport(steps=reports),
                failed_check=f"{step.challenge}.face_detection",
                cause=exc,
            ) from exc

        return Frame(
            image_bgr=image,
            detected=detected,
            metrics=self._metrics,
            scorer=self._scorer,
        )

    def _verify_step(
        self,
        step: ChallengeStepRequest,
        chain: list[FrameCheck],
        frame: Frame,
        reports: list[StepReport],
    ) -> None:
        for check in chain:
            try:
                check.verify(frame)
            except CHECK_FAILURES as exc:
                reports.append(
                    StepReport(
                        challenge=step.challenge,
                        ok=False,
                        measurements=self._measure(frame),
                    )
                )
                raise ChallengeFailedError(
                    report=ChallengeReport(steps=reports),
                    failed_check=f"{step.challenge}.{check.name}",
                    cause=exc,
                ) from exc
        reports.append(
            StepReport(
                challenge=step.challenge, ok=True, measurements=self._measure(frame)
            )
        )

    def _verify_cross_step(
        self,
        sequence: FrameSequence,
        params: ChallengeParams,
        reports: list[StepReport],
    ) -> ChallengeReport:
        report = ChallengeReport(
            steps=reports,
            scale_growth=sequence.scale_growth,
            inter_frame_distance=sequence.max_pairwise_distance,
        )
        for check in build_cross_step_chain(params):
            try:
                check.verify(sequence)
            except CHECK_FAILURES as exc:
                raise ChallengeFailedError(
                    report=report,
                    failed_check=f"cross_step.{check.name}",
                    cause=exc,
                ) from exc
        return report

    def _measure(self, frame: Frame) -> dict[str, float | None]:
        """Everything known about this frame, with None for the unavailable.

        Guarded rather than assumed: a check may have failed precisely
        because the crop was empty or the scorer was not loaded, and the
        report must still come back rather than raise a second time.
        """
        out: dict[str, float | None] = {
            "min_side_px": frame.min_side,
            "blur_variance": None,
            "brightness": None,
            "center_offset": frame.center_offset,
            "fill_ratio": frame.fill_ratio,
            "liveness_score": None,
        }
        if frame.crop.size:
            out["blur_variance"] = frame.metrics.laplacian_variance(frame.gray)
            out["brightness"] = frame.metrics.mean_brightness(frame.gray)
        if frame.scorer is not None and frame.scorer.ready():
            out["liveness_score"] = frame.liveness_score
        return out
