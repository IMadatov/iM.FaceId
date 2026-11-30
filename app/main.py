from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.challenge_routes import challenge_failed_handler
from app.api.challenge_routes import router as challenge_router
from app.api.routes import router
from app.api.v2_routes import router as v2_router
from sqlalchemy import update

from app.application.errors import ChallengeFailedError
from app.db.models import GroupRun, GroupRunStatus
from app.db.session import create_db_engine, init_db, make_session_factory
from app.domain.errors import FaceFramingError
from app.errors import (
    DependencyUnavailableError,
    FaceDetectionError,
    FaceNotFoundError,
    ImageQualityError,
    InvalidImageError,
    LivenessFailedError,
)
from app.jobs.group_rebuild import GroupRebuildService

if TYPE_CHECKING:
    from app.pipeline.device import ResolvedDevice
    from app.pipeline.onnx_insightface import InsightFacePipeline


logger = logging.getLogger(__name__)


def build_insightface_with_fallback(
    settings, resolved: ResolvedDevice
) -> tuple[InsightFacePipeline, ResolvedDevice]:
    from app.pipeline.device import ResolvedDevice
    from app.pipeline.onnx_insightface import InsightFacePipeline

    try:
        pipe = InsightFacePipeline(
            settings.model_dir,
            embedding_dim=settings.embedding_dim,
            providers=resolved.providers,
            ctx_id=resolved.ctx_id,
        )
        return pipe, resolved
    except Exception as exc:
        if resolved.effective != "cuda":
            raise
        logger.warning(
            "CUDA InsightFace init failed (%s); falling back to CPU", exc
        )
        cpu = ResolvedDevice(
            requested=resolved.requested,
            effective="cpu",
            providers=["CPUExecutionProvider"],
            ctx_id=-1,
            fallback_reason=f"InsightFace CUDA init failed: {exc}",
        )
        pipe = InsightFacePipeline(
            settings.model_dir,
            embedding_dim=settings.embedding_dim,
            providers=cpu.providers,
            ctx_id=cpu.ctx_id,
        )
        return pipe, cpu


async def _validation_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Return pydantic's error list with `input` and `ctx` stripped.

    Pydantic attaches the entire validated input to each error (and any
    extra context) so the default FastAPI handler echoes request bodies
    back verbatim. Every image request field is biometric PII, this
    service has no authentication layer, and error bodies get captured by
    gateways and APM exactly like logs — so no image data may appear here.
    `loc`, `msg`, and `type` are preserved; that is the documented client
    contract (clients branch on the type of `detail`), and nothing depends
    on `input` or `ctx`.
    """
    if not isinstance(exc, RequestValidationError):
        raise exc
    errors = [
        {k: v for k, v in error.items() if k not in ("input", "ctx")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


def _register_exception_handlers(app: FastAPI) -> None:
    mapping = {
        InvalidImageError: 400,
        FaceNotFoundError: 404,
        FaceDetectionError: 422,
        ImageQualityError: 422,
        LivenessFailedError: 422,
        FaceFramingError: 422,
        DependencyUnavailableError: 503,
    }
    for exc_type, status in mapping.items():
        def handler(request: Request, exc: Exception, _status: int = status):
            return JSONResponse(status_code=_status, content={"detail": str(exc)})

        app.add_exception_handler(exc_type, handler)


def _configure_logging(level: str) -> None:
    """Give the root logger a handler so logger.info() actually appears.

    Nothing else in this codebase configures logging. uvicorn sets up its
    own uvicorn.* loggers but leaves the root logger at WARNING with no
    handlers, so every logger.info() here is discarded -- including the
    per-request challenge line that docs/LIVENESS_API.md's tuning workflow
    collects. Verified in the container before this existed: root level
    WARNING, root handlers [].

    Deliberately without force=True. If an operator supplies uvicorn
    --log-config, root already has handlers and basicConfig becomes a no-op
    rather than clobbering their configuration.
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _wire_database(app: FastAPI, database_url: str) -> None:
    engine = create_db_engine(database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.group_rebuild = GroupRebuildService(session_factory)

    # Mark interrupted runs so a restart cannot block rebuild forever.
    session = session_factory()
    try:
        session.execute(
            update(GroupRun)
            .where(GroupRun.status.in_((GroupRunStatus.pending, GroupRunStatus.running)))
            .values(status=GroupRunStatus.failed, error="interrupted by process restart")
        )
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@asynccontextmanager
async def _production_lifespan(app: FastAPI):
    # Fail fast with a clear message: the service is useless without models and Qdrant.
    from app.config import get_settings
    from app.pipeline.device import resolve_face_device
    from app.store.qdrant import QdrantFaceStore

    settings = get_settings()
    # Before the first logger call below, so these lines are not discarded.
    # Lives here and not in create_app: create_app(testing=True) runs in every
    # test, and `app = create_app()` runs at import, so configuring there would
    # mutate global logging state during the suite.
    _configure_logging(settings.log_level)
    try:
        resolved = resolve_face_device(settings.face_device)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    logger.info(
        "face device requested=%s effective=%s fallback=%s",
        resolved.requested,
        resolved.effective,
        resolved.fallback_reason,
    )
    if resolved.fallback_reason:
        logger.warning(
            "FACE_DEVICE fallback requested=%s effective=%s reason=%s",
            resolved.requested,
            resolved.effective,
            resolved.fallback_reason,
        )
    try:
        app.state.pipeline, resolved = build_insightface_with_fallback(
            settings, resolved
        )
    except Exception as exc:
        logger.error(
            "Failed to load InsightFace models from %r (run scripts/download_models.py): %s",
            settings.model_dir,
            exc,
        )
        raise RuntimeError(
            f"InsightFace pipeline init failed (model_dir={settings.model_dir!r}): {exc}"
        ) from exc
    try:
        app.state.store = QdrantFaceStore.from_settings(settings)
    except Exception as exc:
        logger.error("Failed to connect to Qdrant at %s: %s", settings.qdrant_url, exc)
        raise RuntimeError(
            f"Qdrant store init failed (url={settings.qdrant_url!r}): {exc}"
        ) from exc
    try:
        _wire_database(app, settings.database_url)
    except Exception as exc:
        logger.error("Failed to connect to database at %s: %s", settings.database_url, exc)
        raise RuntimeError(
            f"Database init failed (url={settings.database_url!r}): {exc}"
        ) from exc
    from app.pipeline.onnx_gender import load_gender_scorer
    from app.pipeline.onnx_liveness import load_liveness_checker

    app.state.liveness = load_liveness_checker(
        settings.liveness_model_path,
        crop_scale=settings.liveness_crop_scale,
        providers=resolved.providers,
    )
    if not app.state.liveness.ready():
        logger.warning(
            "Liveness model not loaded from %r — requests with liveness=true will return 503. "
            "Run: python scripts/download_liveness_model.py",
            settings.liveness_model_path,
        )
    app.state.gender = load_gender_scorer(
        settings.gender_model_path,
        providers=resolved.providers,
    )
    if not app.state.gender.ready():
        logger.warning(
            "Gender model not loaded from %r — /v2 requests will return 503. "
            "Run: python scripts/download_gender_model.py",
            settings.gender_model_path,
        )
    yield


def _mount_web_ui(app: FastAPI, *, enabled: bool, dist: str) -> None:
    """Serve the built Angular app under /ui, behind WEB_UI_ENABLED.

    A mount, not a router: mounts do not appear in openapi.json, so turning
    this on can never change the pinned API contract. A missing dist
    directory is not a startup error -- a flag typo must never stop the
    API from serving its actual job -- so we just warn and skip the mount.
    """
    if not enabled:
        return
    if not Path(dist).is_dir():
        logger.warning(
            "WEB_UI_ENABLED is true but %r does not exist; not mounting /ui. "
            "Build the UI with: npm run build --prefix web",
            dist,
        )
        return
    app.mount("/ui", StaticFiles(directory=dist, html=True), name="web-ui")


def create_app(*, testing: bool = False) -> FastAPI:
    app = FastAPI(
        title="iM.FaceId",
        version="0.1.0",
        lifespan=None if testing else _production_lifespan,
    )
    app.state.testing = testing
    if testing:
        from app.pipeline.fake import FakeFacePipeline
        from app.pipeline.fake_gender import FakeGenderScorer
        from app.pipeline.fake_liveness import FakeLivenessChecker
        from app.store.memory import MemoryFaceStore

        app.state.pipeline = FakeFacePipeline()
        app.state.store = MemoryFaceStore()
        app.state.liveness = FakeLivenessChecker()
        app.state.gender = FakeGenderScorer()
        _wire_database(app, "sqlite+pysqlite:///:memory:")
    _register_exception_handlers(app)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_exception_handler(ChallengeFailedError, challenge_failed_handler)
    app.include_router(router)
    app.include_router(challenge_router)
    app.include_router(v2_router)
    from app.config import get_settings

    settings = get_settings()
    _mount_web_ui(app, enabled=settings.web_ui_enabled, dist=settings.web_ui_dist)
    return app

app = create_app()
