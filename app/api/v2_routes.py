import uuid

from fastapi import APIRouter, Depends

from app.api.routes import _decode_base64_image, _run_quality_and_liveness
from app.api.schemas import CheckGenderResponse, FaceIdGenderResponse, FaceImageRequest, UpdateGenderResponse
from app.config import Settings
from app.deps import gender_dep, liveness_dep, pipeline_dep, settings_dep, store_dep
from app.errors import DependencyUnavailableError, FaceNotFoundError

router = APIRouter()


def _ensure_gender_ready(gender) -> None:
    if not gender.ready():
        raise DependencyUnavailableError(
            "gender model not available "
            "(run scripts/download_gender_model.py)"
        )


@router.post("/v2/faces", response_model=FaceIdGenderResponse, status_code=201)
def enroll_face_v2(
    body: FaceImageRequest,
    settings: Settings = Depends(settings_dep),
    pipeline=Depends(pipeline_dep),
    store=Depends(store_dep),
    checker=Depends(liveness_dep),
    gender=Depends(gender_dep),
) -> FaceIdGenderResponse:
    """Enroll a face and return its male probability."""
    img = _decode_base64_image(body.image_base64, settings)
    detected = pipeline.detect_bgr(img)
    live_score = _run_quality_and_liveness(img, detected, body, settings, checker)
    _ensure_gender_ready(gender)
    male_probability = gender.score_male_bgr(img, bbox=detected.bbox)
    face_id = str(uuid.uuid4())
    store.upsert(face_id, detected.embedding)
    return FaceIdGenderResponse(
        face_id=face_id,
        liveness_score=live_score,
        is_male_gender_procent=male_probability,
    )


@router.post("/v2/faces/check", response_model=CheckGenderResponse)
def check_face_v2(
    body: FaceImageRequest,
    settings: Settings = Depends(settings_dep),
    pipeline=Depends(pipeline_dep),
    checker=Depends(liveness_dep),
    gender=Depends(gender_dep),
) -> CheckGenderResponse:
    """Preflight: same gates as enroll, no store write, plus gender probability."""
    img = _decode_base64_image(body.image_base64, settings)
    detected = pipeline.detect_bgr(img)
    live_score = _run_quality_and_liveness(img, detected, body, settings, checker)
    _ensure_gender_ready(gender)
    male_probability = gender.score_male_bgr(img, bbox=detected.bbox)
    return CheckGenderResponse(
        ok=True,
        liveness_score=live_score,
        is_male_gender_procent=male_probability,
    )


@router.put("/v2/faces/{face_id}", response_model=UpdateGenderResponse)
def update_face_v2(
    face_id: str,
    body: FaceImageRequest,
    settings: Settings = Depends(settings_dep),
    pipeline=Depends(pipeline_dep),
    store=Depends(store_dep),
    checker=Depends(liveness_dep),
    gender=Depends(gender_dep),
) -> UpdateGenderResponse:
    """Re-enroll an existing face and return its male probability."""
    if store.get(face_id) is None:
        raise FaceNotFoundError(f"face {face_id} not found")
    img = _decode_base64_image(body.image_base64, settings)
    detected = pipeline.detect_bgr(img)
    live_score = _run_quality_and_liveness(img, detected, body, settings, checker)
    _ensure_gender_ready(gender)
    male_probability = gender.score_male_bgr(img, bbox=detected.bbox)
    store.upsert(face_id, detected.embedding)
    return UpdateGenderResponse(
        face_id=face_id,
        updated=True,
        liveness_score=live_score,
        is_male_gender_procent=male_probability,
    )
