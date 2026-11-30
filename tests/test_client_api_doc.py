from pathlib import Path

from app.api.schemas import FaceLivenessRequest, LivenessResponse, FaceIdGenderResponse, CheckGenderResponse

ROOT = Path(__file__).resolve().parents[1]


def test_client_api_documents_every_liveness_field():
    text = (ROOT / "docs" / "CLIENT_API.md").read_text(encoding="utf-8")
    for name in (*FaceLivenessRequest.model_fields, *LivenessResponse.model_fields):
        # Backticked form only. A bare `name in text` is near-vacuous for
        # short fields -- LivenessResponse.ok would match "look", "token",
        # and so on, so the test would pass against an undocumented field.
        assert f"`{name}`" in text, f"CLIENT_API.md does not mention `{name}`"


def test_client_api_documents_every_v2_gender_field():
    text = (ROOT / "docs" / "CLIENT_API.md").read_text(encoding="utf-8")
    for name in (*FaceIdGenderResponse.model_fields, *CheckGenderResponse.model_fields):
        assert f"`{name}`" in text, f"CLIENT_API.md does not mention `{name}`"
