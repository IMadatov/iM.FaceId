import base64

import pytest

from app.pipeline.fake import FakeFacePipeline
from app.pipeline.fake_gender import FakeGenderScorer, UnavailableGenderScorer
from app.main import create_app
from app.store.memory import MemoryFaceStore
from fastapi.testclient import TestClient
from tests.test_api_faces import (
    _blurry_img_bytes,
    _client,
    _img_bytes,
    _override_settings,
    _textured_img_bytes,
)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_v2_enroll_returns_face_id_and_male_probability():
    client = _client()
    client.app.state.gender = FakeGenderScorer(probability=0.73)
    r = client.post("/v2/faces", json={"image_base64": _b64(_img_bytes())})
    assert r.status_code == 201
    body = r.json()
    assert body["is_male_gender_procent"] == pytest.approx(0.73)
    assert body["liveness_score"] is None
    assert client.get(f"/v1/faces/{body['face_id']}").status_code == 200


def test_v2_check_returns_probability_and_writes_nothing():
    client = _client()
    client.app.state.gender = FakeGenderScorer(probability=0.31)
    r = client.post("/v2/faces/check", json={"image_base64": _b64(_img_bytes())})
    assert r.status_code == 200
    assert r.json() == {"ok": True, "liveness_score": None,
                        "is_male_gender_procent": pytest.approx(0.31)}
    assert client.get("/v1/faces/count").json()["count"] == 0


def test_probability_is_a_fraction_not_a_percent():
    # Guards the one mistake that is unfixable later: every consumer's
    # threshold would be wrong by 100x and the body would still look fine.
    client = _client()
    client.app.state.gender = FakeGenderScorer(probability=0.73)
    r = client.post("/v2/faces", json={"image_base64": _b64(_img_bytes())})
    assert 0.0 <= r.json()["is_male_gender_procent"] <= 1.0


def test_v2_update_returns_probability_and_rebinds_the_embedding():
    client = _client()
    client.app.state.gender = FakeGenderScorer(probability=0.64)
    face_id = client.post(
        "/v2/faces", json={"image_base64": _b64(_img_bytes())}
    ).json()["face_id"]

    r = client.put(
        f"/v2/faces/{face_id}", json={"image_base64": _b64(_img_bytes(120))}
    )
    assert r.status_code == 200
    assert r.json() == {"face_id": face_id, "updated": True, "liveness_score": None,
                        "is_male_gender_procent": pytest.approx(0.64)}
    # An update must rebind, never enroll a second face.
    assert client.get("/v1/faces/count").json()["count"] == 1


def test_v2_update_unknown_face_is_404_and_does_not_enroll():
    # The dangerous failure is upsert-on-missing: a PUT to a typo'd id would
    # silently create a face the caller never asked to enroll.
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    r = client.put(
        "/v2/faces/no-such-id", json={"image_base64": _b64(_img_bytes())}
    )
    assert r.status_code == 404
    assert client.get("/v1/faces/count").json()["count"] == 0


def test_v2_update_503_when_gender_model_missing_and_embedding_untouched():
    # _ensure_gender_ready runs before the upsert, so a modelless deployment
    # must not half-apply the update.
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    face_id = client.post(
        "/v2/faces", json={"image_base64": _b64(_img_bytes())}
    ).json()["face_id"]

    client.app.state.gender = UnavailableGenderScorer()
    r = client.put(
        f"/v2/faces/{face_id}", json={"image_base64": _b64(_img_bytes(120))}
    )
    assert r.status_code == 503
    assert client.get(f"/v1/faces/{face_id}").status_code == 200


def test_v1_update_response_has_no_gender_field():
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    face_id = client.post(
        "/v1/faces", json={"image_base64": _b64(_img_bytes())}
    ).json()["face_id"]
    r = client.put(
        f"/v1/faces/{face_id}", json={"image_base64": _b64(_img_bytes(120))}
    )
    assert r.status_code == 200
    assert "is_male_gender_procent" not in r.json()


@pytest.mark.parametrize("path", ["/v2/faces", "/v2/faces/check"])
def test_v2_rejects_what_v1_rejects(path):
    # no face -> 422, bad base64 -> 400, multiple faces -> 422
    client = _client()
    client.app.state.gender = FakeGenderScorer()

    r = client.post(path, json={"image_base64": _b64(_img_bytes(0))})
    assert r.status_code == 422

    r = client.post(path, json={"image_base64": _b64(b"not-an-image")})
    assert r.status_code == 400

    app = create_app(testing=True)
    app.state.pipeline = FakeFacePipeline(faces_count=2)
    app.state.store = MemoryFaceStore()
    app.state.gender = FakeGenderScorer()
    multi_client = TestClient(app)
    r = multi_client.post(path, json={"image_base64": _b64(_img_bytes(120))})
    assert r.status_code == 422


def test_v2_enforces_blur_gate_only_when_liveness_requested():
    # Mirrors v1 deliberately: the default request has no quality floor.
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    blurry = {"image_base64": _b64(_blurry_img_bytes())}
    assert client.post("/v2/faces/check", json=blurry).status_code == 200
    assert client.post(
        "/v2/faces/check", json={**blurry, "liveness": True}
    ).status_code == 422


def test_v2_returns_liveness_score_when_requested():
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    r = client.post("/v2/faces/check", json={
        "image_base64": _b64(_textured_img_bytes()), "liveness": True})
    assert r.status_code == 200
    assert r.json()["liveness_score"] is not None


def test_v2_request_body_rejects_unknown_fields():
    # FaceImageRequest is extra="forbid"; v2 must inherit that, not relax it.
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    r = client.post("/v2/faces", json={
        "image_base64": _b64(_img_bytes()), "gender": True})
    assert r.status_code == 422


def test_v2_update_rejects_what_v1_rejects():
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    face_id = client.post(
        "/v2/faces", json={"image_base64": _b64(_img_bytes())}
    ).json()["face_id"]
    path = f"/v2/faces/{face_id}"

    assert client.put(
        path, json={"image_base64": _b64(_img_bytes(0))}
    ).status_code == 422
    assert client.put(
        path, json={"image_base64": _b64(b"not-an-image")}
    ).status_code == 400
    assert client.put(
        path, json={"image_base64": _b64(_img_bytes()), "gender": True}
    ).status_code == 422
    assert client.put(
        path, json={"image_base64": _b64(_blurry_img_bytes()), "liveness": True}
    ).status_code == 422


def test_v1_responses_have_no_gender_field():
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    r = client.post("/v1/faces", json={"image_base64": _b64(_img_bytes())})
    assert "is_male_gender_procent" not in r.json()
