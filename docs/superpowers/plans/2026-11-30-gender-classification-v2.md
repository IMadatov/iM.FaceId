# Gender Classification `/v2` Endpoints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `POST /v2/faces` and `POST /v2/faces/check`, which behave exactly like their `/v1` counterparts but also return `is_male_gender_procent` — the probability the detected face is male — without changing `/v1` in any way.

**Architecture:** A `GenderScorer` port with an ONNX implementation running in its own session, beside the existing anti-spoofing checker, wired onto `app.state` in the lifespan and reached through a `gender_dep`. A new `app/api/v2_routes.py` router imports v1's gate helpers rather than copying them. The InsightFace recognition pack is untouched, so existing Qdrant vectors stay valid.

**Tech Stack:** Python 3.12, FastAPI, pydantic-settings, onnxruntime, OpenCV, insightface (for `face_align` only), pytest.

**Spec:** [docs/superpowers/specs/2026-11-30-gender-classification-v2-design.md](../specs/2026-11-30-gender-classification-v2-design.md)

## Global Constraints

- The response field name is exactly `is_male_gender_procent` — that spelling, including `procent`. External systems key off it.
- Its value is a fraction in `0.0`–`1.0`, **not** 0–100. Non-nullable on every 2xx.
- `/v1` behavior must not change: not response bodies, not request bodies, not latency, not which models load. The only v1-touching edits permitted in this plan are adding `gender_dep` to `app/deps.py`, appending two models to `app/api/schemas.py`, and including a new router in `create_app`.
- `app/api/routes.py` is **not** edited. v2 imports from it.
- `models/models/buffalo_sc/` gains no files. The gender weights live in `models/gender/`.
- `DetectedFace` ([app/domain/face.py](../../../app/domain/face.py)) gains no fields.
- Age is never exposed. The model emits it; discard it.
- No `web/` changes. The `/ui` app keeps calling `/v1`.
- Gender scoring runs after all existing gates and **before** `store.upsert`.
- Both the missing-model and runtime-scoring-failure cases answer 503 via `DependencyUnavailableError`.
- Python entrypoint for every command is `.venv/bin/python`.

## Review Focus

Input classes the spec implies that no task's happy path exercises. Each has its test assigned to the owning task.

1. **Inverted gender index** — returning `P(female)` under the male field name. Finite, in range, confident, wrong on every single request. Pinned by Task 3's oracle test (`test_gender_smoke.py`) and Task 2's `test_softmax_index_one_is_male`.
2. **Wrong preprocessing** (`swapRB`, mean/std, the 1.5 crop scale) — same failure signature as #1, invisible to synthetic-input tests. Pinned by Task 3's oracle test, which must fail when any one of them is perturbed.
3. **Scoring raises after a successful detect on `/v2/faces`** — would leave an orphan vector in Qdrant under a `face_id` the caller never received, which `groups/rebuild` would later cluster. Pinned by Task 5's `test_scoring_failure_leaves_store_empty`.
4. **Gender model absent while the rest of the service is healthy** — `/v2` must 503 while `/v1` still answers 2xx. Pinned by Task 5's `test_missing_scorer_503_on_v2_but_v1_still_works`.
5. **A probability exactly at `0.0` or `1.0`, or a saturated logit pair** — a clamp or an `assert 0 < p < 1` written casually would reject a legitimate confident answer. Pinned by Task 2's `test_saturated_logits_stay_in_range`.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `app/domain/ports/gender.py` | Create — `GenderScorer` protocol. |
| `app/infrastructure/pipeline/onnx_gender.py` | Create — real ONNX scorer + `load_gender_scorer` factory. |
| `app/infrastructure/pipeline/fake_gender.py` | Create — `FakeGenderScorer`, `UnavailableGenderScorer`. |
| `app/pipeline/onnx_gender.py`, `app/pipeline/fake_gender.py` | Create — re-export shims, matching the liveness pair. |
| `app/api/v2_routes.py` | Create — the two v2 routes. |
| `app/api/schemas.py` | Modify — append `FaceIdGenderResponse`, `CheckGenderResponse`. |
| `app/deps.py` | Modify — append `gender_dep`. |
| `app/config.py` | Modify — append `gender_model_path`. |
| `app/main.py` | Modify — load the scorer in the lifespan, fake it in testing, include the v2 router. |
| `scripts/download_gender_model.py` | Create — fetch + checksum the weights. |
| `Dockerfile`, `Dockerfile.gpu`, `docker-compose.yml` | Modify — download step and `GENDER_MODEL_PATH`. |
| `docs/CLIENT_API.md`, `README.md` | Modify — document the endpoints and the download. |

---

## Task 1: The port, the scorer contract, and the test doubles

Establishes the interface every later task codes against, with no model file involved.

**Files:**
- Create: `app/domain/ports/gender.py`
- Create: `app/infrastructure/pipeline/fake_gender.py`
- Create: `app/pipeline/fake_gender.py`
- Test: `tests/test_fake_gender.py`

**Interfaces:**
- Consumes: `DependencyUnavailableError` from `app.domain.errors`.
- Produces:
  - `GenderScorer` protocol: `ready() -> bool`, `score_male_bgr(image_bgr: np.ndarray, bbox: np.ndarray | None = None) -> float`. `bbox` is positional-or-keyword, matching `LivenessScorer`'s note in [app/domain/ports/liveness.py](../../../app/domain/ports/liveness.py).
  - `FakeGenderScorer(probability: float = 0.82, *, force_failure: bool = False)` — `ready()` returns `True`; `score_male_bgr` returns `probability`, or raises `DependencyUnavailableError` when `force_failure`.
  - `UnavailableGenderScorer()` — `ready()` returns `False`; `score_male_bgr` raises `DependencyUnavailableError`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fake_gender.py`:

```python
def test_fake_scorer_is_ready_and_returns_its_probability():
    s = FakeGenderScorer(probability=0.73)
    assert s.ready() is True
    assert s.score_male_bgr(np.zeros((10, 10, 3), np.uint8)) == pytest.approx(0.73)


def test_fake_scorer_force_failure_raises_dependency_unavailable():
    s = FakeGenderScorer(force_failure=True)
    with pytest.raises(DependencyUnavailableError):
        s.score_male_bgr(np.zeros((10, 10, 3), np.uint8))


def test_unavailable_scorer_is_not_ready_and_raises():
    s = UnavailableGenderScorer()
    assert s.ready() is False
    with pytest.raises(DependencyUnavailableError):
        s.score_male_bgr(np.zeros((10, 10, 3), np.uint8))


def test_both_doubles_satisfy_the_port():
    assert isinstance(FakeGenderScorer(), GenderScorer)
    assert isinstance(UnavailableGenderScorer(), GenderScorer)
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_fake_gender.py -v`
Expected: FAIL — `ModuleNotFoundError: app.domain.ports.gender`

- [ ] **Step 3: Implement the port in `app/domain/ports/gender.py`**

A `@runtime_checkable` `Protocol` with the two methods above. Mirror `liveness.py`'s file shape exactly, including the comment explaining why `bbox` is positional-or-keyword.

- [ ] **Step 4: Implement the doubles in `app/infrastructure/pipeline/fake_gender.py`, and the shim in `app/pipeline/fake_gender.py`**

The shim re-exports both names with an `__all__`, exactly as [app/pipeline/fake_liveness.py](../../../app/pipeline/fake_liveness.py) does.

- [ ] **Step 5: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_fake_gender.py -v`
Expected: PASS (4 tests)

- [ ] **Step 6: Commit**

```bash
git add app/domain/ports/gender.py app/infrastructure/pipeline/fake_gender.py app/pipeline/fake_gender.py tests/test_fake_gender.py
git commit -m "feat: add GenderScorer port and its test doubles"
```

---

## Task 2: The ONNX gender scorer

The real inference path. Preprocessing fidelity is the risk here; this task pins everything testable without the weights, and Task 3 pins the rest.

**Files:**
- Create: `app/infrastructure/pipeline/onnx_gender.py`
- Create: `app/pipeline/onnx_gender.py`
- Modify: `app/config.py` (append one setting)
- Test: `tests/test_onnx_gender_unit.py`

**Interfaces:**
- Consumes: `GenderScorer` from Task 1; `UnavailableGenderScorer` from `app.infrastructure.pipeline.fake_gender`.
- Produces:
  - `OnnxGenderScorer(model_path: str, *, providers: list[str] | None = None)` — satisfies `GenderScorer`.
  - `male_probability(pred: np.ndarray) -> float` — module-level, pure: takes the model's raw 3-value output, returns `P(male)`. Separated from the session so it is unit-testable without weights.
  - `load_gender_scorer(model_path: str, *, providers: list[str] | None = None) -> GenderScorer` — returns `OnnxGenderScorer`, or `UnavailableGenderScorer` when the file is missing or won't load. CUDA→CPU retry, structured exactly like `load_liveness_checker` ([app/infrastructure/pipeline/onnx_liveness.py:135](../../../app/infrastructure/pipeline/onnx_liveness.py)).
  - Setting `gender_model_path: str = "./models/gender/genderage.onnx"` on `Settings`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_onnx_gender_unit.py`:

```python
def test_softmax_index_one_is_male():
    # Upstream insightface: gender = argmax(pred[:2]), 1 == male.
    assert male_probability(np.array([0.0, 4.0, 25.0], np.float32)) > 0.9
    assert male_probability(np.array([4.0, 0.0, 25.0], np.float32)) < 0.1


def test_equal_logits_give_one_half():
    assert male_probability(np.array([1.0, 1.0, 30.0], np.float32)) == pytest.approx(0.5)


def test_saturated_logits_stay_in_range():
    # A confident answer must not be clamped away or rejected.
    p = male_probability(np.array([-400.0, 400.0, 20.0], np.float32))
    assert 0.0 <= p <= 1.0
    assert p > 0.99


def test_non_finite_output_raises_dependency_unavailable():
    with pytest.raises(DependencyUnavailableError):
        male_probability(np.array([np.nan, 1.0, 20.0], np.float32))


def test_wrong_shape_output_raises_dependency_unavailable():
    with pytest.raises(DependencyUnavailableError):
        male_probability(np.array([1.0], np.float32))


def test_load_gender_scorer_returns_unavailable_when_file_missing(tmp_path):
    scorer = load_gender_scorer(str(tmp_path / "nope.onnx"))
    assert scorer.ready() is False


def test_default_gender_model_path():
    assert Settings().gender_model_path == "./models/gender/genderage.onnx"
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_onnx_gender_unit.py -v`
Expected: FAIL — `ModuleNotFoundError: app.infrastructure.pipeline.onnx_gender`

- [ ] **Step 3: Append `gender_model_path` to `Settings` in `app/config.py`**

Place it next to the other model paths, after `liveness_model_path`.

- [ ] **Step 4: Implement `male_probability`, `OnnxGenderScorer`, and `load_gender_scorer`**

`male_probability` validates shape `(3,)` and finiteness — raising `DependencyUnavailableError` with a message naming the actual shape — then softmaxes `pred[:2]` and returns index `1` as a `float`. Reuse `_softmax` from `onnx_liveness.py` (it already subtracts the max, which is what makes the saturated-logits test pass) by importing it rather than redefining it.

`OnnxGenderScorer.score_male_bgr` must reproduce upstream `insightface/model_zoo/attribute.py` preprocessing exactly. These values are the contract:

```python
# crop: insightface.utils.face_align.transform(center, size, scale, rotate=0)
#   center = bbox centre, size = 96, scale = 96 / (max(w, h) * 1.5)
# blob:   cv2.dnn.blobFromImage(aimg, 1.0 / 128.0, (96, 96),
#                               (127.5, 127.5, 127.5), swapRB=True)
```

`__init__` asserts the loaded session's input shape is `(1, 3, 96, 96)` and raises on mismatch, so a wrong model file fails at load rather than returning plausible numbers forever. When `bbox` is `None`, treat the whole frame as the box.

- [ ] **Step 5: Create the shim `app/pipeline/onnx_gender.py`**

Re-export `OnnxGenderScorer` and `load_gender_scorer`, matching `app/pipeline/onnx_liveness.py`.

- [ ] **Step 6: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_onnx_gender_unit.py tests/test_config.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add app/infrastructure/pipeline/onnx_gender.py app/pipeline/onnx_gender.py app/config.py tests/test_onnx_gender_unit.py
git commit -m "feat: add ONNX gender scorer with upstream-matching preprocessing"
```

---

## Task 3: Download script and the real-weights oracle test

Task 2's tests prove the softmax. They cannot prove the crop. This task gets the weights and checks our answer against upstream's own, which is the only cheap way to catch an inverted index or a wrong `swapRB`.

**Files:**
- Create: `scripts/download_gender_model.py`
- Create: `tests/test_gender_smoke.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `OnnxGenderScorer` from Task 2.
- Produces: `models/gender/genderage.onnx` on disk; a `GENDER_MODEL_URL` env override; a pinned `EXPECTED_SHA256` constant in the script.

- [ ] **Step 1: Write the download script**

Copy [scripts/download_liveness_model.py](../../../scripts/download_liveness_model.py)'s structure: `MODEL_DIR` env (default `./models`), output `models/gender/genderage.onnx`, `GENDER_MODEL_URL` override, print source and destination.

Add what the liveness script does not have: after download, compute SHA-256 and compare against a module-level `EXPECTED_SHA256`; on mismatch, delete the file and `raise SystemExit` naming both digests. A wrong-but-loadable gender model never crashes — it just lies — so this check is the difference between a loud failure and a silent one.

Pick a mirror serving `buffalo_l`'s or `antelopev2`'s `genderage.onnx`. Record the chosen URL and the digest you measured in the script.

- [ ] **Step 2: Run it and verify the file lands**

Run: `.venv/bin/python scripts/download_gender_model.py`
Expected: the script prints the destination; `ls -l models/gender/genderage.onnx` shows a non-empty file. Re-running succeeds (checksum matches).

- [ ] **Step 3: Confirm the checksum guard actually fires**

Corrupt the file (`printf x >> models/gender/genderage.onnx`), re-run the script's verification path, and confirm it exits non-zero naming the mismatch. Then re-download cleanly.

- [ ] **Step 4: Write the oracle test**

In `tests/test_gender_smoke.py`, gated exactly as [tests/test_insightface_smoke.py](../../../tests/test_insightface_smoke.py) gates:

```python
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_GENDER_SMOKE") != "1",
    reason="set RUN_GENDER_SMOKE=1 with models downloaded",
)
```

Then one test that, for each sample face, runs the real `OnnxGenderScorer` and upstream's own `Attribute` model on the same image, and asserts the two agree:

```python
def test_our_probability_agrees_with_upstream_label():
    # Upstream is the oracle: it does the same crop and takes argmax(pred[:2]).
    # Agreement pins preprocessing fidelity AND index orientation together,
    # with no ground-truth labels of our own.
    for img in _sample_faces():
        ours = scorer.score_male_bgr(img, bbox=_bbox(img))
        assert (ours > 0.5) == bool(_upstream_gender(img) == 1)
```

`_sample_faces()` loads real face images from a directory the test skips on if absent — `tests/synthetic_face.py`'s projected landmark model drives the planarity maths, not a gender CNN, so it will not produce a meaningful signal here. Keep the images out of git.

- [ ] **Step 5: Run the oracle test**

Run: `RUN_GENDER_SMOKE=1 .venv/bin/python -m pytest tests/test_gender_smoke.py -v`
Expected: PASS

- [ ] **Step 6: Prove the test has teeth**

This is the step that justifies the task. Perturb each of these, one at a time, in `onnx_gender.py`, and confirm the oracle test **fails** each time; revert after each:

1. `swapRB=True` → `False`
2. `1.0 / 128.0` → `1.0 / 255.0`
3. the `1.5` crop expansion → `1.0`
4. the returned softmax index `1` → `0`

If any perturbation still passes, the test is not pinning what it claims and must be strengthened (more samples, or samples with less extreme gender signal) before moving on.

- [ ] **Step 7: Document the download in `README.md`**

Add the command beside the existing two model-download commands, with a line saying `/v2` endpoints return 503 without it.

- [ ] **Step 8: Commit**

```bash
git add scripts/download_gender_model.py tests/test_gender_smoke.py README.md
git commit -m "feat: add gender model download with pinned checksum and oracle smoke test"
```

---

## Task 4: Response schemas and the v2 router

**Files:**
- Create: `app/api/v2_routes.py`
- Modify: `app/api/schemas.py` (append two models)
- Modify: `app/deps.py` (append `gender_dep`)
- Modify: `app/main.py` (fake scorer in `testing`, include the router)
- Test: `tests/test_api_faces_v2.py`

**Interfaces:**
- Consumes: `GenderScorer` (Task 1), `FakeGenderScorer` (Task 1); from `app.api.routes` — `_decode_base64_image`, `_run_quality_and_liveness`.
- Produces:
  - `FaceIdGenderResponse(face_id: str, liveness_score: float | None = None, is_male_gender_procent: float)`
  - `CheckGenderResponse(ok: bool = True, liveness_score: float | None = None, is_male_gender_procent: float)`
  - `gender_dep(request: Request)` — returns `request.app.state.gender`, raising `DependencyUnavailableError("gender scorer not configured")` when absent. Exactly `liveness_dep`'s shape.
  - `router` in `app/api/v2_routes.py`, included in `create_app` after the v1 router.

- [ ] **Step 1: Write the failing tests**

In `tests/test_api_faces_v2.py`. Reuse `tests/test_api_faces.py`'s `_client()`, `_override_settings()`, `_img_bytes()`, `_textured_img_bytes()`, `_blurry_img_bytes()` helpers by importing them.

```python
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


@pytest.mark.parametrize("path", ["/v2/faces", "/v2/faces/check"])
def test_v2_rejects_what_v1_rejects(path):
    # no face -> 422, bad base64 -> 400, multiple faces -> 422
    ...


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


def test_v1_responses_have_no_gender_field():
    client = _client()
    client.app.state.gender = FakeGenderScorer()
    r = client.post("/v1/faces", json={"image_base64": _b64(_img_bytes())})
    assert "is_male_gender_procent" not in r.json()
```

Fill in the `test_v2_rejects_what_v1_rejects` body from `tests/test_api_faces.py`'s equivalent v1 cases, asserting the same status codes.

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_api_faces_v2.py -v`
Expected: FAIL — 404 on `/v2/faces` (no such route)

- [ ] **Step 3: Append the two response models to `app/api/schemas.py`**

At the end of the file. `is_male_gender_procent` is a required `float` — no default, so a route that forgets it fails loudly rather than shipping a zero.

- [ ] **Step 4: Append `gender_dep` to `app/deps.py`**

- [ ] **Step 5: Implement the two routes in `app/api/v2_routes.py`**

`router = APIRouter()`. Both routes take the same `FaceImageRequest` body and the same `Depends` set as their v1 twins, plus `gender=Depends(gender_dep)`.

Each route, in this order — the ordering is a correctness requirement, see Review Focus #3:

1. `_decode_base64_image(body.image_base64, settings)`
2. `pipeline.detect_bgr(img)`
3. `_run_quality_and_liveness(img, detected, body, settings, checker)`
4. raise `DependencyUnavailableError` naming `scripts/download_gender_model.py` if `not gender.ready()` — mirroring `_maybe_liveness` ([app/api/routes.py:105](../../../app/api/routes.py))
5. `gender.score_male_bgr(img, bbox=detected.bbox)`
6. **only then** `store.upsert` (enroll only)
7. build the response

Import the three helpers from `app.api.routes`; do not copy them, or a future gate change will drift between versions.

- [ ] **Step 6: Wire it in `app/main.py`**

In `create_app`: `app.state.gender = FakeGenderScorer()` in the `testing` branch beside `FakeLivenessChecker()`, and `app.include_router(v2_router)` after the existing routers.

- [ ] **Step 7: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_api_faces_v2.py -v`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add app/api/v2_routes.py app/api/schemas.py app/deps.py app/main.py tests/test_api_faces_v2.py
git commit -m "feat: add POST /v2/faces and /v2/faces/check returning male probability"
```

---

## Task 5: Failure paths — missing model and runtime scoring errors

The two cases where there is no honest 2xx. Both are in Review Focus; both get assertions.

**Files:**
- Modify: `app/main.py` (lifespan load + boot warning)
- Test: `tests/test_api_faces_v2.py` (append), `tests/test_production_wiring.py` (append)

**Interfaces:**
- Consumes: `load_gender_scorer` (Task 2), `FakeGenderScorer(force_failure=True)` and `UnavailableGenderScorer` (Task 1).
- Produces: `app.state.gender` populated by `_production_lifespan`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_api_faces_v2.py`:

```python
def test_missing_scorer_503_on_v2_but_v1_still_works():
    client = _client()
    client.app.state.gender = UnavailableGenderScorer()
    payload = {"image_base64": _b64(_img_bytes())}
    assert client.post("/v2/faces", json=payload).status_code == 503
    assert client.post("/v2/faces/check", json=payload).status_code == 503
    assert client.post("/v1/faces", json=payload).status_code == 201


def test_missing_scorer_message_names_the_download_script():
    client = _client()
    client.app.state.gender = UnavailableGenderScorer()
    r = client.post("/v2/faces", json={"image_base64": _b64(_img_bytes())})
    assert "download_gender_model" in r.json()["detail"]


def test_scoring_failure_leaves_store_empty():
    # An orphan vector under a face_id the caller never got would later be
    # clustered by groups/rebuild. Scoring must run before the upsert.
    client = _client()
    client.app.state.gender = FakeGenderScorer(force_failure=True)
    r = client.post("/v2/faces", json={"image_base64": _b64(_img_bytes())})
    assert r.status_code == 503
    assert client.get("/v1/faces/count").json()["count"] == 0


def test_unconfigured_scorer_503s():
    client = _client()
    client.app.state.gender = None
    r = client.post("/v2/faces", json={"image_base64": _b64(_img_bytes())})
    assert r.status_code == 503
```

Append to `tests/test_production_wiring.py`, following whatever pattern that file already uses for the liveness checker: a test that `_production_lifespan` sets `app.state.gender` and logs a warning naming the download script when `ready()` is false.

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_api_faces_v2.py tests/test_production_wiring.py -v`
Expected: FAIL — the 503 tests fail (500 or 201), and `app.state.gender` is unset in the lifespan.

- [ ] **Step 3: Load the scorer in `_production_lifespan`**

After the existing `app.state.liveness` block in `app/main.py`: call `load_gender_scorer(settings.gender_model_path, providers=resolved.providers)`, assign to `app.state.gender`, and `logger.warning` when `not ready()` — same wording shape as the liveness warning, naming `python scripts/download_gender_model.py` and saying `/v2` requests will return 503.

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_api_faces_v2.py tests/test_production_wiring.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/main.py tests/test_api_faces_v2.py tests/test_production_wiring.py
git commit -m "feat: 503 on /v2 when the gender model is missing or scoring fails"
```

---

## Task 6: Pinned contracts — OpenAPI baseline and Docker

The baseline diff is the proof that `/v1` did not move. Review it by eye; that is the deliverable, not the regeneration.

**Files:**
- Modify: `tests/contract/openapi_baseline.json` (regenerate)
- Modify: `Dockerfile`, `Dockerfile.gpu`, `docker-compose.yml`
- Test: `tests/test_docker_contract.py` (append assertions)

- [ ] **Step 1: Run the contract test and read the failure**

Run: `.venv/bin/python -m pytest tests/test_openapi_contract.py -v`
Expected: FAIL — the two new paths and two new component schemas are absent from the baseline. **This failure is the point.** Confirm the diff names only `POST /v2/faces`, `POST /v2/faces/check`, `FaceIdGenderResponse` and `CheckGenderResponse`. If it reports any change to one of the 14 existing paths or to an existing schema, stop and fix the route — something leaked into v1.

- [ ] **Step 2: Regenerate the baseline**

```bash
.venv/bin/python - <<'PY'
import json, pathlib
from app.main import create_app
spec = create_app(testing=True).openapi()
pathlib.Path("tests/contract/openapi_baseline.json").write_text(
    json.dumps(spec, indent=2, sort_keys=True)
)
print(len(spec["paths"]), "paths")
PY
```

Expected: `16 paths` (14 existing + 2 new).

- [ ] **Step 3: Review the baseline diff by eye**

Run: `git diff tests/contract/openapi_baseline.json | grep '^-' | head -40`
Confirm the removed lines are only re-indentation or key reordering — never a changed existing operation or schema.

- [ ] **Step 4: Write the failing Docker assertions**

Append to `tests/test_docker_contract.py`, in the style of the existing assertions there: `scripts/download_gender_model.py` present in both `Dockerfile` and `Dockerfile.gpu`; its download before `COPY app`; and `GENDER_MODEL_PATH` set to `/app/models/gender/genderage.onnx` in `docker-compose.yml` for **both** the `api` and `api-gpu` services (accept the `:` and `=` forms, as the `LIVENESS_MODEL_PATH` assertion does).

- [ ] **Step 5: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_docker_contract.py -v`
Expected: FAIL on the new assertions.

- [ ] **Step 6: Edit the three deployment files**

Add the script to the existing `COPY scripts/...` line and `&& python scripts/download_gender_model.py` to the existing `RUN` in both Dockerfiles — inside the pre-`COPY app` layer, so code edits still don't re-download. Add `GENDER_MODEL_PATH: /app/models/gender/genderage.onnx` to both compose services beside `LIVENESS_MODEL_PATH`.

- [ ] **Step 7: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add tests/contract/openapi_baseline.json tests/test_docker_contract.py Dockerfile Dockerfile.gpu docker-compose.yml
git commit -m "chore: pin /v2 in the OpenAPI baseline and bake the gender model into the images"
```

---

## Task 7: Client documentation

`tests/test_client_api_doc.py` enforces backticked field names for liveness models. The same discipline applies here.

**Files:**
- Modify: `docs/CLIENT_API.md`
- Test: `tests/test_client_api_doc.py` (append)

- [ ] **Step 1: Write the failing test**

Append, mirroring the existing `test_client_api_documents_every_liveness_field`:

```python
def test_client_api_documents_every_v2_gender_field():
    text = (ROOT / "docs" / "CLIENT_API.md").read_text(encoding="utf-8")
    for name in (*FaceIdGenderResponse.model_fields, *CheckGenderResponse.model_fields):
        assert f"`{name}`" in text, f"CLIENT_API.md does not mention `{name}`"
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_client_api_doc.py -v`
Expected: FAIL — `is_male_gender_procent` is undocumented.

- [ ] **Step 3: Write the `/v2` section of `docs/CLIENT_API.md`**

Following the file's existing layout. It must state, explicitly:

- `is_male_gender_procent` is a fraction in `0.0`–`1.0`, not a percentage, despite the name. `0.7` means 70% likely male.
- The service returns a probability only. It applies no threshold and assigns no label — the caller decides.
- The request body is identical to `/v1`; only the response differs.
- The probability is **not** quality-gated unless the request sets `liveness: true`, because `/v2` mirrors `/v1`'s gating exactly. Without it, a blurred or tiny face still returns a confident number.
- `/v2` returns 503 when the gender model is not installed; `/v1` is unaffected.
- `/v1` is unchanged and not deprecated.

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_client_api_doc.py -v`
Expected: PASS

- [ ] **Step 5: Final full suite, lint, and graph refresh**

Run: `.venv/bin/python -m pytest -q` then `.venv/bin/python -m ruff check .` (or whatever `pyproject.toml` configures) then `graphify update .`
Expected: suite green, lint clean.

- [ ] **Step 6: Commit**

```bash
git add docs/CLIENT_API.md tests/test_client_api_doc.py graphify-out
git commit -m "docs: document the /v2 gender endpoints and their scale"
```

---

## Self-Review Notes

**Spec coverage:** every spec section maps to a task — port and doubles (1), scorer and preprocessing (2), download/checksum/oracle (3), schemas and routes with the upsert ordering (4), both 503 paths (5), OpenAPI and Docker contracts plus `GENDER_MODEL_PATH` (6), `CLIENT_API.md` and the garbage-in disclosure (7). The UI non-goal needs no task by definition; the "age discarded" constraint is covered by Task 4's exact response models and Task 6's schema baseline.

**Naming consistency:** `score_male_bgr` and `male_probability` are used with those names in Tasks 1, 2, 3, 4 and 5. `gender_dep`, `app.state.gender`, `gender_model_path`, `GENDER_MODEL_PATH`, `is_male_gender_procent` and `RUN_GENDER_SMOKE` each appear in one spelling throughout.

**Open to the builder:** the download URL and its measured digest; whether to import upstream `face_align` or inline the affine; the sample-face source for the oracle test; `app/domain/ports/__init__.py` export, following the neighbours.
