# Challenge-Response Liveness Endpoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a stateless `POST /v1/faces/liveness/challenge` endpoint that verifies a MyID-style two-step flow — one frame with the face framed far inside an oval (`fit_oval`), one frame with the face close to the camera (`approach`) — and returns per-step measurements so a mobile client can coach the user.

**Architecture:** The endpoint reuses the existing `Frame` / `FrameSequence` + `FrameCheck` / `SequenceCheck` check-chain machinery. Two new per-frame framing checks (centred, fill-ratio band) and two new cross-step sequence checks (scale growth, same subject) are added to `app/domain/`. A new application use case (`VerifyChallengeUseCase`) runs: decode step 1 → per-frame chain for `fit_oval` → decode step 2 → per-frame chain for `approach` → cross-step chain, and collects a `ChallengeReport` of measurements along the way. A new `app/api/challenge_routes.py` owns the HTTP shape; failures raise one application-level `ChallengeFailedError` that a dedicated handler turns into a 422/503 body carrying `failed_check` plus every measurement gathered before the failure. No session state, no nonce, no storage — the whole decision is made from the two images in one request.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2 (`ConfigDict(extra="forbid")`, `model_validator(mode="after")`), pydantic-settings, NumPy, OpenCV (via `app/infrastructure/imaging.py`), InsightFace SCRFD + `buffalo_sc` (detection + embeddings), MiniFASNet v2 ONNX (texture liveness), pytest.

**Spec:** `docs/superpowers/specs/2026-10-29-challenge-liveness-design.md`

## Global Constraints

- Python interpreter is **`.venv/bin/python`**. Bare `python` and `python3` do not work in this environment (`python` is missing; `python3` has no pytest). Every command in this plan uses `.venv/bin/python -m ...`.
- Test command: `.venv/bin/python -m pytest`. **Baseline before this plan: 234 passed, 1 skipped.** Every task must end at or above that count, with zero failures.
- Branch: `feat/challenge-liveness` (already checked out, one commit ahead of `main`: the design doc).
- The endpoint takes **exactly two images**, in the order `fit_oval` then `approach`. Not one, not three, not a batch per step.
- The endpoint is **stateless**: no session id, no nonce, no server-side challenge issuance, no Redis, no DB write.
- Threat model is **photo / screen presentation only**. Replay of a recorded genuine session, deepfakes, and virtual-camera attacks are explicitly out of scope — do not add code or docs claiming otherwise.
- **Do not add illumination / uniformity / clipping checks.** This was raised and dismissed; nothing about ambient light goes in without a new instruction.
- `app/domain/**` must not import `app.application`, `app.infrastructure`, `app.api`, `app.config`, `app.main`, `app.bootstrap`, nor top-level `fastapi`, `pydantic`, `sqlalchemy`, `cv2`, `qdrant_client`, `insightface`, `onnxruntime`, `pydantic_settings`. This is enforced by `tests/test_domain_layering.py` (AST-based). Chain builders therefore take loosely-typed `params` objects, matching `build_sequence_chain`.
- **Existing shipped behaviour must not change.** `/v1/faces`, `/v1/faces/check`, `/v1/faces/verify`, `/v1/faces/search`, `/v1/faces/liveness` keep their current request/response shapes and their current thresholds. In particular `BlurCheck` is not to be altered.
- **No image data in logs.** Telemetry lines carry numbers only — no base64, no byte length, no hash, no crop. The frames are biometric PII and the service has no authentication layer.
- All new request models use `ConfigDict(extra="forbid")`.
- Per-request threshold overrides default to `None`, meaning "fall back to settings" — the existing `_resolve(client, default)` convention.
- `challenge_same_subject_max_distance` is a **derived property** on `Settings` (`1.0 - face_match_threshold`), never a settings field and never an env var.
- Band invariant, asserted at `Settings` construction: `challenge_fill_near_min / challenge_fill_far_max >= challenge_min_scale_growth`.
- The liveness↔identity binding gap (spec §11) stays open on purpose. A `200` from this endpoint proves a live face was in front of *this* camera for *these* two frames; it does not bind to any `face_id` or to any later request. Docs must say so.
- `.env` is gitignored. Do not commit it, and do not put real credentials in any example.
- After code changes, run `graphify update .` to refresh `graphify-out/`.

## Review Focus

1. **Correct labels, reversed order.** `steps = [approach, fit_oval]` must be rejected with 422, not evaluated backwards against the wrong bands. → Task 6.
2. **Duplicate challenge labels.** `steps = [fit_oval, fit_oval]` must be rejected with 422 rather than running the `fit_oval` chain twice and reporting a meaningless `scale_growth`. → Task 6.
3. **Degenerate far bbox.** A detection with `min_side == 0` must not make `scale_growth` raise `ZeroDivisionError` (a 500). It must deny. → Task 2.
4. **Liveness model not loaded.** With an unready scorer the response must be 503 with the enriched body and `failed_check == "fit_oval.liveness_ready"` — not a 500 from `Frame.liveness_score` raising `RuntimeError`. → Task 7.
5. **Non-square / portrait frame.** `fill_ratio` and `center_offset` normalise by frame **height**. A wide (e.g. 640×360) frame with a correctly centred face must not read as off-centre or wrongly sized. → Task 1.

---

## File Structure

**New files**

| File | Responsibility |
| --- | --- |
| `app/domain/checks/framing.py` | `FaceCenteredCheck`, `FaceFillRatioCheck` — per-frame framing rules. Raise `FaceFramingError`. |
| `app/application/errors.py` | `ChallengeFailedError` — carries the partial `ChallengeReport`, the `failed_check` string, and the originating domain exception. |
| `app/application/use_cases/verify_challenge.py` | `VerifyChallengeUseCase` — orchestrates decode → per-step chain → cross-step chain, accumulating measurements. |
| `app/api/challenge_schemas.py` | Pydantic request/response models for the new endpoint, plus `ChallengeName` and the step-order validator. |
| `app/api/challenge_routes.py` | The route, the settings→params mapping, the numbers-only telemetry line, and the `ChallengeFailedError` → HTTP handler. |
| `tests/test_domain_framing.py` | Framing geometry and the two framing checks. |
| `tests/test_domain_cross_step.py` | `FrameSequence.scale_growth`, `ScaleGrowthCheck`, `SameSubjectCheck`, plus the synthetic-face geometry pin. |
| `tests/test_domain_chains_challenge.py` | Chain composition and order for the three new builders. |
| `tests/test_application_challenge.py` | `VerifyChallengeUseCase` happy path and each failure class, with fakes. |
| `tests/test_api_challenge_schemas.py` | Request-model validation: step order, duplicates, count, overrides. |
| `tests/test_api_challenge.py` | End-to-end HTTP behaviour of the endpoint. |

**Modified files**

| File | Change |
| --- | --- |
| `app/domain/checks/base.py` | Add `Frame.fill_ratio`, `Frame.center_offset`, `FrameSequence.scale_growth`. |
| `app/domain/errors.py` | Add `FaceFramingError`. |
| `app/domain/checks/motion.py` | Add `ScaleGrowthCheck`, `SameSubjectCheck`. |
| `app/domain/checks/chains.py` | Add `build_fit_oval_chain`, `build_approach_chain`, `build_cross_step_chain`. |
| `app/config.py` | Add six `challenge_*` fields, the derived `challenge_same_subject_max_distance`, and the band-invariant validator. |
| `app/application/params.py` | Add `ChallengeParams`, `ChallengeStepRequest`, `ChallengeRequest`. |
| `app/application/results.py` | Add `StepReport`, `ChallengeReport`. |
| `app/main.py` | Map `FaceFramingError` → 422, register the `ChallengeFailedError` handler, include the new router. |
| `tests/contract/openapi_baseline.json` | Regenerate — a new path is added. |
| `tests/test_config.py` | Cover the new fields, the derived property, and the invariant. |
| `docs/CLIENT_API.md`, `docs/LIVENESS_API.md`, `README.md` | Document the endpoint, the client oval targets, the `failed_check` vocabulary, and the honest limitations. |

---

## Task 1: Framing geometry and `FaceFramingError`

Gives `Frame` the two normalised framing measurements the oval step needs, and the two checks that judge them. Normalising by frame **height** (not width, not diagonal, not area) is the decision that makes a landscape frame behave: the client's oval is defined against the preview's short-ish axis, and height is the axis both the server band and the client oval agree on.

**Files:**
- Modify: `app/domain/checks/base.py` (add two `cached_property` members to `Frame`)
- Create: `app/domain/checks/framing.py`
- Modify: `app/domain/errors.py`
- Modify: `app/main.py` (exception mapping)
- Test: `tests/test_domain_framing.py`

**Interfaces:**
- Consumes: `Frame` (from `app/domain/checks/base.py`), `DetectedFace` (`app/domain/face.py`), the `FrameCheck` protocol.
- Produces:
  - `Frame.fill_ratio -> float` — bbox height ÷ image height.
  - `Frame.center_offset -> float` — distance from bbox centre to image centre, ÷ image height.
  - `FaceFramingError(Exception)` in `app.domain.errors`.
  - `FaceCenteredCheck(tolerance: float, name: str = "centered")`.
  - `FaceFillRatioCheck(minimum: float, maximum: float, name: str = "fill_ratio")`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_framing.py`:

```python
import numpy as np
import pytest

from app.domain.checks.base import Frame
from app.domain.checks.framing import FaceCenteredCheck, FaceFillRatioCheck
from app.domain.errors import FaceFramingError
from app.domain.face import DetectedFace
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics

METRICS = OpenCvFaceImageMetrics()


def _frame(shape, bbox) -> Frame:
    h, w = shape
    detected = DetectedFace(
        embedding=np.ones(512, dtype=np.float32),
        bbox=np.asarray(bbox, dtype=np.float32),
        kps=None,
    )
    return Frame(
        image_bgr=np.full((h, w, 3), 128, dtype=np.uint8),
        detected=detected,
        metrics=METRICS,
    )


def test_fill_ratio_is_bbox_height_over_image_height():
    frame = _frame((400, 400), [100.0, 100.0, 260.0, 260.0])
    assert frame.fill_ratio == pytest.approx(0.4)


def test_center_offset_is_zero_for_a_centred_face():
    frame = _frame((400, 400), [150.0, 150.0, 250.0, 250.0])
    assert frame.center_offset == pytest.approx(0.0)


# --- Review Focus #5 -------------------------------------------------------
def test_wide_frame_with_centred_face_reads_as_centred_and_correctly_sized():
    """A 640x360 landscape preview must not read as off-centre.

    Both measurements normalise by *height*, so the extra width contributes
    nothing: the bbox centre still sits on the image centre, and a face
    144px tall in a 360px-tall frame is still 0.40 of the frame.
    """
    frame = _frame((360, 640), [248.0, 108.0, 392.0, 252.0])
    assert frame.center_offset == pytest.approx(0.0)
    assert frame.fill_ratio == pytest.approx(0.4)


def test_center_offset_normalises_a_vertical_shift_by_height():
    # bbox centre is 36px below the image centre of a 360px-tall frame.
    frame = _frame((360, 640), [248.0, 144.0, 392.0, 288.0])
    assert frame.center_offset == pytest.approx(0.1)


def test_centered_check_passes_within_tolerance():
    frame = _frame((400, 400), [150.0, 150.0, 250.0, 250.0])
    FaceCenteredCheck(tolerance=0.08).verify(frame)  # must not raise


def test_centered_check_message_is_verbatim():
    # Centre is 50px below the frame centre of a 400px-tall frame: 0.125.
    frame = _frame((400, 400), [150.0, 200.0, 250.0, 300.0])
    with pytest.raises(FaceFramingError) as exc:
        FaceCenteredCheck(tolerance=0.08).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face off centre (offset=0.125 > 0.080)"
    )


def test_fill_ratio_check_passes_inside_the_band():
    frame = _frame((400, 400), [120.0, 120.0, 280.0, 280.0])  # 0.40
    FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)  # must not raise


def test_fill_ratio_check_rejects_too_far():
    frame = _frame((400, 400), [150.0, 150.0, 230.0, 230.0])  # 0.20
    with pytest.raises(FaceFramingError) as exc:
        FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face too far (fill_ratio=0.200 < 0.300)"
    )


def test_fill_ratio_check_rejects_too_close():
    frame = _frame((400, 400), [40.0, 40.0, 360.0, 360.0])  # 0.80
    with pytest.raises(FaceFramingError) as exc:
        FaceFillRatioCheck(minimum=0.30, maximum=0.45).verify(frame)
    assert str(exc.value) == (
        "face framing failed: face too close (fill_ratio=0.800 > 0.450)"
    )


def test_check_names_are_stable():
    # These strings become the API's `failed_check` values.
    assert FaceCenteredCheck(tolerance=0.08).name == "centered"
    assert FaceFillRatioCheck(minimum=0.3, maximum=0.45).name == "fill_ratio"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_domain_framing.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.domain.checks.framing'`.

- [ ] **Step 3: Add the two measurements to `Frame`**

In `app/domain/checks/base.py`, insert after the `min_side` property (keep `crop`, `gray`, `liveness_score` as they are):

```python
    @cached_property
    def fill_ratio(self) -> float:
        """Bbox height as a fraction of frame height.

        Height, not width or area: the client's guide oval is sized against
        the preview's vertical extent, so this is the one axis the client
        target and the server band can agree on across aspect ratios.
        """
        _, y1, _, y2 = (float(v) for v in self.detected.bbox[:4])
        height = float(self.image_bgr.shape[0])
        if height <= 0.0:
            raise ValueError("frame has zero height")
        return max(0.0, y2 - y1) / height

    @cached_property
    def center_offset(self) -> float:
        """Distance from bbox centre to frame centre, in frame heights."""
        x1, y1, x2, y2 = (float(v) for v in self.detected.bbox[:4])
        h, w = self.image_bgr.shape[:2]
        if h <= 0:
            raise ValueError("frame has zero height")
        dx = (x1 + x2) / 2.0 - w / 2.0
        dy = (y1 + y2) / 2.0 - h / 2.0
        return float(np.hypot(dx, dy) / h)
```

- [ ] **Step 4: Add `FaceFramingError`**

In `app/domain/errors.py`, add alongside the other errors (keep the existing ones untouched):

```python
class FaceFramingError(Exception):
    """The face is present and sharp, but not where the challenge wants it.

    Distinct from ImageQualityError because it is the one failure class the
    user can always fix by moving, so the client shows coaching copy rather
    than a retake prompt.
    """
```

- [ ] **Step 5: Create the framing checks**

Create `app/domain/checks/framing.py`:

```python
from dataclasses import dataclass

from app.domain.checks.base import Frame
from app.domain.errors import FaceFramingError


@dataclass(frozen=True)
class FaceCenteredCheck:
    """Require the face to sit near the middle of the frame."""

    tolerance: float
    name: str = "centered"

    def verify(self, frame: Frame) -> None:
        offset = frame.center_offset
        if offset > self.tolerance:
            raise FaceFramingError(
                f"face framing failed: face off centre "
                f"(offset={offset:.3f} > {self.tolerance:.3f})"
            )


@dataclass(frozen=True)
class FaceFillRatioCheck:
    """Require the face to fill a given band of the frame height.

    Both the too-far and the too-close branch report `failed_check ==
    "fill_ratio"`; the message text is what tells the two apart.
    """

    minimum: float
    maximum: float
    name: str = "fill_ratio"

    def verify(self, frame: Frame) -> None:
        ratio = frame.fill_ratio
        if ratio < self.minimum:
            raise FaceFramingError(
                f"face framing failed: face too far "
                f"(fill_ratio={ratio:.3f} < {self.minimum:.3f})"
            )
        if ratio > self.maximum:
            raise FaceFramingError(
                f"face framing failed: face too close "
                f"(fill_ratio={ratio:.3f} > {self.maximum:.3f})"
            )
```

- [ ] **Step 6: Map the new error to 422**

In `app/main.py`, inside `_register_exception_handlers`, add the new entry to the `mapping` dict. The existing imports come from the legacy `app.errors` shim, which does not re-export `FaceFramingError`, so add a separate import at the top of the file:

```python
from app.domain.errors import FaceFramingError
```

and in the mapping, next to `ImageQualityError`:

```python
        FaceFramingError: 422,
```

- [ ] **Step 7: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_domain_framing.py -q`
Expected: PASS, 10 tests.

- [ ] **Step 8: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 244 passed, 1 skipped. The layering test must still pass — `framing.py` imports only `dataclasses` and `app.domain.*`.

- [ ] **Step 9: Commit**

```bash
git add app/domain/checks/base.py app/domain/checks/framing.py \
        app/domain/errors.py app/main.py tests/test_domain_framing.py
git commit -m "feat(domain): add framing geometry and framing checks"
```

---

## Task 2: Cross-step sequence checks

Two frames, judged as a pair. `scale_growth` is the one that makes the "move closer" instruction mean something; `same_subject` is what stops someone showing their own face for step 1 and a target's photo for step 2.

Note for the implementer, and it matters: **`scale_growth` is not a liveness signal.** A flat photo moved closer grows by exactly the same factor as a real face moved closer — the step-12 test below pins that with projected synthetic geometry. Growth proves the subject responded to an instruction, which defeats a *mounted* photo; it does not prove depth. The depth decision rests on MiniFASNet in the per-frame chain.

**Files:**
- Modify: `app/domain/checks/base.py` (add `FrameSequence.scale_growth`)
- Modify: `app/domain/checks/motion.py`
- Test: `tests/test_domain_cross_step.py`

**Interfaces:**
- Consumes: `FrameSequence`, `Frame.min_side` (Task 1's file, pre-existing property), `LivenessFailedError`, `FrameSequence.max_pairwise_distance`.
- Produces:
  - `FrameSequence.scale_growth -> float` — last frame's `min_side` ÷ first frame's, `0.0` when the first is degenerate.
  - `ScaleGrowthCheck(min_growth: float, name: str = "scale_growth")`.
  - `SameSubjectCheck(max_distance: float, name: str = "same_subject")`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_cross_step.py`:

```python
import numpy as np
import pytest

from app.domain.checks.base import Frame, FrameSequence
from app.domain.checks.motion import SameSubjectCheck, ScaleGrowthCheck
from app.domain.errors import LivenessFailedError
from app.domain.face import DetectedFace
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics

METRICS = OpenCvFaceImageMetrics()


def _frame(side: float, *, embedding=None) -> Frame:
    if embedding is None:
        embedding = np.ones(512, dtype=np.float32)
    detected = DetectedFace(
        embedding=np.asarray(embedding, dtype=np.float32),
        bbox=np.asarray([0.0, 0.0, side, side], dtype=np.float32),
        kps=None,
    )
    return Frame(
        image_bgr=np.full((400, 400, 3), 128, dtype=np.uint8),
        detected=detected,
        metrics=METRICS,
    )


def test_scale_growth_is_last_over_first():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(150.0)])
    assert sequence.scale_growth == pytest.approx(1.5)


def test_scale_growth_below_one_when_the_face_shrank():
    sequence = FrameSequence(frames=[_frame(150.0), _frame(100.0)])
    assert sequence.scale_growth == pytest.approx(2.0 / 3.0)


# --- Review Focus #3 -------------------------------------------------------
def test_scale_growth_denies_instead_of_dividing_by_zero():
    """A degenerate first bbox must deny, not raise and not free-pass.

    0.0 fails every positive min_growth. Returning inf (or letting the
    division raise) would turn a broken detection into a pass or a 500 —
    the same reasoning the planarity code records for its own degeneracy.
    """
    sequence = FrameSequence(frames=[_frame(0.0), _frame(150.0)])
    assert sequence.scale_growth == pytest.approx(0.0)
    with pytest.raises(LivenessFailedError):
        ScaleGrowthCheck(min_growth=1.30).verify(sequence)


def test_scale_growth_check_passes_when_the_face_grew_enough():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(140.0)])
    ScaleGrowthCheck(min_growth=1.30).verify(sequence)  # must not raise


def test_scale_growth_check_message_is_verbatim():
    sequence = FrameSequence(frames=[_frame(100.0), _frame(110.0)])
    with pytest.raises(LivenessFailedError) as exc:
        ScaleGrowthCheck(min_growth=1.30).verify(sequence)
    assert str(exc.value) == (
        "liveness check failed (face did not grow enough: "
        "scale_growth=1.1000 < 1.3000)"
    )


def test_same_subject_check_passes_for_one_person():
    base = np.ones(512, dtype=np.float32)
    near = base.copy()
    near[0] = 1.2
    sequence = FrameSequence(
        frames=[_frame(100.0, embedding=base), _frame(140.0, embedding=near)]
    )
    SameSubjectCheck(max_distance=0.60).verify(sequence)  # must not raise


def test_same_subject_check_rejects_two_different_people():
    a = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(512, dtype=np.float32)
    b[1] = 1.0  # orthogonal -> cosine distance 1.0
    sequence = FrameSequence(
        frames=[_frame(100.0, embedding=a), _frame(140.0, embedding=b)]
    )
    with pytest.raises(LivenessFailedError) as exc:
        SameSubjectCheck(max_distance=0.60).verify(sequence)
    assert str(exc.value) == (
        "liveness check failed (frames show different subjects: "
        "distance=1.0000 > 0.6000)"
    )


def test_cross_step_check_names_are_stable():
    assert ScaleGrowthCheck(min_growth=1.3).name == "scale_growth"
    assert SameSubjectCheck(max_distance=0.6).name == "same_subject"


# --- The honest-geometry pin ----------------------------------------------
def test_scale_growth_is_identical_for_a_real_face_and_a_flat_photo():
    """Approach measures compliance, not depth.

    Projecting the synthetic 3D face model at 500mm then 350mm gives bboxes
    of 72px and ~102.86px -- growth 1.4286. Zeroing the nose protrusion
    (a flat print) gives the *same* numbers, because the nose never extends
    the bbox. So this check must never be described as anti-spoof: that job
    belongs to LivenessScoreCheck / MiniFASNet. See design section 2.
    """
    from tests.synthetic_face import FOCAL_PX, face_model, project

    def _min_side(nose_mm: float, dist_mm: float) -> float:
        points = face_model(nose_protrusion=nose_mm)
        # Project at an explicit camera distance, no yaw.
        projected = project(points, 0.0, f=FOCAL_PX, dist=dist_mm)
        xs, ys = projected[:, 0], projected[:, 1]
        return min(float(np.ptp(xs)), float(np.ptp(ys)))

    for nose_mm in (25.0, 0.0):
        far = _min_side(nose_mm, 500.0)
        near = _min_side(nose_mm, 350.0)
        assert near / far == pytest.approx(500.0 / 350.0, rel=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_domain_cross_step.py -q`
Expected: FAIL — `ImportError: cannot import name 'SameSubjectCheck' from 'app.domain.checks.motion'`.

If the last test fails instead on the keypoint *spread* rather than the ratio, read `tests/synthetic_face.py` and adjust only the helper's extent arithmetic — the asserted ratio `500/350` is the invariant and must not be relaxed. (The 5-keypoint model's horizontal and vertical extents differ, hence `min()` of the two, mirroring `Frame.min_side`.)

- [ ] **Step 3: Add `scale_growth` to `FrameSequence`**

In `app/domain/checks/base.py`, add to `FrameSequence` after `max_pairwise_distance`:

```python
    @cached_property
    def scale_growth(self) -> float:
        """How much the face grew from the first frame to the last.

        A degenerate first frame returns 0.0 rather than inf: 0.0 denies,
        and denying is the safe direction for an anti-spoof gate.
        """
        first = self.frames[0].min_side
        last = self.frames[-1].min_side
        if first <= 0.0:
            return 0.0
        return last / first
```

- [ ] **Step 4: Add the two sequence checks**

Append to `app/domain/checks/motion.py`:

```python
@dataclass(frozen=True)
class ScaleGrowthCheck:
    """Require the face to get materially bigger across the sequence.

    This measures *compliance with an instruction*, not depth: a printed
    photo moved closer grows exactly as much as a real face does. It
    defeats a photo taped in place, nothing more.
    """

    min_growth: float
    name: str = "scale_growth"

    def verify(self, sequence: FrameSequence) -> None:
        growth = sequence.scale_growth
        if growth < self.min_growth:
            raise LivenessFailedError(
                f"liveness check failed (face did not grow enough: "
                f"scale_growth={growth:.4f} < {self.min_growth:.4f})"
            )


@dataclass(frozen=True)
class SameSubjectCheck:
    """Reject a sequence whose frames are not the same person.

    Pairs with InterFrameDistanceCheck to form a band: too similar means a
    still replay, too different means the subject was swapped mid-flow.
    """

    max_distance: float
    name: str = "same_subject"

    def verify(self, sequence: FrameSequence) -> None:
        distance = sequence.max_pairwise_distance
        if distance > self.max_distance:
            raise LivenessFailedError(
                f"liveness check failed (frames show different subjects: "
                f"distance={distance:.4f} > {self.max_distance:.4f})"
            )
```

- [ ] **Step 5: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_domain_cross_step.py -q`
Expected: PASS, 9 tests.

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 253 passed, 1 skipped.

- [ ] **Step 7: Commit**

```bash
git add app/domain/checks/base.py app/domain/checks/motion.py \
        tests/test_domain_cross_step.py
git commit -m "feat(domain): add scale growth and same-subject cross-step checks"
```

---

## Task 3: Configuration

Six new settings plus one derived property. The derived one is the interesting decision: `challenge_same_subject_max_distance` is deliberately *not* an env var, because it must track `face_match_threshold`. If an operator tightens matching to 0.50, "same subject" should tighten to a distance of 0.50 in the same motion; two independent knobs would silently drift apart and let the challenge endpoint accept a pair that `/v1/faces/verify` would reject.

The band invariant is the other guard. The far band's upper edge and the near band's lower edge have to leave room for the required growth, or a user who frames perfectly at `fill_far_max` can satisfy both fill bands yet be mathematically unable to reach `min_scale_growth`. `0.60 / 0.45 = 1.333 ≥ 1.30` holds for the defaults; the validator makes it hold for any override of the settings too.

**Files:**
- Modify: `app/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `Settings`, `face_match_threshold` (existing field, default `0.40`).
- Produces: `Settings.challenge_center_tolerance`, `.challenge_fill_far_min`, `.challenge_fill_far_max`, `.challenge_fill_near_min`, `.challenge_fill_near_max`, `.challenge_min_scale_growth` (all `float`), and the read-only property `.challenge_same_subject_max_distance -> float`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config.py`:

```python
import pytest
from pydantic import ValidationError


def test_challenge_defaults():
    s = Settings()
    assert s.challenge_center_tolerance == 0.08
    assert s.challenge_fill_far_min == 0.30
    assert s.challenge_fill_far_max == 0.45
    assert s.challenge_fill_near_min == 0.60
    assert s.challenge_fill_near_max == 0.85
    assert s.challenge_min_scale_growth == 1.30


def test_same_subject_max_distance_is_derived_from_the_match_threshold():
    assert Settings().challenge_same_subject_max_distance == pytest.approx(0.60)
    tight = Settings(face_match_threshold=0.50)
    assert tight.challenge_same_subject_max_distance == pytest.approx(0.50)


def test_same_subject_max_distance_is_not_a_settable_field():
    # It must not become an independent knob that can drift from matching.
    assert "challenge_same_subject_max_distance" not in Settings.model_fields


def test_default_challenge_bands_are_mutually_satisfiable():
    s = Settings()
    worst_case = s.challenge_fill_near_min / s.challenge_fill_far_max
    assert worst_case >= s.challenge_min_scale_growth


def test_inconsistent_challenge_bands_are_rejected():
    with pytest.raises(ValidationError) as exc:
        Settings(challenge_fill_far_max=0.55, challenge_fill_near_min=0.60,
                 challenge_min_scale_growth=1.30)
    assert "inconsistent challenge bands" in str(exc.value)


def test_zero_far_max_is_rejected_before_dividing():
    with pytest.raises(ValidationError) as exc:
        Settings(challenge_fill_far_max=0.0)
    assert "challenge_fill_far_max must be > 0" in str(exc.value)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_config.py -q`
Expected: FAIL — `AttributeError: 'Settings' object has no attribute 'challenge_center_tolerance'`.

- [ ] **Step 3: Add the fields, the property, and the validator**

In `app/config.py`, add `model_validator` to the pydantic import:

```python
from pydantic import model_validator
```

Add the fields near the other liveness settings:

```python
    # --- Challenge-response liveness (POST /v1/faces/liveness/challenge) ---
    # Fractions of frame *height*. The "far" band is the oval step, the
    # "near" band is the approach step.
    challenge_center_tolerance: float = 0.08
    challenge_fill_far_min: float = 0.30
    challenge_fill_far_max: float = 0.45
    challenge_fill_near_min: float = 0.60
    challenge_fill_near_max: float = 0.85
    challenge_min_scale_growth: float = 1.30
```

And at the end of the class:

```python
    @property
    def challenge_same_subject_max_distance(self) -> float:
        """Ceiling on cosine distance between the two challenge frames.

        Derived, not configured: it must move with face_match_threshold, or
        the challenge endpoint could accept a pair that /v1/faces/verify
        would call two different people.
        """
        return 1.0 - self.face_match_threshold

    @model_validator(mode="after")
    def _check_challenge_bands(self) -> "Settings":
        """Reject bands that no user could satisfy.

        Worst case: the user frames at the top of the far band. If even
        reaching the bottom of the near band from there does not produce
        min_scale_growth, the flow is unpassable by construction.
        """
        if self.challenge_fill_far_max <= 0.0:
            raise ValueError("challenge_fill_far_max must be > 0")
        worst_case = self.challenge_fill_near_min / self.challenge_fill_far_max
        if worst_case < self.challenge_min_scale_growth:
            raise ValueError(
                "inconsistent challenge bands: "
                f"fill_near_min/fill_far_max = {worst_case:.3f} < "
                f"min_scale_growth = {self.challenge_min_scale_growth:.3f}"
            )
        return self
```

- [ ] **Step 4: Run the config tests**

Run: `.venv/bin/python -m pytest tests/test_config.py -q`
Expected: PASS, 7 tests.

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 259 passed, 1 skipped.

- [ ] **Step 6: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "feat(config): add challenge liveness bands with a consistency guard"
```

---

## Task 4: Challenge params and the three chain builders

The params dataclass is the boundary that keeps `app/domain/` clean: the builders accept it structurally (no type annotation on `params`, matching `build_sequence_chain`'s existing style) so the domain never imports from `app.application`.

Why there is no `PlanarityCheck` in the cross-step chain — this is the plan's load-bearing negative decision, so do not "fix" it: a centred face moving straight toward the camera produces **no** motion parallax. The planarity residual tracks the nose *keypoint*, and under pure z-translation a centred nose does not move radially relative to the other landmarks. Design §2 records the simulation: a real face and a flat photo both score `0.0000` at every distance from 70cm to 15cm. Adding `PlanarityCheck` here would reject every genuine user.

**Files:**
- Modify: `app/application/params.py`
- Modify: `app/domain/checks/chains.py`
- Test: `tests/test_domain_chains_challenge.py`

**Interfaces:**
- Consumes: `GateParams`, `ImageLimits` (both in `app/application/params.py`); `build_quality_chain(gate)`, `FaceCenteredCheck`, `FaceFillRatioCheck` (Task 1), `LivenessReadyCheck`, `LivenessScoreCheck`, `ScaleGrowthCheck` (Task 2), `InterFrameDistanceCheck`, `SameSubjectCheck` (Task 2).
- Produces:
  - `ChallengeParams(gate, limits, center_tolerance, fill_far_min, fill_far_max, fill_near_min, fill_near_max, min_scale_growth, min_distance, same_subject_max_distance)` — frozen dataclass.
  - `ChallengeStepRequest(challenge: str, image_base64: str)` — frozen dataclass.
  - `ChallengeRequest(steps: list[ChallengeStepRequest], params: ChallengeParams)` — frozen dataclass.
  - `build_fit_oval_chain(params) -> list[FrameCheck]`
  - `build_approach_chain(params) -> list[FrameCheck]`
  - `build_cross_step_chain(params) -> list[SequenceCheck]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_domain_chains_challenge.py`:

```python
import pytest

from app.application.params import (
    ChallengeParams,
    ChallengeRequest,
    ChallengeStepRequest,
    GateParams,
    ImageLimits,
)
from app.domain.checks.chains import (
    build_approach_chain,
    build_cross_step_chain,
    build_fit_oval_chain,
)


def _params(**over) -> ChallengeParams:
    base = dict(
        gate=GateParams(
            blur_min_variance=50.0,
            brightness_min=40.0,
            brightness_max=220.0,
            min_side_px=80.0,
            liveness_threshold=0.5,
        ),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08,
        fill_far_min=0.30,
        fill_far_max=0.45,
        fill_near_min=0.60,
        fill_near_max=0.85,
        min_scale_growth=1.30,
        min_distance=0.05,
        same_subject_max_distance=0.60,
    )
    base.update(over)
    return ChallengeParams(**base)


def test_fit_oval_chain_order():
    assert [c.name for c in build_fit_oval_chain(_params())] == [
        "min_side", "face_crop", "blur", "brightness_min", "brightness_max",
        "centered", "fill_ratio", "liveness_ready", "liveness_score",
    ]


def test_approach_chain_order_matches_fit_oval():
    far = [c.name for c in build_fit_oval_chain(_params())]
    near = [c.name for c in build_approach_chain(_params())]
    assert near == far, "both steps judge the same things, with different bands"


def test_fit_oval_uses_the_far_band_and_approach_uses_the_near_band():
    far = next(c for c in build_fit_oval_chain(_params()) if c.name == "fill_ratio")
    near = next(c for c in build_approach_chain(_params()) if c.name == "fill_ratio")
    assert (far.minimum, far.maximum) == (0.30, 0.45)
    assert (near.minimum, near.maximum) == (0.60, 0.85)


def test_liveness_ready_runs_before_the_score_is_read():
    names = [c.name for c in build_fit_oval_chain(_params())]
    assert names.index("liveness_ready") < names.index("liveness_score")


def test_quality_checks_run_before_framing_checks():
    """face_crop must precede anything that reads frame.gray, and the
    framing checks should not pre-empt a plain unusable-image verdict."""
    names = [c.name for c in build_fit_oval_chain(_params())]
    assert names.index("face_crop") < names.index("blur")
    assert names.index("brightness_max") < names.index("centered")


def test_cross_step_chain_order():
    assert [c.name for c in build_cross_step_chain(_params())] == [
        "scale_growth", "inter_frame_distance", "same_subject",
    ]


def test_cross_step_chain_has_no_planarity_check():
    """A centred approach produces zero parallax for a real face too.

    See design section 2: both a live face and a flat print score 0.0000 at
    every distance, so a planarity gate here would reject everyone.
    """
    names = [c.name for c in build_cross_step_chain(_params())]
    assert "planarity" not in names
    assert "view_change" not in names
    assert "keypoints_available" not in names


def test_relaxed_gate_still_keeps_the_mandatory_checks():
    relaxed = _params(gate=GateParams(
        blur_min_variance=0.0, brightness_min=0.0, brightness_max=255.0,
        min_side_px=0.0, liveness_threshold=0.5,
    ))
    assert [c.name for c in build_fit_oval_chain(relaxed)] == [
        "face_crop", "centered", "fill_ratio", "liveness_ready", "liveness_score",
    ]


def test_challenge_request_is_frozen():
    request = ChallengeRequest(
        steps=[
            ChallengeStepRequest(challenge="fit_oval", image_base64="aaa"),
            ChallengeStepRequest(challenge="approach", image_base64="bbb"),
        ],
        params=_params(),
    )
    assert request.steps[0].challenge == "fit_oval"
    with pytest.raises(Exception):
        request.params = _params()  # type: ignore[misc]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_domain_chains_challenge.py -q`
Expected: FAIL — `ImportError: cannot import name 'ChallengeParams' from 'app.application.params'`.

- [ ] **Step 3: Add the params dataclasses**

Append to `app/application/params.py`:

```python
@dataclass(frozen=True)
class ChallengeParams:
    """Resolved thresholds for one challenge-response request."""

    gate: GateParams
    limits: ImageLimits
    center_tolerance: float
    fill_far_min: float
    fill_far_max: float
    fill_near_min: float
    fill_near_max: float
    min_scale_growth: float
    min_distance: float
    same_subject_max_distance: float


@dataclass(frozen=True)
class ChallengeStepRequest:
    """One labelled step: which challenge, and the image that answers it."""

    challenge: str
    image_base64: str


@dataclass(frozen=True)
class ChallengeRequest:
    steps: list[ChallengeStepRequest]
    params: ChallengeParams
```

- [ ] **Step 4: Add the three builders**

Append to `app/domain/checks/chains.py`. Note `params` is intentionally un-annotated — the same structural-typing trick `build_sequence_chain` uses so the domain never imports the application layer:

```python
def _challenge_frame_chain(params, *, minimum: float, maximum: float) -> list[FrameCheck]:
    return [
        *build_quality_chain(params.gate),
        FaceCenteredCheck(tolerance=params.center_tolerance),
        FaceFillRatioCheck(minimum=minimum, maximum=maximum),
        LivenessReadyCheck(),
        LivenessScoreCheck(threshold=params.gate.liveness_threshold),
    ]


def build_fit_oval_chain(params) -> list[FrameCheck]:
    """Step 1: face far enough away to sit inside the guide oval."""
    return _challenge_frame_chain(
        params, minimum=params.fill_far_min, maximum=params.fill_far_max
    )


def build_approach_chain(params) -> list[FrameCheck]:
    """Step 2: face close to the camera, filling most of the frame."""
    return _challenge_frame_chain(
        params, minimum=params.fill_near_min, maximum=params.fill_near_max
    )


def build_cross_step_chain(params) -> list[SequenceCheck]:
    """The two frames judged as a pair.

    Deliberately no PlanarityCheck/ViewChangeCheck: moving straight toward
    the camera produces no parallax for a real face either (design
    section 2), so a parallax gate here would reject every genuine user.

    Order matters for the error the user sees: scale_growth is the only
    cross-step failure they can act on ("move closer"), so it reports first.
    """
    return [
        ScaleGrowthCheck(min_growth=params.min_scale_growth),
        InterFrameDistanceCheck(min_distance=params.min_distance),
        SameSubjectCheck(max_distance=params.same_subject_max_distance),
    ]
```

Add the imports this needs at the top of `chains.py` (merging with the existing import lines):

```python
from app.domain.checks.framing import FaceCenteredCheck, FaceFillRatioCheck
from app.domain.checks.motion import SameSubjectCheck, ScaleGrowthCheck
```

- [ ] **Step 5: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_domain_chains_challenge.py -q`
Expected: PASS, 9 tests.

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 268 passed, 1 skipped. `tests/test_domain_layering.py` must still pass.

- [ ] **Step 7: Commit**

```bash
git add app/application/params.py app/domain/checks/chains.py \
        tests/test_domain_chains_challenge.py
git commit -m "feat: add challenge params and the three challenge check chains"
```

---

## Task 5: Report, failure carrier, and the use case

The orchestration task. Two design points worth understanding before writing code:

**Measurements survive the failure.** The whole value of this endpoint over `/v1/faces/liveness` is that a rejected request still tells the client *what was wrong*, so it can say "move closer" instead of "failed". That means the use case cannot simply let a domain exception propagate — it accumulates `StepReport`s as it goes and attaches whatever it has to `ChallengeFailedError`. A step that fails still gets a `StepReport` (with `ok=False` and whatever measurements were computable); steps never reached get no report at all.

**`liveness_score` is the minimum, not the mean.** `/v1/faces/liveness` reports a mean across its frame batch, which lets one strong frame carry a weak one. With exactly two frames a mean is too forgiving: an attacker only needs one good-looking frame. The minimum means both steps must independently clear the threshold. (The per-frame `LivenessScoreCheck` already enforces that; reporting the minimum keeps the summary number honest about it.)

**Files:**
- Modify: `app/application/results.py`
- Create: `app/application/errors.py`
- Create: `app/application/use_cases/verify_challenge.py`
- Test: `tests/test_application_challenge.py`

**Interfaces:**
- Consumes: `Base64ImageLoader.load(image_base64, *, limits)`, `FaceDetector.detect_bgr(image_bgr) -> DetectedFace`, `FaceImageMetrics`, `LivenessScorer`, `ChallengeRequest` / `ChallengeStepRequest` / `ChallengeParams` (Task 4), `build_fit_oval_chain` / `build_approach_chain` / `build_cross_step_chain` (Task 4), `Frame` / `FrameSequence`, and the domain errors.
- Produces:
  - `StepReport(challenge: str, ok: bool, measurements: dict[str, float | None])`
  - `ChallengeReport(steps: list[StepReport], scale_growth: float | None = None, inter_frame_distance: float | None = None)` with property `liveness_score -> float | None`
  - `ChallengeFailedError(*, report: ChallengeReport, failed_check: str, cause: Exception)` with attributes `.report`, `.failed_check`, `.cause`
  - `VerifyChallengeUseCase(*, loader, detector, metrics, scorer)` with `execute(request: ChallengeRequest) -> ChallengeReport`

Measurement keys, fixed for the API layer to map onto: `min_side_px`, `blur_variance`, `brightness`, `center_offset`, `fill_ratio`, `liveness_score`. Every key is always present; unavailable values are `None`.

`failed_check` strings: `"{challenge}.{check.name}"` for per-step failures, `"{challenge}.face_detection"` when no face is found, `"cross_step.{check.name}"` for pair failures.

- [ ] **Step 1: Write the failing test**

Create `tests/test_application_challenge.py`:

```python
import base64

import cv2
import numpy as np
import pytest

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
from app.domain.errors import FaceDetectionError
from app.domain.face import DetectedFace
from app.infrastructure.imaging import OpenCvImageDecoder
from app.infrastructure.pipeline.fake_liveness import (
    FakeLivenessChecker,
    UnavailableLivenessChecker,
)
from app.infrastructure.pipeline.metrics import OpenCvFaceImageMetrics


def _textured_b64(size: int) -> str:
    """A noisy square: passes blur and brightness with real metrics."""
    rng = np.random.default_rng(size)  # deterministic per size
    image = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class _ScriptedDetector:
    """Returns a bbox whose height is a fixed fraction of the image height."""

    def __init__(self, fractions, *, embeddings=None, fail_on=None) -> None:
        self._fractions = list(fractions)
        self._embeddings = list(embeddings) if embeddings else None
        self._fail_on = fail_on or ()
        self.calls = 0

    def detect_bgr(self, image_bgr) -> DetectedFace:
        index = self.calls
        self.calls += 1
        if index in self._fail_on:
            raise FaceDetectionError("no face detected")
        h, w = image_bgr.shape[:2]
        side = self._fractions[index] * h
        cx, cy = w / 2.0, h / 2.0
        if self._embeddings is not None:
            embedding = np.asarray(self._embeddings[index], dtype=np.float32)
        else:
            # Cosine distance between the two frames lands at ~0.041:
            # above min_distance (not a still replay), far below the
            # same-subject ceiling. A smaller perturbation would trip
            # InterFrameDistanceCheck instead.
            embedding = np.ones(512, dtype=np.float32)
            embedding[:64] = 1.0 + index
        return DetectedFace(
            embedding=embedding,
            bbox=np.asarray(
                [cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0],
                dtype=np.float32,
            ),
            kps=None,
        )


def _params(**over) -> ChallengeParams:
    base = dict(
        gate=GateParams(
            blur_min_variance=10.0,
            brightness_min=20.0,
            brightness_max=240.0,
            min_side_px=40.0,
            liveness_threshold=0.5,
        ),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08,
        fill_far_min=0.30,
        fill_far_max=0.45,
        fill_near_min=0.60,
        fill_near_max=0.85,
        min_scale_growth=1.30,
        min_distance=0.01,
        same_subject_max_distance=0.60,
    )
    base.update(over)
    return ChallengeParams(**base)


def _use_case(detector, scorer=None) -> VerifyChallengeUseCase:
    return VerifyChallengeUseCase(
        loader=Base64ImageLoader(OpenCvImageDecoder()),
        detector=detector,
        metrics=OpenCvFaceImageMetrics(),
        scorer=scorer if scorer is not None else FakeLivenessChecker(score=0.95),
    )


def _request(*, far_size=200, near_size=400, params=None, steps=None) -> ChallengeRequest:
    if steps is None:
        steps = [
            ChallengeStepRequest(challenge="fit_oval", image_base64=_textured_b64(far_size)),
            ChallengeStepRequest(challenge="approach", image_base64=_textured_b64(near_size)),
        ]
    return ChallengeRequest(steps=steps, params=params or _params())


def test_happy_path_reports_both_steps_and_cross_step_numbers():
    # 0.40 of a 200px frame = 80px; 0.70 of a 400px frame = 280px -> growth 3.5
    detector = _ScriptedDetector([0.40, 0.70])
    report = _use_case(detector).execute(_request())

    assert [s.challenge for s in report.steps] == ["fit_oval", "approach"]
    assert all(s.ok for s in report.steps)
    assert report.steps[0].measurements["fill_ratio"] == pytest.approx(0.40)
    assert report.steps[1].measurements["fill_ratio"] == pytest.approx(0.70)
    assert report.steps[0].measurements["min_side_px"] == pytest.approx(80.0)
    assert report.scale_growth == pytest.approx(3.5)
    assert report.inter_frame_distance is not None
    assert report.liveness_score == pytest.approx(0.95)


def test_every_measurement_key_is_always_present():
    detector = _ScriptedDetector([0.40, 0.70])
    report = _use_case(detector).execute(_request())
    assert set(report.steps[0].measurements) == {
        "min_side_px", "blur_variance", "brightness",
        "center_offset", "fill_ratio", "liveness_score",
    }


def test_liveness_score_is_the_minimum_not_the_mean():
    """Two frames: a mean would let one good frame carry a weak one."""
    report = ChallengeReport(steps=[
        StepReport(challenge="fit_oval", ok=True, measurements={"liveness_score": 0.95}),
        StepReport(challenge="approach", ok=True, measurements={"liveness_score": 0.55}),
    ])
    assert report.liveness_score == pytest.approx(0.55)


def test_liveness_score_is_none_when_no_step_scored():
    report = ChallengeReport(steps=[
        StepReport(challenge="fit_oval", ok=False, measurements={"liveness_score": None}),
    ])
    assert report.liveness_score is None


def test_far_step_out_of_band_fails_with_the_step_scoped_check_name():
    detector = _ScriptedDetector([0.70, 0.70])  # too close for the far band
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "fit_oval.fill_ratio"
    assert "face too close" in str(exc.value)
    # The failing step is still reported, so the client can coach.
    assert [s.challenge for s in exc.value.report.steps] == ["fit_oval"]
    assert exc.value.report.steps[0].ok is False
    assert exc.value.report.steps[0].measurements["fill_ratio"] == pytest.approx(0.70)


def test_a_failing_first_step_stops_before_decoding_the_second():
    detector = _ScriptedDetector([0.70, 0.70])
    with pytest.raises(ChallengeFailedError):
        _use_case(detector).execute(_request())
    assert detector.calls == 1, "must not run detection on step 2 after step 1 failed"


def test_insufficient_growth_fails_as_a_cross_step_check():
    # 0.40*200 = 80px, 0.60*400 = 240px -> growth 3.0 passes; use a smaller
    # near frame so growth is below the floor while both bands still pass.
    detector = _ScriptedDetector([0.40, 0.70])
    request = _request(far_size=400, near_size=240)
    # 0.40*400 = 160px, 0.70*240 = 168px -> growth 1.05
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(request)
    assert exc.value.failed_check == "cross_step.scale_growth"
    assert exc.value.report.scale_growth == pytest.approx(1.05)
    # Both step reports survive, and both say ok.
    assert [s.ok for s in exc.value.report.steps] == [True, True]


def test_different_subjects_fail_as_a_cross_step_check():
    a = np.zeros(512, dtype=np.float32); a[0] = 1.0
    b = np.zeros(512, dtype=np.float32); b[1] = 1.0
    detector = _ScriptedDetector([0.40, 0.70], embeddings=[a, b])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "cross_step.same_subject"
    assert exc.value.report.inter_frame_distance == pytest.approx(1.0)


def test_spoof_score_fails_on_the_first_step():
    detector = _ScriptedDetector([0.40, 0.70])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector, FakeLivenessChecker(force_spoof=True)).execute(_request())
    assert exc.value.failed_check == "fit_oval.liveness_score"


def test_unavailable_scorer_fails_on_liveness_ready_not_on_the_score():
    detector = _ScriptedDetector([0.40, 0.70])
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector, UnavailableLivenessChecker()).execute(_request())
    assert exc.value.failed_check == "fit_oval.liveness_ready"
    # No score was obtainable, but the framing numbers still are.
    measurements = exc.value.report.steps[0].measurements
    assert measurements["liveness_score"] is None
    assert measurements["fill_ratio"] == pytest.approx(0.40)


def test_no_face_reports_an_all_none_step():
    detector = _ScriptedDetector([0.40, 0.70], fail_on=(0,))
    with pytest.raises(ChallengeFailedError) as exc:
        _use_case(detector).execute(_request())
    assert exc.value.failed_check == "fit_oval.face_detection"
    assert exc.value.report.steps[0].measurements == {
        "min_side_px": None, "blur_variance": None, "brightness": None,
        "center_offset": None, "fill_ratio": None, "liveness_score": None,
    }


def test_invalid_base64_is_labelled_with_the_step():
    detector = _ScriptedDetector([0.40, 0.70])
    from app.domain.errors import InvalidImageError

    steps = [
        ChallengeStepRequest(challenge="fit_oval", image_base64="not-base64!!"),
        ChallengeStepRequest(challenge="approach", image_base64=_textured_b64(400)),
    ]
    with pytest.raises(InvalidImageError) as exc:
        _use_case(detector).execute(_request(steps=steps))
    assert str(exc.value) == "fit_oval: invalid image_base64"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_application_challenge.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.application.errors'`.

- [ ] **Step 3: Add the report dataclasses**

Append to `app/application/results.py`:

```python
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
```

- [ ] **Step 4: Add the failure carrier**

Create `app/application/errors.py`:

```python
from app.application.results import ChallengeReport


class ChallengeFailedError(Exception):
    """A challenge was rejected, with the measurements taken so far.

    Domain checks raise plain domain errors; this wraps one of them
    together with the partial report so the API layer can answer with
    numbers the client can coach from, instead of a bare message.
    """

    def __init__(
        self, *, report: ChallengeReport, failed_check: str, cause: Exception
    ) -> None:
        super().__init__(str(cause))
        self.report = report
        self.failed_check = failed_check
        self.cause = cause
```

- [ ] **Step 5: Write the use case**

Create `app/application/use_cases/verify_challenge.py`:

```python
from app.application.errors import ChallengeFailedError
from app.application.image_loader import Base64ImageLoader
from app.application.params import ChallengeParams, ChallengeRequest, ChallengeStepRequest
from app.application.results import ChallengeReport, StepReport
from app.domain.checks.base import Frame, FrameSequence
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
        chain,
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
```

- [ ] **Step 6: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_application_challenge.py -q`
Expected: PASS, 12 tests.

If `test_insufficient_growth_fails_as_a_cross_step_check` fails on a *fill_ratio* check instead, recheck the arithmetic in the comment: the fractions are of each frame's own height, so `far=0.40×400=160px` and `near=0.70×240=168px` both sit inside their bands while the ratio is only 1.05. Adjust the sizes, not the thresholds.

- [ ] **Step 7: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 280 passed, 1 skipped.

- [ ] **Step 8: Commit**

```bash
git add app/application/results.py app/application/errors.py \
        app/application/use_cases/verify_challenge.py \
        tests/test_application_challenge.py
git commit -m "feat(application): add the challenge verification use case"
```

---

## Task 6: API schemas and step-order validation

Pure Pydantic, no route yet — which is exactly why it is its own task: the two nastiest inputs in the Review Focus list (reversed order, duplicate labels) are rejected here, before any image is decoded, and they can be tested without a client.

Why validate the *whole list* against a fixed order rather than per-item: a per-item `Literal` check would accept `[approach, fit_oval]` (both labels legal) and `[fit_oval, fit_oval]` (label legal twice). Comparing `[s.challenge for s in steps] == EXPECTED_ORDER` rejects both in one line and cannot drift out of sync with `min_length`/`max_length`.

**Files:**
- Create: `app/api/challenge_schemas.py`
- Test: `tests/test_api_challenge_schemas.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (the override field names mirror `Settings`' `challenge_*` fields from Task 3 minus the prefix).
- Produces:
  - `ChallengeName(str, Enum)` with members `fit_oval = "fit_oval"`, `approach = "approach"`.
  - `EXPECTED_ORDER: tuple[ChallengeName, ...]`
  - `ChallengeStep(challenge: ChallengeName, image_base64: str)`
  - `ChallengeLivenessRequest` — `steps: list[ChallengeStep]` (exactly 2) plus 12 `float | None` overrides: `blur_min_variance`, `brightness_min`, `brightness_max`, `min_side_px`, `liveness_threshold`, `center_tolerance`, `fill_ratio_far_min`, `fill_ratio_far_max`, `fill_ratio_near_min`, `fill_ratio_near_max`, `min_scale_growth`, `min_distance`, and `same_subject_max_distance` (13 overrides in total — 5 gate, 8 challenge).
  - `StepMeasurements`, `StepResult`, `CrossStepMeasurements`, `ChallengeLivenessResponse`, `ChallengeRejectedResponse`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_api_challenge_schemas.py`:

```python
import pytest
from pydantic import ValidationError

from app.api.challenge_schemas import (
    EXPECTED_ORDER,
    ChallengeLivenessRequest,
    ChallengeName,
)


def _body(labels=("fit_oval", "approach"), **over) -> dict:
    body = {
        "steps": [
            {"challenge": label, "image_base64": "aGVsbG8="} for label in labels
        ]
    }
    body.update(over)
    return body


def test_expected_order_is_oval_then_approach():
    assert EXPECTED_ORDER == (ChallengeName.fit_oval, ChallengeName.approach)


def test_valid_body_parses():
    request = ChallengeLivenessRequest.model_validate(_body())
    assert [s.challenge for s in request.steps] == list(EXPECTED_ORDER)
    assert request.center_tolerance is None, "overrides default to None"


# --- Review Focus #1 -------------------------------------------------------
def test_reversed_steps_are_rejected():
    """Right labels, wrong order: must not be silently evaluated backwards."""
    with pytest.raises(ValidationError) as exc:
        ChallengeLivenessRequest.model_validate(_body(("approach", "fit_oval")))
    assert "steps must be exactly ['fit_oval', 'approach'] in that order" in str(exc.value)


# --- Review Focus #2 -------------------------------------------------------
def test_duplicate_labels_are_rejected():
    with pytest.raises(ValidationError) as exc:
        ChallengeLivenessRequest.model_validate(_body(("fit_oval", "fit_oval")))
    assert "steps must be exactly ['fit_oval', 'approach'] in that order" in str(exc.value)


def test_one_step_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(("fit_oval",)))


def test_three_steps_are_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(
            _body(("fit_oval", "approach", "approach"))
        )


def test_unknown_challenge_label_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(("fit_oval", "turn_head")))


def test_unknown_top_level_field_is_rejected():
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(_body(session_id="abc"))


def test_unknown_step_field_is_rejected():
    body = _body()
    body["steps"][0]["timestamp"] = 1
    with pytest.raises(ValidationError):
        ChallengeLivenessRequest.model_validate(body)


def test_all_thirteen_overrides_are_accepted():
    request = ChallengeLivenessRequest.model_validate(_body(
        blur_min_variance=1.0,
        brightness_min=2.0,
        brightness_max=3.0,
        min_side_px=4.0,
        liveness_threshold=0.5,
        center_tolerance=0.2,
        fill_ratio_far_min=0.1,
        fill_ratio_far_max=0.9,
        fill_ratio_near_min=0.1,
        fill_ratio_near_max=0.9,
        min_scale_growth=1.1,
        min_distance=0.0,
        same_subject_max_distance=1.5,
    ))
    assert request.same_subject_max_distance == 1.5
    assert request.fill_ratio_far_max == 0.9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_api_challenge_schemas.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.api.challenge_schemas'`.

- [ ] **Step 3: Write the schemas**

Create `app/api/challenge_schemas.py`:

```python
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
```

- [ ] **Step 4: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_api_challenge_schemas.py -q`
Expected: PASS, 10 tests.

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 290 passed, 1 skipped. The OpenAPI contract test must still pass — these models are not reachable from any route yet, so the spec is unchanged.

- [ ] **Step 6: Commit**

```bash
git add app/api/challenge_schemas.py tests/test_api_challenge_schemas.py
git commit -m "feat(api): add challenge liveness request and response schemas"
```

---

## Task 7: The route, the error handler, and the OpenAPI baseline

Wires everything into one HTTP operation. The new router lives in its own module rather than in `app/api/routes.py` for two reasons: `routes.py` is already 500+ lines with 17 operations, and it still imports the legacy `app.matching`/`app.pipeline`/`app.imaging` trees — the new code must import only the clean-architecture ones, and a separate file makes that checkable at a glance.

**A note on the test doubles, because it will bite otherwise.** `FakeFacePipeline` returns a bbox covering the centre half of the frame, so `fill_ratio` is always exactly **0.5** — which fails both default bands (`0.30–0.45` and `0.60–0.85`). It also returns an embedding seeded by pixel sum, so two different images give near-orthogonal vectors with cosine distance ≈ 1.0, which exceeds the `0.60` same-subject ceiling. API tests therefore send per-request overrides that widen both bands to `0.4–0.6` and lift `same_subject_max_distance` to `1.5`. The frames are 200×200 (far) and 400×400 (near), giving `min_side` 100 → 200 and `scale_growth` 2.0.

**Build the response bodies through the Pydantic models, not as hand-made dicts.** `laplacian_variance` and `mean_brightness` can hand back `np.float64`, which `json.dumps` refuses. Constructing `StepMeasurements` coerces every field to a plain `float`, so `model_dump()` is always JSON-safe. A dict built by hand would 500 on the first real OpenCV metric.

**Honest limitation to carry into the docs:** per-request overrides are *not* subject to the band-consistency invariant from Task 3 — that validator runs on `Settings`, not on the resolved per-request params. A client can therefore send a self-contradictory combination and get a flow nobody can pass. That is acceptable for a debugging affordance on an internal service, and it must be written down rather than papered over.

**Files:**
- Create: `app/api/challenge_routes.py`
- Modify: `app/main.py` (register the handler, include the router)
- Modify: `tests/contract/openapi_baseline.json` (regenerate)
- Test: `tests/test_api_challenge.py`

**Interfaces:**
- Consumes: `settings_dep`, `pipeline_dep`, `liveness_dep` (from `app/deps.py`); all of Task 6's schemas; `VerifyChallengeUseCase`, `ChallengeFailedError`, `ChallengeReport`, `StepReport`; `ChallengeParams`/`ChallengeRequest`/`ChallengeStepRequest`/`GateParams`/`ImageLimits`; `Base64ImageLoader`, `OpenCvImageDecoder`, `OpenCvFaceImageMetrics`.
- Produces: `router` (an `APIRouter` exported as `challenge_router` where imported), `challenge_failed_handler(request, exc) -> JSONResponse`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_api_challenge.py`:

```python
import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

URL = "/v1/faces/liveness/challenge"

# FakeFacePipeline's bbox always covers the centre half, so fill_ratio is
# always 0.5 and its embeddings are near-orthogonal between images. Widen
# both bands around 0.5 and lift the subject ceiling so the fake can pass.
WIDE = {
    "fill_ratio_far_min": 0.4,
    "fill_ratio_far_max": 0.6,
    "fill_ratio_near_min": 0.4,
    "fill_ratio_near_max": 0.6,
    "same_subject_max_distance": 1.5,
}


def _textured_b64(size: int) -> str:
    rng = np.random.default_rng(size)
    image = rng.integers(60, 200, size=(size, size, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _black_b64(size: int = 200) -> str:
    ok, buf = cv2.imencode(".png", np.zeros((size, size, 3), dtype=np.uint8))
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _body(*, far=None, near=None, **over) -> dict:
    body = {
        "steps": [
            {"challenge": "fit_oval", "image_base64": far or _textured_b64(200)},
            {"challenge": "approach", "image_base64": near or _textured_b64(400)},
        ],
        **WIDE,
    }
    body.update(over)
    return body


def _client(**app_state) -> TestClient:
    app = create_app(testing=True)
    for key, value in app_state.items():
        setattr(app.state, key, value)
    return TestClient(app)


def test_happy_path_returns_measurements_for_both_steps():
    with _client() as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ok"] is True
    assert [s["challenge"] for s in data["steps"]] == ["fit_oval", "approach"]
    assert all(s["ok"] for s in data["steps"])
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)
    assert data["steps"][0]["measurements"]["min_side_px"] == pytest.approx(100.0)
    assert data["steps"][1]["measurements"]["min_side_px"] == pytest.approx(200.0)
    assert data["cross_step"]["scale_growth"] == pytest.approx(2.0)
    assert data["cross_step"]["inter_frame_distance"] is not None
    assert data["liveness_score"] == pytest.approx(0.95)


def test_response_does_not_leak_an_identity():
    """Spec section 11: this endpoint binds to no face_id and no embedding."""
    with _client() as client:
        data = client.post(URL, json=_body()).json()
    assert "face_id" not in data
    assert "embedding" not in data


# --- Review Focus #1 -------------------------------------------------------
def test_reversed_steps_are_rejected_with_422():
    body = _body()
    body["steps"] = [body["steps"][1], body["steps"][0]]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


# --- Review Focus #2 -------------------------------------------------------
def test_duplicate_labels_are_rejected_with_422():
    body = _body()
    body["steps"][1]["challenge"] = "fit_oval"
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


def test_single_step_is_rejected_with_422():
    body = _body()
    body["steps"] = body["steps"][:1]
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422


def test_default_bands_reject_the_fake_pipelines_mid_range_framing():
    """Without the overrides, fill_ratio 0.5 is outside the far band."""
    body = _body()
    for key in WIDE:
        body.pop(key)
    with _client() as client:
        response = client.post(URL, json=body)
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "fit_oval.fill_ratio"
    assert "face too close" in data["detail"]
    # The rejection still carries the numbers the client coaches from.
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)
    assert data["steps"][0]["ok"] is False
    assert len(data["steps"]) == 1, "step 2 was never reached"


def test_insufficient_growth_is_reported_as_a_cross_step_failure():
    # Same size twice -> growth 1.0, below the 1.30 floor.
    with _client() as client:
        response = client.post(URL, json=_body(near=_textured_b64(201)))
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "cross_step.scale_growth"
    assert data["cross_step"]["scale_growth"] == pytest.approx(201.0 / 200.0, rel=1e-3)
    assert [s["ok"] for s in data["steps"]] == [True, True]


def test_spoof_score_is_reported_on_the_first_step():
    from app.pipeline.fake_liveness import FakeLivenessChecker

    with _client(liveness=FakeLivenessChecker(force_spoof=True)) as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 422
    assert response.json()["failed_check"] == "fit_oval.liveness_score"


# --- Review Focus #4 -------------------------------------------------------
def test_unavailable_liveness_model_returns_503_not_500():
    from app.pipeline.fake_liveness import UnavailableLivenessChecker

    with _client(liveness=UnavailableLivenessChecker()) as client:
        response = client.post(URL, json=_body())
    assert response.status_code == 503
    data = response.json()
    assert data["failed_check"] == "fit_oval.liveness_ready"
    assert data["steps"][0]["measurements"]["liveness_score"] is None
    assert data["steps"][0]["measurements"]["fill_ratio"] == pytest.approx(0.5)


def test_undetectable_face_reports_an_all_none_step():
    with _client() as client:
        response = client.post(URL, json=_body(far=_black_b64()))
    assert response.status_code == 422
    data = response.json()
    assert data["failed_check"] == "fit_oval.face_detection"
    assert data["steps"][0]["measurements"] == {
        "min_side_px": None, "blur_variance": None, "brightness": None,
        "center_offset": None, "fill_ratio": None, "liveness_score": None,
    }


def test_invalid_base64_returns_400_with_the_plain_detail_body():
    """400 has no failed_check: nothing was measurable, so there is
    nothing for the client to coach from -- only "that image is unusable"."""
    with _client() as client:
        response = client.post(URL, json=_body(far="not-base64-at-all!!"))
    assert response.status_code == 400
    data = response.json()
    assert data == {"detail": "fit_oval: invalid image_base64"}


def test_the_endpoint_writes_nothing_to_the_store():
    """Spec section 3: no store side effects."""
    app = create_app(testing=True)
    with TestClient(app) as client:
        before = client.get("/v1/faces/count").json()["count"]
        assert client.post(URL, json=_body()).status_code == 200
        after = client.get("/v1/faces/count").json()["count"]
    assert before == after == 0


def test_every_failable_check_has_a_documented_failed_check_value():
    """Spec section 12 contract row: the enum must stay exhaustive.

    If a future check is added to a challenge chain, this fails until the
    value is added here AND to the table in docs/CLIENT_API.md.
    """
    from app.application.params import ChallengeParams, GateParams, ImageLimits
    from app.domain.checks.chains import (
        build_approach_chain,
        build_cross_step_chain,
        build_fit_oval_chain,
    )

    params = ChallengeParams(
        gate=GateParams(blur_min_variance=50.0, brightness_min=40.0,
                        brightness_max=220.0, min_side_px=80.0,
                        liveness_threshold=0.5),
        limits=ImageLimits(max_side=640, max_bytes=5_000_000),
        center_tolerance=0.08, fill_far_min=0.30, fill_far_max=0.45,
        fill_near_min=0.60, fill_near_max=0.85, min_scale_growth=1.30,
        min_distance=0.05, same_subject_max_distance=0.60,
    )
    produced = {f"fit_oval.{c.name}" for c in build_fit_oval_chain(params)}
    produced |= {f"approach.{c.name}" for c in build_approach_chain(params)}
    produced |= {f"cross_step.{c.name}" for c in build_cross_step_chain(params)}
    produced |= {"fit_oval.face_detection", "approach.face_detection"}

    per_step = (
        "face_detection", "min_side", "face_crop", "blur", "brightness_min",
        "brightness_max", "centered", "fill_ratio", "liveness_ready",
        "liveness_score",
    )
    documented = {f"{step}.{name}" for step in ("fit_oval", "approach")
                  for name in per_step}
    documented |= {
        "cross_step.scale_growth",
        "cross_step.inter_frame_distance",
        "cross_step.same_subject",
    }
    assert produced == documented


def test_no_image_data_is_logged(caplog):
    far = _textured_b64(200)
    with caplog.at_level("INFO"):
        with _client() as client:
            assert client.post(URL, json=_body(far=far)).status_code == 200
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert far[:32] not in logged, "base64 must never reach the logs"
    assert "image_base64" not in logged
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_api_challenge.py -q`
Expected: FAIL — every test returns 404, because the route does not exist.

- [ ] **Step 3: Write the route module**

Create `app/api/challenge_routes.py`:

```python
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


def _log(outcome: str, report: ChallengeReport, failed_check: str | None = None) -> None:
    """One line per request, every measurement, numbers only.

    This line is the sole dataset for retuning the thresholds, so it
    carries each step's measurements and not just the summary.

    The frames are biometric PII and this service has no authentication
    layer, so nothing derived from the image bytes — not the base64, not
    its length, not a hash — goes into a log line.
    """
    per_step = " ".join(
        "{}[{}]={}".format(
            report_.challenge,
            "ok" if report_.ok else "fail",
            ",".join(f"{k}={v}" for k, v in sorted(report_.measurements.items())),
        )
        for report_ in report.steps
    )
    logger.info(
        "challenge outcome=%s failed_check=%s steps=%d growth=%s distance=%s score=%s %s",
        outcome,
        failed_check or "-",
        len(report.steps),
        report.scale_growth,
        report.inter_frame_distance,
        report.liveness_score,
        per_step,
    )


async def challenge_failed_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Turn a ChallengeFailedError into the enriched rejection body."""
    assert isinstance(exc, ChallengeFailedError)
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
    return JSONResponse(status_code=status, content=body.model_dump())


@router.post(
    "/v1/faces/liveness/challenge",
    response_model=ChallengeLivenessResponse,
    responses={
        422: {"model": ChallengeRejectedResponse},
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
    _log("ok", report)
    score = report.liveness_score
    if score is None:  # pragma: no cover - the chain requires a score to pass
        raise DependencyUnavailableError("liveness score unavailable")
    return ChallengeLivenessResponse(
        liveness_score=score,
        steps=_steps(report.steps),
        cross_step=_cross_step(report),
    )
```

- [ ] **Step 4: Wire it into the app**

In `app/main.py`, add the imports:

```python
from app.api.challenge_routes import challenge_failed_handler
from app.api.challenge_routes import router as challenge_router
from app.application.errors import ChallengeFailedError
```

and in `create_app`, after `_register_exception_handlers(app)`:

```python
    app.add_exception_handler(ChallengeFailedError, challenge_failed_handler)
    app.include_router(challenge_router)
```

The `ChallengeFailedError` handler must be registered *after* `_register_exception_handlers` so the specific handler is in place alongside the generic domain-error ones. Order between the two does not actually matter — FastAPI dispatches on exact exception type, and `ChallengeFailedError` is not a subclass of any mapped domain error — but keep it after for readability.

- [ ] **Step 5: Run the new tests**

Run: `.venv/bin/python -m pytest tests/test_api_challenge.py -q`
Expected: PASS, 14 tests.

- [ ] **Step 6: Watch the contract test fail, then regenerate the baseline**

Run: `.venv/bin/python -m pytest tests/test_openapi_contract.py -q`
Expected: FAIL — the new path and component schemas are not in the baseline. **This failure is the point:** confirm the diff names only the new operation and the new components, and touches nothing about the 13 existing paths. If it reports a change to an existing path, stop and fix the route — something leaked.

Then regenerate:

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

Expected: `14 paths` (13 existing + the new one).

- [ ] **Step 7: Review the baseline diff**

Run: `git diff --stat tests/contract/openapi_baseline.json`
Confirm by eye with `git diff tests/contract/openapi_baseline.json | grep '^-' | head -40` that the removed lines are only re-indentation/ordering, not a changed existing operation.

- [ ] **Step 8: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: 304 passed, 1 skipped.

- [ ] **Step 9: Refresh the knowledge graph**

Run: `graphify update .`

- [ ] **Step 10: Commit**

```bash
git add app/api/challenge_routes.py app/main.py \
        tests/contract/openapi_baseline.json tests/test_api_challenge.py \
        graphify-out
git commit -m "feat(api): add POST /v1/faces/liveness/challenge"
```

---

## Task 8: Documentation

The mobile team builds the client from these docs and nothing else, so three things have to be right or the integration fails in the field: the **client oval targets** (the client's guide oval must be *tighter* than the server band, or users will land just outside it and never know why), the **`failed_check` vocabulary** (the client's coaching copy is a lookup on these exact strings), and the **limitations** (so nobody builds a payment flow on a liveness result that binds to no identity).

Three corrections to the spec's §5 enum, discovered while reading the code, must land in the docs rather than in a mapping table — `failed_check` is derived from `check.name`, so the code's names are the truth:

| Spec §5 said | Actual | Why |
| --- | --- | --- |
| `fit_oval.min_size` | `fit_oval.min_side` | `MinSizeCheck.name == "min_side"`. |
| (absent) | `*.face_crop` | `FaceCropCheck` is unconditional in `build_quality_chain`. |
| (absent) | `*.liveness_ready` | `LivenessReadyCheck` fires on 503, not 422. |

**Files:**
- Modify: `docs/CLIENT_API.md` (new endpoint section after `POST /v1/faces/liveness`, plus the "Server defaults (reference)" table)
- Modify: `docs/LIVENESS_API.md` (a "Challenge-response variant" section and a cross-link)
- Modify: `README.md` (endpoint list)

**Interfaces:** Consumes the finished behaviour from Tasks 1–7. Produces no code.

- [ ] **Step 1: Add the endpoint section to `docs/CLIENT_API.md`**

Insert after the `POST /v1/faces/liveness` section (before `PUT /v1/faces/{face_id}`), matching the file's existing heading and table style:

````markdown
### `POST /v1/faces/liveness/challenge` — Two-step challenge liveness

A MyID-style guided flow. The client asks the user to do two things and sends
one frame for each: fit the face inside a guide oval, then move closer.
Stateless — no session, no nonce; the whole decision is made from the two
images in a single request.

**Body**

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `steps` | array of 2 objects | yes | Exactly two, in order: `fit_oval` then `approach`. |
| `steps[].challenge` | `"fit_oval"` \| `"approach"` | yes | The step label. |
| `steps[].image_base64` | string | yes | Base64 (bare or `data:` URL). |

Optional overrides, all `null` by default (meaning "use the server default"):
`blur_min_variance`, `brightness_min`, `brightness_max`, `min_side_px`,
`liveness_threshold`, `center_tolerance`, `fill_ratio_far_min`,
`fill_ratio_far_max`, `fill_ratio_near_min`, `fill_ratio_near_max`,
`min_scale_growth`, `min_distance`, `same_subject_max_distance`.

> The order of `steps` is validated. `[approach, fit_oval]` and
> `[fit_oval, fit_oval]` are both rejected with `422` before any image is
> decoded.

**`200 OK`**

```json
{
  "ok": true,
  "liveness_score": 0.94,
  "steps": [
    {
      "challenge": "fit_oval",
      "ok": true,
      "measurements": {
        "min_side_px": 168.0,
        "blur_variance": 143.2,
        "brightness": 121.4,
        "center_offset": 0.021,
        "fill_ratio": 0.38,
        "liveness_score": 0.94
      }
    },
    {
      "challenge": "approach",
      "ok": true,
      "measurements": {
        "min_side_px": 302.0,
        "blur_variance": 210.5,
        "brightness": 118.9,
        "center_offset": 0.033,
        "fill_ratio": 0.71,
        "liveness_score": 0.97
      }
    }
  ],
  "cross_step": { "scale_growth": 1.80, "inter_frame_distance": 0.14 }
}
```

`liveness_score` is the **minimum** of the per-step scores, not the mean: with
only two frames a mean would let one convincing frame carry a weak one.

**Rejections**

Unlike every other endpoint, `422` and `503` here return an enriched body so
the client can coach the user instead of just saying "failed":

```json
{
  "detail": "face framing failed: face too far (fill_ratio=0.210 < 0.300)",
  "failed_check": "fit_oval.fill_ratio",
  "steps": [ { "challenge": "fit_oval", "ok": false, "measurements": { "...": null } } ],
  "cross_step": { "scale_growth": null, "inter_frame_distance": null }
}
```

Steps that were never reached are simply absent from `steps`.

`400` is the exception: an unreadable image yields the service-wide plain body
`{"detail": "fit_oval: invalid image_base64"}` with **no `failed_check`** —
nothing was measurable, so there is nothing to coach from.

**`failed_check` values**

| Value | HTTP | Meaning / client copy |
| --- | --- | --- |
| `<step>.face_detection` | 422 | No face found. "Yuzingiz ko'rinmayapti." |
| `<step>.min_side` | 422 | Face too few pixels. "Kameraga yaqinlashing." |
| `<step>.face_crop` | 422 | Degenerate crop — a server-side anomaly; retake. |
| `<step>.blur` | 422 | Out of focus. "Telefonni harakatsiz ushlang." |
| `<step>.brightness_min` | 422 | Too dark. "Yorug'roq joyga o'ting." |
| `<step>.brightness_max` | 422 | Too bright. "Yorug'lik to'g'ridan tushmasin." |
| `<step>.centered` | 422 | Off centre. "Yuzingizni o'rtaga joylashtiring." |
| `<step>.fill_ratio` | 422 | Wrong distance — read `detail` for which way: "face too far" vs "face too close". |
| `<step>.liveness_ready` | **503** | Liveness model not loaded on the server. Not the user's fault. |
| `<step>.liveness_score` | 422 | Looks like a photo or a screen. |
| `cross_step.scale_growth` | 422 | Did not move closer. "Yaqinlashing." |
| `cross_step.inter_frame_distance` | 422 | The two frames are near-identical — a still image replayed. |
| `cross_step.same_subject` | 422 | The two frames are different people. |

`<step>` is `fit_oval` or `approach`. The two `fill_ratio` directions share one
`failed_check`; the `detail` text is what distinguishes them.

**Client guide-oval targets**

The client's on-screen oval must be **tighter** than the server band, so that a
user who fills the oval lands comfortably inside it. Target the oval height at
these fractions of the camera preview height:

| Step | Client oval height | Server accepts `fill_ratio` |
| --- | --- | --- |
| `fit_oval` | ≈ **0.37** | 0.30 – 0.45 |
| `approach` | ≈ **0.72** | 0.60 – 0.85 |

`fill_ratio` and `center_offset` are both normalised by frame **height**, so
these targets hold for any aspect ratio. Keep the face centred within
`center_offset` ≤ 0.08 (≈ 8% of frame height from the centre).

> **Overrides bypass the band check.** The server validates at startup that
> `fill_ratio_near_min / fill_ratio_far_max ≥ min_scale_growth`, so the
> configured bands are always jointly satisfiable. Per-request overrides are
> **not** validated this way — a contradictory combination produces a flow no
> user can pass. They are a debugging affordance, not a tuning surface.

**What a `200` does and does not prove**

It proves a live face was in front of *this* camera for *these* two frames. It
does **not** bind to any identity: there is no `face_id` and no embedding in
the response, and nothing ties this result to a later `/v1/faces/verify` or
`/v1/faces/search` call. Do not treat a `200` here as authorisation for a
subsequent request about a particular person.
````

- [ ] **Step 2: Extend the "Server defaults (reference)" table**

In the same file, add to that table:

```markdown
| `challenge_center_tolerance` | 0.08 | Max face-centre offset, in frame heights |
| `challenge_fill_far_min` / `_max` | 0.30 / 0.45 | `fit_oval` fill-ratio band |
| `challenge_fill_near_min` / `_max` | 0.60 / 0.85 | `approach` fill-ratio band |
| `challenge_min_scale_growth` | 1.30 | Required face growth between the two steps |
| `challenge_same_subject_max_distance` | 0.60 | Derived: `1 − face_match_threshold`. Not configurable. |
```

- [ ] **Step 3: Add the honest section to `docs/LIVENESS_API.md`**

Append after the existing "Scope & limitations" section:

````markdown
## Challenge-response variant

`POST /v1/faces/liveness/challenge` is a guided two-step alternative to this
endpoint: one frame framed inside an oval, one frame close to the camera. Full
request/response reference lives in [CLIENT_API.md](CLIENT_API.md). What
follows is what it actually buys, and what it does not.

**What each part contributes**

| Mechanism | What it defeats |
| --- | --- |
| `LivenessScoreCheck` (MiniFASNet v2, per frame) | Print and screen texture — moiré, paper grain, specular sheen. **This carries almost the whole anti-spoof decision.** |
| `ScaleGrowthCheck` (cross-step) | A photo taped in place: a mounted print cannot comply with "move closer". |
| `InterFrameDistanceCheck` (cross-step) | Sending the same frame twice. |
| `SameSubjectCheck` (cross-step) | Swapping subjects between the two steps. |
| Framing checks | Not anti-spoof at all — they guarantee the crop MiniFASNet sees is large, centred and in focus. |

**The approach step is not a depth proof.** Moving straight toward a centred
camera produces no motion parallax: the planarity residual that
`/v1/faces/liveness` relies on tracks the nose *keypoint*, and under pure
z-translation a centred nose does not move radially relative to the other
landmarks. A real face and a flat print both measure `0.0000` at every
distance from 70 cm to 15 cm. There is therefore deliberately **no** planarity
or view-change check in the cross-step chain — one would reject every genuine
user. If geometric 3D evidence is wanted later, it needs a head-rotation step,
which was considered and declined for this version.

**Out of scope, by decision.** The threat model is photo and screen
presentation only. Replaying a recording of a genuine session, a deepfake, and
a virtual camera all pass, because the endpoint is stateless and never issues
a challenge the attacker could not have predicted. Closing that needs
server-issued nonces and session state.

**No identity binding.** See the corresponding note in CLIENT_API.md.
````

- [ ] **Step 4: Add a threshold-tuning note to `docs/LIVENESS_API.md`**

Append:

````markdown
## Tuning the challenge thresholds

Each challenge request logs one line, numbers only — no image bytes, no
lengths, no hashes:

```
challenge outcome=rejected failed_check=cross_step.scale_growth steps=2 growth=1.12 distance=0.19 score=0.91
```

To tune against real traffic: collect these lines, histogram `growth` for
`outcome=ok` versus `outcome=rejected`, and move `CHALLENGE_MIN_SCALE_GROWTH`
to sit below the 5th percentile of genuine users. The same for `score` against
`LIVENESS_THRESHOLD`.

Whenever you move a band, the startup invariant must still hold:

```
challenge_fill_near_min / challenge_fill_far_max >= challenge_min_scale_growth
```

Defaults: `0.60 / 0.45 = 1.333 >= 1.30`. If it fails, the service refuses to
start rather than shipping a flow nobody can pass.
````

- [ ] **Step 5: Add the endpoint to the README list**

In `README.md`, in the endpoint list, add next to the existing liveness entry:

```markdown
- `POST /v1/faces/liveness/challenge` — guided two-step liveness (oval, then move closer). See [docs/CLIENT_API.md](docs/CLIENT_API.md).
```

- [ ] **Step 6: Cross-check the documented `failed_check` table against the test**

The exhaustive set is already pinned in code by
`test_every_failable_check_has_a_documented_failed_check_value` (Task 7).
Open that test and compare its `per_step` tuple and `cross_step.*` literals
against the `failed_check` table you just wrote, line by line. The table must
list every value in the test (with `<step>` standing in for
`fit_oval`/`approach`) and nothing more.

Run: `.venv/bin/python -m pytest tests/test_api_challenge.py -k documented -q`
Expected: PASS. If it fails, a chain changed — update the test literal *and*
the table together; never relax the assertion.

- [ ] **Step 7: Run the full suite one last time**

Run: `.venv/bin/python -m pytest -q`
Expected: 304 passed, 1 skipped.

- [ ] **Step 8: Commit**

```bash
git add docs/CLIENT_API.md docs/LIVENESS_API.md README.md
git commit -m "docs: document the challenge-response liveness endpoint"
```

---

## Done

Final state: `POST /v1/faces/liveness/challenge` live, 304 passed / 1 skipped,
OpenAPI baseline at 14 paths, and three docs telling the mobile team exactly
what to build and exactly what the result does not prove.

Known-open, by decision, not by oversight:

- **No liveness↔identity binding** (spec §11). The response carries no
  `face_id` and no embedding, and nothing ties a `200` to a later verify or
  search. This is the first thing to fix next.
- **No geometric 3D proof.** A head-rotation step was declined twice; the
  anti-spoof decision rests on a small public `minifasnet_v2.onnx`.
- **Stateless by design**, so recorded-session replay is not addressed.
- **Per-request overrides are unvalidated** against the band invariant.
