# iM.FaceId — Challenge-Response Liveness Endpoint (Design)

**Date:** 2026-10-29  
**Status:** Approved (pending implementation plan)  
**Project:** iM.FaceId  
**Parent:** [2026-10-05-im-faceid-webapi-design.md](./2026-10-05-im-faceid-webapi-design.md)  
**Related:** [2026-10-26-multiframe-liveness-endpoint-design.md](./2026-10-26-multiframe-liveness-endpoint-design.md), [2026-10-14-face-image-quality-gate-design.md](./2026-10-14-face-image-quality-gate-design.md), [2026-10-28-clean-architecture-solid-design.md](./2026-10-28-clean-architecture-solid-design.md)

## 1. Intent

Add a **client-guided, two-step capture** flow modelled on MyID: the user is told to
place their face in an oval, then to move closer to the camera. The server receives
the two resulting frames and verifies that the capture is consistent with a real
person performing those actions.

The existing `POST /v1/faces/liveness` is **passive**: it hopes the subject happens
to move. This endpoint is **active**: the client instructs the subject, so the
server can require a specific, measurable change between the two frames.

This ships as a **new, standalone endpoint** `POST /v1/faces/liveness/challenge`.
The existing `/v1/faces/liveness` and `/v1/faces/check` are **not changed**.

**Success looks like:** a client captures one framed frame and one close-up frame,
posts both, and a `200` means every per-frame and cross-step check passed. A printed
photo or phone screen is rejected with `422`, and the response body carries the
measured numbers either way so the provisional thresholds can be tuned on real
captures.

## 2. What the two steps actually buy

This section records a finding that shaped the design, because the obvious reading
of the flow is wrong and would otherwise be re-derived incorrectly later.

**"Move closer" does not produce motion parallax.** `max_planarity_residual()`
tracks the *nose keypoint*, not nose size. Under pure translation toward the camera
a nose on the optical axis does not move radially relative to the eye/mouth plane,
so the residual is identically zero — for a real face and for a flat photo alike.
Worse, step 1 centres the face, which drives the residual *toward* zero by design.

Simulated with the project's own `app/domain/planarity.py` (pinhole projection,
63 mm interocular, nose 25 mm off the eye/mouth plane):

| Capture | `planarity` | `view_change` |
|---|---|---|
| Real face, 60 → 30 cm approach, centred | **0.0000** | 0.0000 |
| Flat photo, 60 → 30 cm approach, centred | **0.0000** | 0.0000 |
| Real face, approach, nose 100 mm off-axis | 0.0753 | 0.0000 |
| Real face, 15° yaw at 50 cm | **0.1117** | 0.0345 |
| Flat photo, 15° yaw at 50 cm | 0.0000 | 0.0345 |

The result holds at every distance (70 → 15 cm) and for every modelled facial
depth. This is a property of perspective projection, not an untuned threshold.
`app/domain/planarity.py:14` already states the rule we overlooked: *"The score only
means something when the head actually turned. Callers must gate on observed
motion."*

**Therefore the approach step contributes:**

1. A large, sharp crop for the texture-based MiniFASNet model, which is where print
   grain and screen moiré become visible (`liveness_crop_scale = 2.7`).
2. A forced scale change, which defeats a fixed or mounted photograph.
3. A better embedding, incidentally.

**It does not contribute geometric 3D proof.** Under this design the anti-spoof
decision rests almost entirely on `minifasnet_v2.onnx`, a small public model.

MyID can afford the same two steps because its own published material describes a
purpose-built, ISO 30107-3-certified neural network (FAR 0.00001, FRR 0.04) plus
filters for blur, multiple faces, eye open/closed, colour, and **head rotation**
(<https://myid.uz/ru/tech/>). Our texture model is weaker than theirs, so we carry
strictly less margin than MyID does.

**Accepted.** The product decision is two steps now. Section 11 records the gap and
the design keeps the chain list open so a `turn_head` step can be added later
without reworking existing code.

## 3. Goals and success criteria

| Goal | Success |
|------|---------|
| Two labelled steps | Body carries `steps: [{challenge, image_base64}]` for `fit_oval` then `approach` |
| Exactly two images | One best frame per step; client selects it locally |
| Framing verified | Face is centred and fills the configured band for that step |
| Approach verified | Face scale grows by at least `challenge_min_scale_growth` between steps |
| Same subject | The two frames match under the service's own matching rule |
| Not a replay | The two frames are not near-identical |
| Diagnosable | Every measured value is returned on success **and** on rejection |
| Stable client contract | `failed_check` is a documented, machine-readable enum |
| No store side effects | No face is written; no `face_id` or embedding is returned |
| Docs + tests | `CLIENT_API.md` + README updated; domain, use-case and API tests |

**Non-goals:** server-side sessions or nonces; defeating replay of a previously
recorded genuine session; deepfake or virtual-camera defence; blink or smile
challenges; a reference client; changing any existing endpoint; binding the
liveness result to enrol/verify (see §11).

## 4. Constraints (agreed)

| Decision | Choice |
|----------|--------|
| Scope | Backend API only; the mobile team builds the client |
| Challenges | `fit_oval`, then `approach` — two steps, MyID-equivalent |
| Threat model | Printed photo and phone/monitor screen presentation |
| Out of threat model | Replay of a recorded genuine session; deepfake; virtual camera |
| Server state | **Stateless.** No session store, no Redis, no nonce |
| Images per request | Exactly 2 — one per step |
| Frame order | Request order is the capture order; `approach` is the near frame |
| API surface | New standalone endpoint; existing endpoints untouched |
| Route module | New `app/api/challenge_routes.py`, not `app/api/routes.py` |
| Thresholds | Ship provisional, tuned later from telemetry |

### Why stateless

Server-issued nonces only buy resistance to replay of a *recorded genuine session*,
which is explicitly out of the threat model. The oval overlay and progress ring must
run at capture framerate on the device regardless, so the client already owns the
real-time loop. Adding session state would buy nothing against a held-up photo and
would introduce storage, expiry and cleanup that the service does not otherwise need.

## 5. API contract

### Request

```http
POST /v1/faces/liveness/challenge
```

```json
{
  "steps": [
    { "challenge": "fit_oval", "image_base64": "<framed frame>" },
    { "challenge": "approach", "image_base64": "<close-up frame>" }
  ],

  "blur_min_variance": null,
  "brightness_min": null,
  "brightness_max": null,
  "min_side_px": null,
  "liveness_threshold": null,
  "center_tolerance": null,
  "fill_ratio_far_min": null,
  "fill_ratio_far_max": null,
  "fill_ratio_near_min": null,
  "fill_ratio_near_max": null,
  "min_scale_growth": null,
  "same_subject_max_distance": null
}
```

- `steps` must contain exactly the two challenges, in that order. Any other
  sequence is a `422` validation error. Validating the order (rather than reading
  the labels positionally) is what lets a third step be appended later without
  changing the shape.
- Override fields are `null` by default and fall back to settings, matching the
  existing `FaceImageRequest` convention (`app/api/schemas.py:4`).
- The client must send the **best** frame it captured for each step. There is no
  per-step redundancy: one blurred frame fails the request.

### Response — `200`

```json
{
  "ok": true,
  "liveness_score": 0.81,
  "steps": [
    {
      "challenge": "fit_oval",
      "ok": true,
      "measurements": {
        "min_side_px": 142.0, "blur_variance": 180.3, "brightness": 128.1,
        "center_offset": 0.04, "fill_ratio": 0.38, "liveness_score": 0.81
      }
    },
    {
      "challenge": "approach",
      "ok": true,
      "measurements": {
        "min_side_px": 268.0, "blur_variance": 210.7, "brightness": 131.4,
        "center_offset": 0.05, "fill_ratio": 0.71, "liveness_score": 0.93
      }
    }
  ],
  "cross_step": {
    "scale_growth": 1.89,
    "inter_frame_distance": 0.11
  }
}
```

`liveness_score` at the top level is the **minimum** of the per-step scores — the
weakest frame decides, so a single good frame cannot carry a bad one.

There is one distance, not two. With exactly two frames `max_pairwise_distance` is
a single number, and `InterFrameDistanceCheck` and `SameSubjectCheck` read it from
opposite sides (§7). Reporting it twice under two names would imply two independent
measurements, so `inter_frame_distance` is the only field.

### Response — `422`

```json
{
  "detail": "cross_step: face did not grow enough (scale_growth=1.08 < 1.30)",
  "failed_check": "cross_step.scale_growth",
  "steps": [ "...measurements collected before the failure..." ],
  "cross_step": { "scale_growth": 1.08 }
}
```

This deliberately departs from the service-wide `{"detail": "..."}` error body.
The thresholds in §8 ship untuned, and the requests that tune them are precisely
the rejected ones. Without the numbers, a rejected genuine student is an
unactionable report.

HTTP status codes are unchanged from the rest of the service (§7); only the body is
richer.

### `failed_check` enum

Stable strings, for client-side message lookup:

```
fit_oval.face_detection      fit_oval.min_size        fit_oval.blur
fit_oval.brightness_min      fit_oval.brightness_max  fit_oval.centered
fit_oval.fill_ratio          fit_oval.liveness_score
approach.face_detection      approach.min_size        approach.blur
approach.brightness_min      approach.brightness_max  approach.centered
approach.fill_ratio          approach.liveness_score
cross_step.scale_growth      cross_step.inter_frame_distance
cross_step.same_subject
```

## 6. Architecture

```
Client
  │  POST /v1/faces/liveness/challenge
  ▼
app/api/challenge_routes.py
  │  schema validation (two steps, correct order)
  ▼
VerifyChallengeUseCase                       app/application/use_cases/
  │  Base64ImageLoader.load(...)            ← InvalidImageError          → 400
  │  detector.detect_bgr(...)               ← FaceDetectionError         → 422
  │  build Frame(image, detected, metrics, scorer)
  │
  │  for each step, in order:
  │     run build_fit_oval_chain / build_approach_chain
  │     record measurements into StepReport   ← always, pass or fail
  │
  │  run build_cross_step_chain over FrameSequence[far, near]
  │
  │  on any domain error:
  │     raise ChallengeFailedError(report, cause)
  ▼
exception handler → status from `cause` type, body from `report`
```

**Layering.** Domain checks are unchanged in kind: they take a `Frame` or a
`FrameSequence`, and raise a domain error or return `None`. They do not know about
reports, HTTP, or steps. The use case is what accumulates measurements and wraps a
domain error into `ChallengeFailedError`. This keeps `app/domain/` free of
application concerns, consistent with the clean-architecture work in flight.

## 7. Domain checks

### New per-frame checks — `app/domain/checks/framing.py`

| Check | Measurement | Rejects |
|---|---|---|
| `FaceCenteredCheck(tolerance)` | `center_offset` = ‖bbox centre − frame centre‖ ÷ frame height | Face off to one side of the oval |
| `FaceFillRatioCheck(minimum, maximum)` | `fill_ratio` = bbox height ÷ frame height | Face too far away or too close for this step |

Both read frame dimensions from `Frame.image_bgr.shape`. **No port change is
required** — `FaceDetector.detect_bgr` keeps its current signature.

A new file rather than an addition to `quality.py`: quality is about the image
(sharp, lit, large enough), framing is about geometry (where the face sits). The
error taxonomy in §9 depends on the client being able to tell those apart.

### New sequence checks — added to `app/domain/checks/motion.py`

| Check | Condition | Rejects |
|---|---|---|
| `ScaleGrowthCheck(min_growth)` | `near.min_side ÷ far.min_side ≥ min_growth` | Fixed or mounted photograph |
| `SameSubjectCheck(max_distance)` | `max_pairwise_distance ≤ max_distance` | Face swapped between steps |

Both belong with the existing inter-frame checks: they are statements about what
changed between frames.

### Reused unchanged

`build_quality_chain()`, `LivenessReadyCheck`, `LivenessScoreCheck`,
`InterFrameDistanceCheck`.

### The distance band

`InterFrameDistanceCheck` is a **floor** (frames must differ — a replayed still
fails) and `SameSubjectCheck` is a **ceiling** (frames must be one person). Together
they bound the distance into a band:

```
min_distance  ≤  max_pairwise_distance  ≤  same_subject_max_distance
   0.05                                          0.60
```

The floor alone lets an attacker clear `fit_oval` with their own face and `approach`
with a photo of someone else. The ceiling closes that. Neither check is sufficient
alone; the band must be configured as a band, and a config where the floor exceeds
the ceiling must fail fast at startup rather than reject every request.

### New chain builders — `app/domain/checks/chains.py`

```python
build_fit_oval_chain(params)   -> list[FrameCheck]
build_approach_chain(params)   -> list[FrameCheck]
build_cross_step_chain(params) -> list[SequenceCheck]
```

Each follows the existing `build_*_chain(params)` convention: loosely typed
`params`, attribute reads only, no application imports. Adding `turn_head` later
means adding a fourth builder; none of these three change.

## 8. Configuration

New settings on `app/config.py`, all provisional:

| Setting | Default | Basis |
|---|---|---|
| `challenge_center_tolerance` | `0.08` | 8 % of frame height of play around centre |
| `challenge_fill_far_min` | `0.30` | Face comfortably inside the oval at arm's length |
| `challenge_fill_far_max` | `0.45` | |
| `challenge_fill_near_min` | `0.60` | Close enough for the texture model to see print grain |
| `challenge_fill_near_max` | `0.85` | Leaves headroom before the face is cropped by the frame |
| `challenge_min_scale_growth` | `1.30` | 50 cm → 35 cm is ≈ 1.43×; 1.30 leaves tolerance |
| `challenge_same_subject_max_distance` | *derived* | `1.0 − face_match_threshold` = `0.60` |

**`same_subject_max_distance` is derived, not duplicated.** `face_match_threshold`
is a cosine *similarity* (`is_match(score, threshold)` is `score >= threshold` over
`cosine_similarity`, `app/domain/matching/cosine.py`), so the distance equivalent is
`1 − threshold`. Deriving it means "same subject" always means "would match under
this service's own rule", and retuning matching cannot silently desynchronise the
two. The override field still allows a per-request value.

### Band consistency

The fill bands and the growth floor must not contradict each other. With
`fill_far ∈ [0.30, 0.45]` and `fill_near ∈ [0.60, 0.85]`, the worst-case growth a
band-passing capture can show is `0.60 ÷ 0.45 = 1.33`, just above the `1.30` floor.
The bands therefore do the work and `ScaleGrowthCheck` is a safety net rather than a
second, conflicting gate. **Any retuning must preserve
`fill_near_min ÷ fill_far_max ≥ min_scale_growth`**, or captures will exist that
satisfy both bands and still fail — rejections no operator can explain. A startup
assertion enforces this.

## 9. Error handling

Checks run cheapest-and-clearest first, so the reported failure is the most
actionable one: decode → detect → quality → framing → liveness → cross-step. The
first failure stops evaluation; measurements gathered up to that point are returned.

| Cause | HTTP | Error type | Client message intent |
|---|---|---|---|
| Malformed base64 / unsupported image | 400 | `InvalidImageError` | technical |
| No face found | 422 | `FaceDetectionError` | "Yuzingiz ko'rinmayapti" |
| Blur, brightness, min size | 422 | `ImageQualityError` | "Yorug'roq joyga o'ting" |
| Off-centre, outside fill band | 422 | **`FaceFramingError`** *(new)* | "Yuzingizni oval ichiga joylashtiring" |
| Liveness score, scale growth, same subject | 422 | `LivenessFailedError` | "Tekshiruvdan o'tmadi" |
| Liveness model not loaded | 503 | `DependencyUnavailableError` | technical |

`FaceFramingError` is new and sits beside `ImageQualityError` in
`app/domain/errors.py`, registered in the `app/main.py` handler map. Without it the
client cannot distinguish "too blurry" from "outside the oval" and will give the
user the wrong instruction — the single most common cause of a stuck capture loop.

`ChallengeFailedError` is an **application**-layer error carrying the report and the
originating domain error. The handler reads the HTTP status from the cause's type,
so status codes stay consistent with the rest of the service while the body is
enriched.

## 10. Telemetry

One structured log line per request: all measurements, the outcome, and
`failed_check` when rejected.

**No image data is logged** — numbers only. The frames are biometric PII and the
service has no authentication layer (README: internal network only).

This line is the sole tuning dataset for §8. The implementation plan includes a
follow-up task to revisit the thresholds once real captures exist; until then they
are provisional and should be treated as such in any accuracy claim.

## 11. Known gaps

**The liveness result is not bound to any identity operation.** `LivenessResponse`
returns no `face_id` and no embedding (`app/api/schemas.py:78`), and this endpoint
keeps that shape. An attacker can therefore pass the challenge with their own face
and then call `/v1/faces/check` with a photograph of someone else. The two calls
share nothing the server checks.

This is **known and deliberately deferred** — the agreed sequence is to ship the
challenge endpoint first and address binding afterwards. It is recorded here so the
gap is not mistaken for an oversight: until it is closed, a `200` from this endpoint
proves only that *someone* live performed the capture, not that they are the subject
of any subsequent request.

The likely fix is a single endpoint that verifies liveness and performs the
enrol/search/verify from the same pixels. The design above keeps that open: the use
case already holds both decoded frames and their embeddings when it returns, so the
identity operation can be added without changing the checks or the chains.

**Also absent, relative to MyID's published filter list:** multiple-face detection
(`FaceDetector.detect_bgr` returns a single face, so this needs a port change),
eye open/closed state, and a colour/greyscale check against printed photos.

**And, per §2:** no geometric 3D proof. That requires a `turn_head` step.

## 12. Testing

| Layer | Approach |
|---|---|
| Domain checks | Pure unit tests, no I/O — follows `tests/test_domain_checks.py` |
| Geometry | The §2 pinhole projector becomes a deterministic fixture: real face vs flat photo at a range of distances, asserting `ScaleGrowthCheck` behaviour on known numbers |
| Band consistency | A test asserting `fill_near_min ÷ fill_far_max ≥ min_scale_growth` on shipped defaults, so a future retune cannot silently break §8 |
| Use case | Stub detector and scorer — follows `StubDetector` / `FixedIdentity` in `tests/test_application_single_frame.py` |
| API | `create_app(testing=True)` with `FakeFacePipeline` / `FakeLivenessChecker`: `200` shape, `422` shape *including measurements*, `400`, `503`, and step-order validation |
| Contract | `failed_check` enum coverage — every check that can fail emits a value in the documented set |

Implementation follows the project's TDD workflow.

## 13. Client integration notes

To be carried into `CLIENT_API.md` for the mobile team.

**The server never sees the client's oval.** It checks `center_offset` and
`fill_ratio` against the §8 bands. If the on-screen oval is *wider* than the server's
band, a user can fill the oval perfectly and still be rejected, with nothing on
screen explaining why.

**The client oval must be slightly tighter than the server band.** Target the middle
of each band, not its edge:

| Step | Server band | Client oval target |
|---|---|---|
| `fit_oval` | `fill_ratio ∈ [0.30, 0.45]` | ≈ `0.37` of frame height |
| `approach` | `fill_ratio ∈ [0.60, 0.85]` | ≈ `0.72` of frame height |

The client advances a step only once its own, tighter condition holds; the server
band then has margin on both sides for the difference between the previewed frame
and the transmitted one.

Each step transmits **one** frame — the best the client captured while its condition
held. There is no server-side retry across frames.
