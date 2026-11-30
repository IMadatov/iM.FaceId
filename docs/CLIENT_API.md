# iM.FaceId — Client API Reference

Base URL (local Compose): `http://127.0.0.1:8000`  
Interactive docs: `http://127.0.0.1:8000/docs`  
Content-Type for bodies: `application/json`  
Auth: none (internal network only)

Unknown JSON fields are rejected (`extra=forbid`) → **422**.

---

## Conventions

### Images

Image endpoints require `image_base64`:

- Raw base64 of PNG/JPEG bytes, **or**
- Data URL: `data:image/png;base64,...`

Decoded size must stay under server `MAX_UPLOAD_BYTES` (default 5 MB). Images are resized so the longest side ≤ `MAX_IMAGE_SIDE` (default 640).

### Shared image request fields

Used by enroll, update, search, verify:

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `image_base64` | string | **required** | Face photo |
| `liveness` | bool | `false` | If `true`, run quality + MiniFASNet before business logic |
| `blur_min_variance` | number \| null | server env | Used only when `liveness=true`; `0` disables blur check |
| `brightness_min` | number \| null | server env | `0` disables low-brightness check |
| `brightness_max` | number \| null | server env | `255` disables high-brightness check |
| `min_side_px` | number \| null | server env | Min face bbox side; `0` disables |
| `liveness_threshold` | number \| null | server env | MiniFASNet live-class cutoff |

Omit a key (or send `null`) → server `.env` default.

### Errors

Response shape: `{ "detail": "<message>" }` (string) or FastAPI validation detail (array/object).

| Status | When |
|--------|------|
| **400** | Bad / empty / oversized / undecodable image; `min_size < 2` on groups |
| **404** | Unknown `face_id` or rebuild `run_id` |
| **409** | Group rebuild already running |
| **422** | No face / multiple faces; quality fail; liveness fail; invalid JSON / unknown fields |
| **503** | Pipeline/store/liveness model unavailable |

Quality vs spoof: both **422**, but `detail` mentions `quality`/`blur`/… vs `liveness`.

### Typical client flow

1. `POST /v1/faces` → store `face_id`
2. Optional: `POST /v1/faces/{id}/verify` or `POST /v1/faces/search`
3. Optional fraud clustering: `POST /v1/faces/groups/rebuild` → poll status → `POST /v1/faces/groups/list`
4. `DELETE /v1/faces/{id}` when done

---

## Endpoints

### `GET /health`

Liveness of API dependencies (models + vector store).

**Response 200**

```json
{ "status": "ok", "detail": null }
```

**503** — pipeline or store not ready.

---

### `GET /v1/stats`

```json
{
  "faces_count": 12,
  "store_ok": true,
  "pipeline_ok": true
}
```

---

### `GET /v1/faces/count`

```json
{ "count": 12 }
```

---

### `POST /v1/faces` — Enroll

Register a new face. Returns a new UUID `face_id`.

**Request**

```json
{
  "image_base64": "<base64>",
  "liveness": false,
  "blur_min_variance": null,
  "brightness_min": null,
  "brightness_max": null,
  "min_side_px": null,
  "liveness_threshold": null
}
```

**Response 201**

```json
{
  "face_id": "550e8400-e29b-41d4-a716-446655440000",
  "liveness_score": null
}
```

`liveness_score` is set only when `liveness` was `true`.

**curl**

```bash
IMG=$(base64 -w0 face.png)
curl -s -X POST "$BASE/v1/faces" \
  -H 'Content-Type: application/json' \
  -d "{\"image_base64\":\"$IMG\",\"liveness\":true}"
```

---

### `POST /v1/faces/check` — Preflight check

Same image gates as enroll (decode, detect, optional quality/liveness). Does **not** store a face and does **not** return an embedding.

**Request**

Same body as enroll.

**Response 200**

```json
{
  "ok": true,
  "liveness_score": null
}
```

`liveness_score` is set only when `liveness` was `true`.

**curl**

```bash
IMG=$(base64 -w0 face.png)
curl -s -X POST "$BASE/v1/faces/check" \
  -H 'Content-Type: application/json' \
  -d "{\"image_base64\":\"$IMG\",\"liveness\":true}"
```

Errors match enroll for the shared pipeline (invalid image, no face, quality, liveness).

---

### `POST /v1/faces/liveness` — Passive multi-frame liveness

Passive multi-frame liveness. Send 2–`liveness_max_frames` (default 5) frames
of the same person as `images_base64`. No face is stored, no embedding is
returned.

The request passes only when **all** of these clear:

1. Mean per-frame anti-spoof score ≥ `liveness_threshold`.
2. Max pairwise embedding cosine distance ≥ `liveness_min_distance` — rejects
   a static photo or screen held to the camera, whose frames are near-identical.
3. **Motion parallax (planarity).** A homography fit to the four near-coplanar
   keypoints (eyes, mouth corners) predicts where the nose should land in the
   other frame; a flat photo reprojects its nose almost perfectly, a real head
   does not. This residual is only meaningful once the head has actually
   turned, so it is gated by two settings together:
   - `liveness_min_view_change` — minimum observed head turn before the
     parallax residual is trusted at all.
   - `liveness_min_planarity` — minimum max-pairwise nose-reprojection
     residual once the turn is large enough to judge.

**Client implication:** frame variation alone is not enough — the frames need
a genuine head rotation. The scale is log face-aspect ratio: the default
`liveness_min_view_change` of `0.025` is roughly **13° of yaw**; a real face
turning that far scores about `0.10` on the planarity residual, well above the
`0.06` floor, while a **5° wobble reaches only `0.009`** and is rejected as
"not enough head movement" before planarity is even checked. A capture of
**straight → right → left → straight works well; three frontal selfies do
not.** Set `liveness_min_planarity` to `0` to disable both this check and the
view-change gate (e.g. when the deployed model pack provides no keypoints).

**Request**

```json
{
  "images_base64": ["<base64>", "<base64>"],
  "blur_min_variance": null,
  "brightness_min": null,
  "brightness_max": null,
  "min_side_px": null,
  "liveness_threshold": null,
  "liveness_min_distance": null,
  "liveness_min_planarity": null,
  "liveness_min_view_change": null
}
```

Optional fields override the server defaults when non-null.

**Response 200**

```json
{
  "ok": true,
  "liveness_score": 0.97,
  "frame_count": 3,
  "inter_frame_distance": 0.11,
  "planarity_residual": 0.16
}
```

| Field | Type | Description |
|-------|------|-------------|
| `ok` | boolean | Always `true` on a 200 (failures come back as error status codes). |
| `liveness_score` | number | Mean per-frame anti-spoof score. |
| `frame_count` | integer | Number of frames evaluated. |
| `inter_frame_distance` | number | Max pairwise embedding cosine distance across frames. |
| `planarity_residual` | number \| null | Max pairwise nose-reprojection residual. `null` when the planarity check was relaxed to `0`. |

**Errors:** `400` invalid/oversized frame; `422` validation (fewer than 2 or
more than `liveness_max_frames` frames, unknown field), no/multiple faces in a
frame, quality failure, mean score below threshold, frames too similar, head
did not turn enough to judge parallax ("not enough head movement"), or no
parallax detected once turned enough ("face looks flat"); `503` liveness model
not installed, or the face model pack exposes no keypoints (planarity check
cannot run — set `liveness_min_planarity` to `0` to disable it).

---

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

> **Both frames must be sent at the same pixel dimensions and the same
> orientation.** `cross_step.scale_growth` compares the two frames' face
> bounding boxes in absolute pixels, not as a fraction of frame size — so if
> the second frame is a different resolution or orientation than the first,
> the server reads that as the face shrinking or growing independent of how
> far the user actually moved, and a compliant user can be rejected with
> `cross_step.scale_growth` with no way to fix it on their end. Capture both
> steps with the same camera resolution and the same device orientation.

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

When the request itself is invalid (step order, duplicate labels, wrong count), `422` returns FastAPI's standard validation-error body where `detail` is a **list** of error objects. In this case, `failed_check`, `steps`, and `cross_step` are absent. **Branch on the type of `detail`:** a string means a challenge rejection (coaching context available), a list means the request was malformed (a client bug).

A reversed step order (`[approach, fit_oval]`) produces:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [ "body" ],
      "msg": "Value error, steps must be exactly ['fit_oval', 'approach'] in that order"
    }
  ]
}
```

A wrong step count produces `loc: ["body", "steps"]` with `msg` either
`"List should have at least 2 items after validation, not 1"` or `"...at
most 2 items..., not 3"`.

Note what is **not** in these bodies: pydantic normally attaches the whole
validated request (`input`) and extra context (`ctx`) to each error. Both
images are biometric PII and this service has no authentication layer, so
the service strips `input` and `ctx` from every validation error, service-wide
— only `type`, `loc`, and `msg` are returned.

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

---

### `PUT /v1/faces/{face_id}` — Update

Replace embedding for an existing face. Same body as enroll.

**Response 200**

```json
{
  "face_id": "550e8400-e29b-41d4-a716-446655440000",
  "updated": true,
  "liveness_score": null
}
```

**404** — face not found.

---

### `POST /v1/faces/{face_id}/verify` — 1:1 verify

Compare probe image to one enrolled face.

**Request** (enroll fields + optional match cutoff)

```json
{
  "image_base64": "<base64>",
  "liveness": false,
  "match_threshold": null
}
```

**Response 200**

```json
{
  "face_id": "550e8400-e29b-41d4-a716-446655440000",
  "match": true,
  "score": 0.87,
  "threshold": 0.4,
  "liveness_score": null
}
```

`match` is `score >= threshold`. `threshold` is the effective value (client override or server default, usually `0.40`).

---

### `POST /v1/faces/search` — 1:N search

Find similar enrolled faces (duplicate / lookalike check).

**Request**

```json
{
  "image_base64": "<base64>",
  "liveness": false,
  "limit": null,
  "min_score": null
}
```

| Field | Notes |
|-------|--------|
| `limit` | Top-K; default `5`, clamped to max `20` |
| `min_score` | Min cosine score; default `0.40` |

**Response 200**

```json
{
  "results": [
    { "face_id": "...", "score": 0.91 },
    { "face_id": "...", "score": 0.55 }
  ],
  "threshold": 0.4,
  "liveness_score": null
}
```

`threshold` echoes the effective `min_score`.

---

### `POST /v1/faces/list` — List face IDs

**Request**

```json
{
  "limit": null,
  "offset": 0
}
```

| Field | Notes |
|-------|--------|
| `limit` | Default `100`, max `1000` |
| `offset` | ≥ `0` |

**Response 200**

```json
{
  "face_ids": ["...", "..."],
  "total": 42,
  "limit": 100,
  "offset": 0
}
```

---

### `GET /v1/faces/{face_id}` — Exists check

**Response 200**

```json
{ "face_id": "...", "exists": true }
```

**404** — not found.

---

### `DELETE /v1/faces/{face_id}` — Delete one

**Response 200**

```json
{ "face_id": "...", "deleted": true }
```

**404** — not found.

---

### `DELETE /v1/faces` — Clear all

Wipes every embedding. No body. Use only from a trusted backend.

**Response 200**

```json
{ "cleared": true, "deleted_count": 42 }
```

Does **not** clear Postgres group-run tables; run a new rebuild after wipe if needed.

---

### `POST /v1/faces/groups/rebuild` — Start group rebuild

Async ANN-graph clustering job. Returns immediately.

**Request**

```json
{
  "min_score": null,
  "min_size": null,
  "top_k": null
}
```

| Field | Notes |
|-------|--------|
| `min_score` | Edge / similarity floor (default `0.40`) |
| `min_size` | Min faces per group (default `2`, must be ≥ `2`) |
| `top_k` | ANN neighbors per face (default `20`, ≥ `1`) |

**Response 202**

```json
{ "run_id": "...", "status": "running" }
```

**409** — another rebuild is already in progress.  
**400** — invalid `min_size` / args.

---

### `GET /v1/faces/groups/rebuild` — List rebuild runs

Newest `started_at` first. No body.

**Response 200**

```json
{
  "runs": [
    {
      "run_id": "...",
      "status": "completed",
      "threshold": 0.4,
      "top_k": 20,
      "min_size": 2,
      "face_count": 100,
      "group_count": 12,
      "error": null,
      "started_at": "2026-10-16T05:00:00",
      "finished_at": "2026-10-16T05:00:05"
    }
  ]
}
```

`status` values include: `pending`, `running`, `completed`, `failed` (and similar).

---

### `GET /v1/faces/groups/rebuild/{run_id}` — Rebuild status

Same object as one element of `runs` above.

**404** — unknown `run_id`.

Poll until `status` is `completed` or `failed`.

---

### `POST /v1/faces/groups/list` — Read groups snapshot

Returns groups from the latest **completed** rebuild (not live O(n²)).

**Request**

```json
{ "min_size": null }
```

`min_size` filters returned groups (default `2`). Values `< 2` → **400**.

**Response 200**

```json
{
  "threshold": 0.4,
  "groups": [
    { "face_ids": ["id-a", "id-b"], "size": 2 }
  ],
  "run_id": "...",
  "built_at": "2026-10-16T05:00:05"
}
```

If no rebuild has completed yet: `groups: []`, `run_id` / `built_at` null.

---

## Pseudocode (client)

```text
function enroll(imageBytes, opts = {}):
  body = { image_base64: base64(imageBytes), ...opts }
  r = HTTP POST /v1/faces  JSON body
  assert r.status == 201
  return r.json.face_id

function verify(faceId, imageBytes, opts = {}):
  r = HTTP POST /v1/faces/{faceId}/verify  JSON { image_base64, ...opts }
  return r.json   # { match, score, threshold, liveness_score }

function search(imageBytes, opts = {}):
  r = HTTP POST /v1/faces/search  JSON { image_base64, ...opts }
  return r.json.results

function rebuildGroups(opts = {}):
  r = HTTP POST /v1/faces/groups/rebuild  JSON opts   # may be {}
  assert r.status == 202
  runId = r.json.run_id
  loop:
    s = HTTP GET /v1/faces/groups/rebuild/{runId}
    if s.json.status in {completed, failed}: return s.json
    sleep(500ms)

function listGroups(opts = {}):
  r = HTTP POST /v1/faces/groups/list  JSON opts     # may be {}
  return r.json.groups
```

---

## `/v2` Endpoints — Gender Classification

The `/v2/faces` and `/v2/faces/check` endpoints behave identically to their `/v1` counterparts but add a gender probability field to the response.

### Gender probability: `is_male_gender_procent`

This field contains a probability that the detected face is male, expressed as a **fraction from 0.0 to 1.0** (not 0 to 100, despite the name).

- `0.0` means very likely female
- `0.5` means equally likely male or female
- `1.0` means very likely male
- `0.7` means approximately 70% likely male

**Important:** This service returns a probability only. It applies **no threshold** and assigns **no label** — your system decides whether to treat a probability as male, female, or uncertain.

### Request body

Identical to `/v1`:

```json
{
  "image_base64": "<base64>",
  "liveness": false,
  "blur_min_variance": null,
  "brightness_min": null,
  "brightness_max": null,
  "min_side_px": null,
  "liveness_threshold": null
}
```

### `/v2/faces` — Enroll with gender

**Response 201**

```json
{
  "face_id": "550e8400-e29b-41d4-a716-446655440000",
  "liveness_score": null,
  "is_male_gender_procent": 0.73
}
```

Identical to `/v1/faces` except `is_male_gender_procent` is always present.

**503** — gender model not installed. Run `python scripts/download_gender_model.py`.

### `/v2/faces/check` — Preflight check with gender

Same image gates as enroll. Does **not** store a face.

**Response 200**

```json
{
  "ok": true,
  "liveness_score": null,
  "is_male_gender_procent": 0.73
}
```

**503** — gender model not installed.

### `/v2/faces/{face_id}` — Update with gender

Updates an existing face with a new image and returns gender probability.

**Response 200**

```json
{
  "face_id": "550e8400-e29b-41d4-a716-446655440000",
  "updated": true,
  "liveness_score": null,
  "is_male_gender_procent": 0.73
}
```

**404** — face not found.

**503** — gender model not installed.

### Quality gating

The `/v2` endpoints mirror `/v1`'s gating exactly: quality checks run only when `liveness: true`. **A default `/v2/faces/check` request skips blur, brightness, and size checks** and will return a confident probability for a 40-pixel motion-blurred face.

This is intentional: `/v2` is a strict superset of `/v1`'s response, not a stricter API. Callers who want a trustworthy gender probability should send `liveness: true`, which turns on quality gates as it does on `/v1`.

### Stability

`/v1` is completely unchanged: its latency, behavior, and response format are unaffected. The two versions coexist indefinitely; `/v1` is not deprecated.

---

## Server defaults (reference)

Clients may override per request; these are typical env defaults:

| Setting | Default | Meaning |
|---------|---------|---------|
| Match threshold | `0.40` | 1:1 verify cosine-score cutoff |
| Search min score / limit | `0.40` / `5` (max `20`) | 1:N search floor and result cap |
| List limit | `100` (max `1000`) | Max face IDs per `/v1/faces/list` page |
| Liveness threshold | `0.50` | Minimum mean anti-spoof score |
| `liveness_min_distance` | `0.05` | Minimum inter-frame embedding cosine distance |
| `liveness_min_planarity` | `0.06` | Minimum nose-reprojection residual once turned enough. `0` disables both this and the view-change gate below |
| `liveness_min_view_change` | `0.025` | Minimum head turn (≈ 13° of yaw) before the planarity residual is trusted |
| Blur min variance | `50` | Minimum Laplacian variance of the face crop |
| Brightness | `40`–`220` | Allowed mean brightness range of the face crop |
| Min face side | `80` px | Minimum face bounding-box side |
| Groups min size / ANN top-k | `2` / `20` | Minimum faces per group / ANN neighbours searched |
| `challenge_center_tolerance` | 0.08 | Max face-centre offset, in frame heights |
| `challenge_fill_far_min` / `_max` | 0.30 / 0.45 | `fit_oval` fill-ratio band |
| `challenge_fill_near_min` / `_max` | 0.60 / 0.85 | `approach` fill-ratio band |
| `challenge_min_scale_growth` | 1.30 | Required face growth between the two steps |
| `challenge_same_subject_max_distance` | 0.60 | Derived: `1 − face_match_threshold`. **Not configurable.** |

---

## OpenAPI

Prefer generating typed clients from the live schema:

```text
GET http://127.0.0.1:8000/openapi.json
```

Or use Swagger UI **Try it out** at `/docs` while implementing.
