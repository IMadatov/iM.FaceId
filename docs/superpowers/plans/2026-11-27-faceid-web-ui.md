# iM.FaceId Web UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An Angular single-page app, served by the FastAPI service behind an env flag, that exercises every endpoint of the iM.FaceId API including webcam-driven multi-frame and two-step challenge liveness.

**Architecture:** Angular standalone-component SPA in `web/`, built to static assets and mounted into FastAPI via `StaticFiles` at `/ui`, gated on a new `WEB_UI_ENABLED` setting that is off by default. One typed API-client service wraps all endpoints; one camera service owns `getUserMedia` and frame capture; one panel component per endpoint cluster. Same origin, so no CORS middleware is added.

**Tech Stack:** Angular (CLI, standalone components, `HttpClient`), TypeScript, Karma/Jasmine via `ng test`, FastAPI `StaticFiles`, pytest for the backend and contract tests, multi-stage Docker.

**Spec:** `docs/superpowers/specs/2026-11-27-faceid-web-ui-design.md`

## Global Constraints

- **The code is the source of truth, not `docs/CLIENT_API.md`.** That doc is stale for `POST /v1/faces/liveness`. Take request/response shapes from `app/api/schemas.py` and `app/api/challenge_schemas.py`.
- **No API behaviour changes.** No new routes, no changed routes, no schema edits. `tests/test_openapi_contract.py` pins the path signature and must stay green.
- **UI copy is English.** No i18n framework, no translation layer. The Uzbek coaching strings are displayed verbatim only where the challenge contract prescribes them, as string literals.
- **Optional override fields send `null` when the user has not set them.** Never omit-and-substitute a client-side default. `null` means "server default".
- **Server thresholds are display hints only.** Hardcoded values drive oval geometry and the frame-picker cap; the server's 422 is the only authority on pass/fail.
- **No image persistence anywhere.** No `localStorage`, no logging of frames or base64, no analytics. Frames live in component memory for the duration of a request.
- **`pytest` and `docker compose up` must work for someone who never installs npm.**
- **Mount path is `/ui`.** It cannot shadow `/v1`, `/health`, `/docs`, `/openapi.json`.
- **Angular project name is `im-faceid-web`**, so the build output is `web/dist/im-faceid-web/browser`.
- **The app is zoneless; all async-written component state must be a `signal()`.** The Angular 22 scaffold has no zone.js, so a plain property mutated inside an HTTP `subscribe` callback updates the object but never re-renders — the panel silently shows stale data and no error is raised. Discovered in Task 5. Applies to every panel and to `CameraService`. See ruling R6.
- **Routing is hash-based** — `provideRouter(routes, withHashLocation())`. Starlette's `html=True` does directory-index fallback, not SPA fallback, so path-style routes 404 on refresh. See ruling R5.
- **Component file names follow the current Angular CLI convention** (`app.ts`, not `app.component.ts`). Where this plan writes `app.component.ts` it means the scaffold's actual `app.ts`. Shared components live in `web/src/app/shared/`.
- Server defaults to hardcode as hints: `liveness_max_frames` 5, `challenge_fill_far_min/_max` 0.30/0.45, `challenge_fill_near_min/_max` 0.60/0.85, `challenge_center_tolerance` 0.08, client oval height fractions 0.37 (`fit_oval`) and 0.72 (`approach`), `max_upload_bytes` 5_000_000, `max_image_side` 640.

## Review Focus

Five conditions the spec implies that no feature task would naturally test. Each has its test assigned to the task that owns the code.

1. **Page served over `http://<lan-ip>:8000`** — `getUserMedia` is unavailable in an insecure context and throws or hangs with no browser prompt. Expected: every camera panel shows an explanatory banner and disables capture, rather than looking broken. → Task 6.
2. **Camera frame larger than `MAX_UPLOAD_BYTES` (5 MB decoded)** — a 4K webcam JPEG at quality 1.0 clears that easily, and the server answers 400 for every capture. Expected: frames are downscaled to `max_image_side` 640 before encoding, so a high-resolution camera works unchanged. → Task 6.
3. **Challenge steps captured at different resolution or orientation** — `cross_step.scale_growth` compares absolute bbox pixels, so a mid-flow resolution change rejects a compliant user with no way to recover. Expected: both steps are captured from one locked video track at identical dimensions. → Task 9.
4. **Liveness model not loaded on the server** — 503, surfacing as `<step>.liveness_ready` on the challenge endpoint. Expected: presented as a server configuration problem naming `scripts/download_liveness_model.py`, never as user error or a coaching prompt. → Task 5.
5. **422 whose `detail` is an array** (malformed request — step order, wrong frame count) — rendering it through the coaching map would print a nonsense prompt or `undefined`. Expected: branch on `detail`'s type; an array renders as a developer-facing validation error list. → Task 5.

---

## File Structure

**Backend (Python):**
- Modify `app/config.py` — add `web_ui_enabled`, `web_ui_dist` to `Settings`.
- Modify `app/main.py` — conditional `StaticFiles` mount in `create_app`.
- Create `tests/test_web_ui_mount.py` — mount gating and OpenAPI non-interference.
- Create `tests/test_client_api_doc.py` — guards `docs/CLIENT_API.md` against schema drift.
- Modify `docs/CLIENT_API.md` — correct the `/v1/faces/liveness` section.
- Modify `Dockerfile`, `Dockerfile.gpu`, `.dockerignore`, `docker-compose.yml`.
- Modify `tests/test_docker_contract.py` — assert the node build stage.

**Frontend (`web/src/app/`):**
- `api/models.ts` — request/response interfaces mirroring the pydantic schemas.
- `api/face-id-api.service.ts` — one method per endpoint.
- `api/api-error.ts` — normalises the three error body shapes.
- `api/coaching.ts` — `failed_check` → user-facing copy.
- `camera/camera.service.ts` — `getUserMedia`, secure-context detection, frame capture.
- `camera/camera-preview.component.ts` — video element plus optional guide oval overlay.
- `panels/diagnostics/`, `panels/faces/`, `panels/matching/`, `panels/liveness/`, `panels/challenge/`, `panels/groups/` — one component per cluster.
- `shared/json-result.component.ts` — renders a response or error consistently.
- `docs/WEB_UI_VERIFICATION.md` — manual webcam checklist.

---

### Task 1: Settings flag and gated static mount

**Files:**
- Modify: `app/config.py:53-60`
- Modify: `app/main.py:231-252`
- Test: `tests/test_web_ui_mount.py`

**Interfaces:**
- Produces: `Settings.web_ui_enabled: bool = False`, `Settings.web_ui_dist: str = "./web/dist/im-faceid-web/browser"`. `create_app(*, testing: bool = False)` signature unchanged.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_web_ui_mount.py
def test_web_ui_disabled_by_default():
    assert get_settings().web_ui_enabled is False

def test_no_ui_mount_when_flag_off(tmp_path, monkeypatch):
    # dist exists but flag off -> /ui must 404
    monkeypatch.setenv("WEB_UI_ENABLED", "false")
    app = create_app(testing=True)
    assert TestClient(app).get("/ui/").status_code == 404

def test_ui_mounted_when_flag_on(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>ui</html>", encoding="utf-8")
    monkeypatch.setenv("WEB_UI_ENABLED", "true")
    monkeypatch.setenv("WEB_UI_DIST", str(tmp_path))
    app = create_app(testing=True)
    r = TestClient(app).get("/ui/")
    assert r.status_code == 200 and "ui" in r.text

def test_ui_enabled_but_dist_missing_does_not_crash(monkeypatch):
    monkeypatch.setenv("WEB_UI_ENABLED", "true")
    monkeypatch.setenv("WEB_UI_DIST", "/nonexistent/path")
    app = create_app(testing=True)          # must not raise
    assert TestClient(app).get("/health").status_code in (200, 503)

def test_openapi_paths_unchanged_with_ui_mounted(monkeypatch, tmp_path):
    # a mount must not add paths to the pinned OpenAPI signature
    ...assert "/ui" not in spec["paths"] and "/ui/" not in spec["paths"]
```

`get_settings` is not cached, so `monkeypatch.setenv` takes effect per call.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_web_ui_mount.py -v`
Expected: FAIL — `Settings` has no attribute `web_ui_enabled`.

- [ ] **Step 3: Add the two settings to `Settings` in `app/config.py`**

`web_ui_enabled: bool = False` and `web_ui_dist: str = "./web/dist/im-faceid-web/browser"`, placed with the other non-grouped settings near `max_image_side`. No validator — a missing dist directory is handled at mount time, not startup, so a flag typo cannot stop the API from serving.

- [ ] **Step 4: Mount conditionally in `create_app` in `app/main.py`**

After `app.include_router(challenge_router)`, read `get_settings()`, and when `web_ui_enabled` is true **and** `Path(web_ui_dist).is_dir()`, call `app.mount("/ui", StaticFiles(directory=..., html=True), name="web-ui")`. When the flag is on but the directory is absent, log a warning naming the expected path and the `npm run build` that produces it, then continue. Import `StaticFiles` and `Path` at module top.

- [ ] **Step 5: Run the new tests and the contract suite**

Run: `.venv/bin/pytest tests/test_web_ui_mount.py tests/test_openapi_contract.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add app/config.py app/main.py tests/test_web_ui_mount.py
git commit -m "feat: serve the web UI from FastAPI behind WEB_UI_ENABLED"
```

---

### Task 2: Correct the stale `/v1/faces/liveness` client doc

**Files:**
- Modify: `docs/CLIENT_API.md:170-203`
- Test: `tests/test_client_api_doc.py`

**Interfaces:**
- Consumes: nothing. Produces: nothing consumed by later tasks. The doc becomes trustworthy for Task 3's hand-written models.

- [ ] **Step 1: Write the failing test**

A regression guard against exactly the drift that caused this task: every field name of the liveness request and response schema must appear somewhere in the doc.

```python
# tests/test_client_api_doc.py
from app.api.schemas import FaceLivenessRequest, LivenessResponse

def test_client_api_documents_every_liveness_field():
    text = (ROOT / "docs" / "CLIENT_API.md").read_text(encoding="utf-8")
    for name in (*FaceLivenessRequest.model_fields, *LivenessResponse.model_fields):
        # Backticked form only. A bare `name in text` is near-vacuous for
        # short fields -- LivenessResponse.ok would match "look", "token",
        # and so on, so the test would pass against an undocumented field.
        assert f"`{name}`" in text, f"CLIENT_API.md does not mention `{name}`"
```

Every field must therefore appear in backticks somewhere in the file, which is how the existing field tables already write them.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_client_api_doc.py -v`
Expected: FAIL — does not mention `liveness_min_planarity`.

- [ ] **Step 3: Rewrite the `POST /v1/faces/liveness` section**

Source of truth: `app/api/routes.py:180-282` and `app/config.py:27-38`. The section must state:
- the request fields `liveness_min_planarity` and `liveness_min_view_change` alongside the existing ones, in the request JSON block;
- the response field `planarity_residual`, and that it is `null` when the planarity check is relaxed to 0;
- that passing requires a genuine head rotation, not just frame variation — quote the scale from `app/config.py:33-38` (~0.025 ≈ 13° of yaw; a 5° wobble reaches only 0.009) and the working instruction from `docs/LIVENESS_API.md`: straight → right → left → straight works; three frontal selfies do not;
- the two added rejection reasons ("not enough head movement", "face looks flat") and the 503 when the model pack exposes no keypoints.
Add the new settings to the "Server defaults (reference)" table with their `app/config.py` values.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_client_api_doc.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add docs/CLIENT_API.md tests/test_client_api_doc.py
git commit -m "docs: document the planarity gate on /v1/faces/liveness"
```

---

### Task 3: Angular scaffold, typed models, API client service

**Files:**
- Create: `web/` (via Angular CLI), `web/src/app/api/models.ts`, `web/src/app/api/face-id-api.service.ts`
- Test: `web/src/app/api/face-id-api.service.spec.ts`
- Modify: `.gitignore`

**Interfaces:**
- Produces: `FaceIdApiService` with one method per endpoint, all returning `Observable<T>`:
  `health()`, `stats()`, `count()`, `enroll(req: FaceImageRequest)`, `check(req: FaceImageRequest)`, `update(faceId: string, req: FaceImageRequest)`, `exists(faceId: string)`, `delete(faceId: string)`, `clearAll()`, `list(req: FaceListRequest)`, `verify(faceId: string, req: FaceVerifyRequest)`, `search(req: FaceSearchRequest)`, `multiFrameLiveness(req: FaceLivenessRequest)`, `challenge(req: ChallengeLivenessRequest)`, `rebuildGroups(req: GroupRebuildRequest)`, `listRebuildRuns()`, `rebuildStatus(runId: string)`, `listGroups(req: GroupsListRequest)`.
- Produces: interfaces in `models.ts` named exactly after the pydantic classes — `FaceImageRequest`, `FaceVerifyRequest`, `FaceSearchRequest`, `FaceListRequest`, `FaceLivenessRequest`, `ChallengeLivenessRequest`, `ChallengeStep`, `GroupsListRequest`, `GroupRebuildRequest`, `HealthResponse`, `StatsResponse`, `CountResponse`, `FaceIdResponse`, `CheckResponse`, `UpdateResponse`, `DeleteResponse`, `ClearResponse`, `FaceExistsResponse`, `FaceListResponse`, `VerifyResponse`, `SearchHit`, `SearchResponse`, `LivenessResponse`, `FaceGroup`, `GroupsResponse`, `GroupRebuildAccepted`, `GroupRebuildStatus`, `GroupRebuildListResponse`, `ChallengeLivenessResponse`, `StepResult`, `StepMeasurements`, `CrossStepMeasurements`, `ChallengeRejectedResponse`. Field names and optionality mirror `app/api/schemas.py` and `app/api/challenge_schemas.py` exactly; `X | None` becomes `X | null`.
- Produces: `ChallengeName = 'fit_oval' | 'approach'`.

- [ ] **Step 1: Scaffold the Angular app**

Run: `mkdir -p web && cd web && npx -p @angular/cli ng new im-faceid-web --directory . --style=css --ssr=false --routing` (accept defaults otherwise). Set `baseHref` to `/ui/` in the build options of `web/angular.json`, so assets resolve under the mount path. Add a dev proxy (`web/proxy.conf.json`) routing `/v1` and `/health` to `http://127.0.0.1:8000`, wired into the `serve` target. Add `web/node_modules/` and `web/dist/` to `.gitignore`.

- [ ] **Step 2: Write the failing service tests**

Use `HttpTestingController`. Assert, at minimum:

```typescript
it('posts enroll to /v1/faces and returns face_id', ...)
it('sends explicit nulls for unset override fields', () => {
  // body must contain blur_min_variance: null — not absent, not a client default
  expect(req.request.body.blur_min_variance).toBeNull();
});
it('puts update to /v1/faces/{id}', ...)
it('posts verify to /v1/faces/{id}/verify', ...)
it('deletes all via DELETE /v1/faces with no body', ...)
it('gets rebuild status from /v1/faces/groups/rebuild/{run_id}', ...)
it('posts challenge steps in fit_oval then approach order', () => {
  expect(req.request.body.steps.map((s: ChallengeStep) => s.challenge))
    .toEqual(['fit_oval', 'approach']);
});
it('never writes image data to localStorage or sessionStorage', () => {
  // biometric PII: spy on both setItem and assert no call across an
  // enroll + challenge round trip
});
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — `FaceIdApiService` not found.

- [ ] **Step 4: Write `models.ts` and implement `FaceIdApiService`**

Service is `providedIn: 'root'`, takes `HttpClient`, and uses a relative base path (`''`) so requests go to the serving origin. Each method is a one-line `http.post`/`get`/`put`/`delete` with the typed response. No retry logic, no interceptors.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add web .gitignore
git commit -m "feat(web): scaffold Angular app with typed FaceId API client"
```

---

### Task 4: Error normalisation and the coaching map

**Files:**
- Create: `web/src/app/api/api-error.ts`, `web/src/app/api/coaching.ts`
- Test: `web/src/app/api/api-error.spec.ts`, `web/src/app/api/coaching.spec.ts`

**Interfaces:**
- Produces: `type NormalisedError = { kind: 'message'; status: number; detail: string } | { kind: 'validation'; status: number; errors: {type: string; loc: (string|number)[]; msg: string}[] } | { kind: 'challenge'; status: number; detail: string; failedCheck: string | null; steps: StepResult[]; crossStep: CrossStepMeasurements | null }`
- Produces: `normaliseError(err: HttpErrorResponse): NormalisedError`
- Produces: `coachingFor(failedCheck: string): { title: string; advice: string; serverFault: boolean }`

- [ ] **Step 1: Write the failing tests**

Covers Review Focus items 4 and 5.

```typescript
// api-error.spec.ts
it('treats a string detail as a message error', ...)          // {detail: "no face detected"}
it('treats an array detail as a validation error', ...)        // {detail: [{type, loc, msg}]}
it('treats a body with failed_check as a challenge rejection', ...)
it('classifies 400 with no failed_check as a message error, not a challenge one', ...)
it('survives a body that is not JSON at all', ...)             // proxy/gateway HTML
```

```typescript
// coaching.spec.ts
it('maps fit_oval.fill_ratio to distance advice', ...)
it('flags <step>.liveness_ready as serverFault', () => {
  expect(coachingFor('approach.liveness_ready').serverFault).toBe(true);
});
it('maps cross_step.same_subject', ...)
it('returns a generic entry for an unknown failed_check rather than undefined', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — modules not found.

- [ ] **Step 3: Implement `normaliseError`**

Discriminate in this order: a body with a `failed_check` key → `challenge`; `Array.isArray(body.detail)` → `validation`; `typeof body.detail === 'string'` → `message`; anything else → `message` with a synthesised detail from `err.status` and `err.statusText`. The `failed_check`-first order matters because a challenge rejection also carries a string `detail`.

- [ ] **Step 4: Implement `coachingFor`**

A record keyed by the suffix after the step prefix (`face_detection`, `min_side`, `face_crop`, `blur`, `brightness_min`, `brightness_max`, `centered`, `fill_ratio`, `liveness_ready`, `liveness_score`) plus the three `cross_step.*` keys, exactly as tabulated in `docs/CLIENT_API.md`. `advice` strings are the Uzbek copy from that table verbatim; `title` is English. `liveness_ready` sets `serverFault: true` and its advice names `scripts/download_liveness_model.py`. `fill_ratio` advice states that `detail` distinguishes too-far from too-close. Unknown keys return a generic English entry with `serverFault: false`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add web/src/app/api
git commit -m "feat(web): normalise the three API error shapes and map coaching copy"
```

---

### Task 5: Diagnostics and face-CRUD panels

**Files:**
- Create: `web/src/app/shared/json-result.component.ts`, `web/src/app/panels/diagnostics/diagnostics.component.ts`, `web/src/app/panels/faces/faces.component.ts`
- Modify: `web/src/app/app.component.ts`, `web/src/app/app.routes.ts`, `web/src/app/app.config.ts`
- Test: `web/src/app/panels/diagnostics/diagnostics.component.spec.ts`, `web/src/app/panels/faces/faces.component.spec.ts`

**Interfaces:**
- Consumes: `FaceIdApiService` (Task 3), `normaliseError` and `NormalisedError` (Task 4).
- Produces: `JsonResultComponent` with inputs `result: unknown | null` and `error: NormalisedError | null`; renders a `validation` error as a developer-facing list of `loc`/`msg` pairs and a `message` error as its detail string. Every later panel uses it.
- Produces: `OverrideFieldsComponent` — the shared override sub-form. Two-way binds a single `overrides` model object with the six keys `blur_min_variance`, `brightness_min`, `brightness_max`, `min_side_px`, `liveness_threshold`, and (when input `includeMatchThreshold` is true) `match_threshold`. Every value starts and stays `null` until the user edits that field. Tasks 7, 8, and 9 consume this exact component name rather than rebuilding the form.

Routing uses `provideRouter(routes, withHashLocation())` in `app.config.ts`. This is
required, not a preference: the UI is served by a Starlette `StaticFiles` mount, whose
`html=True` serves `index.html` for a directory request but returns 404 for any unknown
sub-path. Verified against the real build: `GET /ui/` → 200, `GET /ui/deep/client/route`
→ 404. Path-style routes would therefore 404 on refresh and on any bookmarked panel. A
server-side SPA catch-all is not the fix — the spec requires the UI be mounted rather
than added as routes, to keep the pinned OpenAPI path signature intact. Hash URLs
(`/ui/#/faces`) are never sent to the server, so the mount stays sufficient. See ruling R5.

Panels: diagnostics covers `GET /health`, `GET /v1/stats`, `GET /v1/faces/count`. Faces covers enroll, check, update, exists, delete, clear-all, and the paged `POST /v1/faces/list`, with a file picker producing base64 and a shared override-fields sub-form whose untouched inputs stay `null`.

- [ ] **Step 1: Write the failing tests**

```typescript
// diagnostics.component.spec.ts
it('renders faces_count from /v1/stats', ...)
it('renders a 503 health response as a message error', ...)

// faces.component.spec.ts
it('enrolls and displays the returned face_id', ...)
it('renders an array-detail 422 as a validation list, not a coaching prompt', ...)  // Review Focus 5
it('renders a 503 liveness failure as a server configuration problem naming the download script', ...)  // Review Focus 4
it('requires a typed confirmation before calling clearAll', () => {
  // DELETE /v1/faces wipes every embedding; a single click must not do it
});
it('sends the FileReader data URL unchanged, without stripping the prefix', ...)
it('pages /v1/faces/list and shows total, limit and offset from the response', ...)

// app.config.spec.ts
it('configures the router with hash location so deep links survive the StaticFiles mount', () => {
  // Location strategy must produce '/ui/#/faces', not '/ui/faces'
});
it('sends list limit as null when untouched and offset as 0', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — components not found.

- [ ] **Step 3: Implement `JsonResultComponent` and the two panels**

The clear-all control requires typing `DELETE ALL` to enable, per the destructive-action concern in the spec's Constraints. The override sub-form binds to `number | null` and leaves fields `null` until edited. File picker reads via `FileReader.readAsDataURL` and sends the data URL unchanged — the API accepts `data:` URLs.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add web/src/app
git commit -m "feat(web): add diagnostics and face CRUD panels"
```

---

### Task 6: Camera service with secure-context and frame-size handling

**Files:**
- Create: `web/src/app/camera/camera.service.ts`, `web/src/app/camera/camera-preview.component.ts`
- Test: `web/src/app/camera/camera.service.spec.ts`

**Interfaces:**
- Produces: `CameraService` with `isSecureContext(): boolean`, `start(): Promise<MediaStream>`, `stop(): void`, `captureFrame(): string` returning a base64 data URL, and `readonly track: MediaStreamTrack | null`.
- Produces: `CameraPreviewComponent` with inputs `stream: MediaStream | null`, `ovalHeightFraction: number | null`, and an `insecureContext` banner state. Draws the guide oval centred, at the given fraction of preview height, when the fraction is non-null.
- Owns Review Focus items 1 and 2.

- [ ] **Step 1: Write the failing tests**

```typescript
it('reports an insecure context when window.isSecureContext is false', ...)        // Review Focus 1
it('does not call getUserMedia in an insecure context', () => {
  // start() must reject with an explanatory error, not attempt capture
});
it('downscales a captured frame so its longest side is at most 640', () => {
  // a 3840x2160 source canvas must produce a frame whose longest side is 640
});                                                                                // Review Focus 2
it('produces a data URL under 5 MB decoded for a 4K source', ...)                  // Review Focus 2
it('captures successive frames at identical dimensions from one started track', ...)
it('stop() releases every track', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — `CameraService` not found.

- [ ] **Step 3: Implement `CameraService`**

`start()` checks `isSecureContext()` first and rejects with a message naming the HTTPS/localhost requirement before touching `navigator.mediaDevices`. `captureFrame()` draws the video onto an offscreen canvas scaled so the longest side is at most 640 — matching the server's `max_image_side`, which makes the 5 MB ceiling unreachable — and returns `canvas.toDataURL('image/jpeg', 0.92)`. Capture dimensions are computed once per `start()` and reused, so every frame from one session has identical dimensions.

- [ ] **Step 4: Implement `CameraPreviewComponent`**

Video element plus an absolutely-positioned SVG ellipse overlay. When `isSecureContext()` is false, render the banner instead of the video and emit nothing — the panels do not each reimplement this.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add web/src/app/camera
git commit -m "feat(web): camera capture with secure-context guard and 640px downscale"
```

---

### Task 7: Matching panels — verify and search

**Files:**
- Create: `web/src/app/panels/matching/matching.component.ts`
- Test: `web/src/app/panels/matching/matching.component.spec.ts`

**Interfaces:**
- Consumes: `FaceIdApiService.verify`/`search`, `JsonResultComponent`, the override sub-form from Task 5, `CameraService` for capture-from-webcam as an alternative to the file picker.

- [ ] **Step 1: Write the failing tests**

```typescript
it('shows match=true with score and the effective threshold from the response', ...)
it('renders search hits sorted as returned, with face_id and score', ...)
it('sends limit and min_score as null when untouched', ...)
it('renders an empty results array as "no matches" rather than a blank panel', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL

- [ ] **Step 3: Implement `MatchingComponent`**

Displays the server's echoed `threshold` next to the score rather than a hardcoded 0.40, since the response carries the effective value.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add web/src/app/panels/matching
git commit -m "feat(web): add 1:1 verify and 1:N search panels"
```

---

### Task 8: Multi-frame liveness panel with head-turn wizard

**Files:**
- Create: `web/src/app/panels/liveness/liveness.component.ts`
- Test: `web/src/app/panels/liveness/liveness.component.spec.ts`

**Interfaces:**
- Consumes: `CameraService`, `FaceIdApiService.multiFrameLiveness`, `normaliseError`.

This is the panel the stale doc would have got wrong. The capture sequence must coach an explicit head rotation — straight → right → left → straight — not "move slightly", because `liveness_min_view_change` 0.025 is roughly 13° of yaw and a 5° wobble scores only 0.009.

- [ ] **Step 1: Write the failing tests**

```typescript
it('prompts an explicit head turn, naming the direction per frame', () => {
  // prompts must include right and left turns, not just "hold still" or "move"
});
it('caps the frame count at 5 and refuses to submit fewer than 2', ...)
it('sends liveness_min_planarity and liveness_min_view_change as null when untouched', ...)
it('displays planarity_residual, and renders null as "planarity check disabled"', ...)
it('renders a 422 "face looks flat" detail as the spoof explanation', ...)
it('renders a 503 as a server configuration problem, not a capture failure', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL

- [ ] **Step 3: Implement `LivenessComponent`**

Frame picker capped at the hardcoded hint 5 (`liveness_max_frames`) with a minimum of 2, matching `FaceLivenessRequest.images_base64` `min_length=2`. Per-frame prompts cycle straight → right → left → straight. `planarity_residual: null` renders as "planarity check disabled (min_planarity = 0)" rather than blank.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add web/src/app/panels/liveness
git commit -m "feat(web): multi-frame liveness panel coaching a real head turn"
```

---

### Task 9: Challenge panel with guide oval

**Files:**
- Create: `web/src/app/panels/challenge/challenge.component.ts`
- Test: `web/src/app/panels/challenge/challenge.component.spec.ts`

**Interfaces:**
- Consumes: `CameraService`, `CameraPreviewComponent` (`ovalHeightFraction`), `FaceIdApiService.challenge`, `coachingFor`, `normaliseError`.
- Owns Review Focus item 3.

- [ ] **Step 1: Write the failing tests**

```typescript
it('captures both steps from one started track without restarting the camera', () => {
  // scale_growth compares absolute bbox pixels; a restart can change resolution
  // and reject a compliant user unrecoverably
});                                                                      // Review Focus 3
it('submits steps in fit_oval then approach order', ...)
it('uses oval height fraction 0.37 for fit_oval and 0.72 for approach', ...)
it('renders a failed_check through the coaching map with the Uzbek advice', ...)
it('renders a 400 with no failed_check as a plain message, not coaching', ...)
it('renders an array-detail 422 as a client-bug validation list', ...)
it('shows steps that were never reached as not attempted rather than failed', ...)
it('renders liveness_score as the minimum of the per-step scores, as returned', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL

- [ ] **Step 3: Implement `ChallengeComponent`**

A two-step wizard over a single `CameraService.start()` session; the camera is stopped only when the flow ends. Oval fractions are the hardcoded hints 0.37 and 0.72 — deliberately tighter than the server's 0.30–0.45 and 0.60–0.85 bands, so a user who fills the oval lands inside the band. Per-step measurements render as a table next to the coaching text so a tuning session can read them.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add web/src/app/panels/challenge
git commit -m "feat(web): two-step challenge panel with guide oval and coaching"
```

---

### Task 10: Groups panel with rebuild polling

**Files:**
- Create: `web/src/app/panels/groups/groups.component.ts`
- Test: `web/src/app/panels/groups/groups.component.spec.ts`

**Interfaces:**
- Consumes: `FaceIdApiService.rebuildGroups`/`rebuildStatus`/`listRebuildRuns`/`listGroups`.

- [ ] **Step 1: Write the failing tests**

```typescript
it('starts a rebuild and polls status until completed', ...)       // 202 -> running -> completed
it('stops polling on failed and shows the run error', ...)
it('renders a 409 as "a rebuild is already running"', ...)
it('renders a 400 for min_size below 2 as a validation message', ...)
it('shows an empty groups snapshot with null run_id as "no rebuild has completed yet"', ...)
it('lists runs newest first as returned, without re-sorting', ...)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL

- [ ] **Step 3: Implement `GroupsComponent`**

Poll `rebuildStatus` on a 500 ms interval, matching the client pseudocode in `docs/CLIENT_API.md`, and stop on `completed` or `failed`. Polling must also stop on component teardown.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test -- --watch=false`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add web/src/app/panels/groups
git commit -m "feat(web): add group rebuild and snapshot panel"
```

---

### Task 11: Ship the UI in both images

**Files:**
- Modify: `Dockerfile`, `Dockerfile.gpu`, `.dockerignore`, `docker-compose.yml`
- Test: `tests/test_docker_contract.py:12`, `tests/test_docker_contract.py:62`

**Interfaces:**
- Consumes: the build output path `web/dist/im-faceid-web/browser` (Task 3) and `WEB_UI_DIST` (Task 1).

- [ ] **Step 1: Write the failing contract assertions**

Add to `tests/test_docker_contract.py`:

```python
def test_dockerfiles_build_and_copy_the_web_ui():
    for name in ("Dockerfile", "Dockerfile.gpu"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "AS webbuild" in text, f"{name} has no node build stage"
        assert "npm" in text
        assert "--from=webbuild" in text
        # UI assets must be copied after the model layer so a web edit
        # does not invalidate the model download cache.
        assert text.index("download_models.py") < text.index("--from=webbuild")

def test_dockerignore_excludes_web_build_artifacts():
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in ("web/node_modules", "web/dist"):
        assert pattern in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_docker_contract.py -v`
Expected: FAIL — no node build stage.

- [ ] **Step 3: Add the node build stage to both Dockerfiles**

`FROM node:24-slim AS webbuild`, copy `web/package.json` and `web/package-lock.json`, `npm ci`, copy `web/`, `npm run build`. In the python stage, after the model-download layer, `COPY --from=webbuild /web/dist/im-faceid-web/browser /app/web-ui` and set `ENV WEB_UI_DIST=/app/web-ui`. Do not set `WEB_UI_ENABLED` — it stays off in the image, per the spec: compose publishes `8000:8000` on all interfaces and the Jenkinsfile deploys this artifact. Keep the existing `MODEL_DIR`, download-script, and uvicorn lines untouched so the current assertions hold.

- [ ] **Step 4: Add the ignore patterns and the local opt-in**

Add `web/node_modules` and `web/dist` to `.dockerignore`. In `docker-compose.yml`, add `WEB_UI_ENABLED: ${WEB_UI_ENABLED:-false}` to both `api` and `api-gpu` environments, so a developer opts in from their shell without editing the file. Document `WEB_UI_ENABLED` and `WEB_UI_DIST` in `.env.example`.

- [ ] **Step 5: Run the full backend suite**

Run: `.venv/bin/pytest -q`
Expected: PASS — in particular `test_docker_contract.py` and `test_openapi_contract.py`.

- [ ] **Step 6: Commit**

```bash
git add Dockerfile Dockerfile.gpu .dockerignore docker-compose.yml .env.example tests/test_docker_contract.py
git commit -m "build: bake the web UI into both API images, mount off by default"
```

---

### Task 12: Manual webcam verification checklist

**Files:**
- Create: `docs/WEB_UI_VERIFICATION.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above.

This development machine has no `/dev/video*`. Neither capture flow can be verified here, and a green `ng test` run is not evidence that either works — the fake video source in Task 6's tests proves geometry and sizing, not that a real face passes the planarity gate. The checklist is the handoff.

- [ ] **Step 1: Write the checklist**

`docs/WEB_UI_VERIFICATION.md` covers: start the stack with `WEB_UI_ENABLED=true`; open `http://localhost:8000/ui/` (not the LAN IP — state why); confirm every non-camera panel against a known face image; run the multi-frame flow with a genuine straight → right → left → straight turn and record `liveness_score` and `planarity_residual`; run it again with a still photo held to the camera and confirm it is rejected as flat; run the challenge flow filling the oval at each step and record both steps' `fill_ratio` and `cross_step.scale_growth`; confirm the insecure-context banner by opening the LAN IP deliberately. Each item has an expected observation, not just an action.

- [ ] **Step 2: Add a UI section to `README.md`**

How to build `web/`, the `WEB_UI_ENABLED` opt-in, the `localhost`-only camera constraint and the HTTPS-tunnel path if phone testing is ever needed, and a link to the checklist.

- [ ] **Step 3: Verify the documented commands actually run**

Run: `cd web && npm run build` then `.venv/bin/pytest tests/test_web_ui_mount.py -v`
Expected: build succeeds and produces `web/dist/im-faceid-web/browser/index.html`; tests PASS.

- [ ] **Step 4: Commit**

```bash
git add docs/WEB_UI_VERIFICATION.md README.md
git commit -m "docs: add web UI verification checklist and README section"
```

---

## Notes for the executor

- The frontend tasks (3–10) depend on Task 3's model and service names. Those names are pinned in Task 3's Interfaces block; do not rename them mid-plan.
- Tasks 1, 2, and 11 are backend/infra and can be reviewed independently of the Angular work.
- `.venv/bin/pytest` is the backend runner; `cd web && npm test -- --watch=false` is the frontend runner. The backend suite must never require npm. The frontend runner is Vitest under jsdom (Angular CLI 22's default `test` builder); it needs no browser, so `--browsers=` must not be passed. See ruling R4.
- After the final task, run `graphify update .` to refresh the knowledge graph, per the project instructions in `CLAUDE.md`.
