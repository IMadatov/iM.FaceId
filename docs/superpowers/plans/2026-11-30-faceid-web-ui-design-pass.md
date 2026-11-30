# iM.FaceId Web UI Design Pass — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the existing iM.FaceId Angular UI a coherent dark operator-console design, a reusable photo-capture component used by all four camera panels, an ambient health badge, and threshold fields that show their shipped defaults.

**Architecture:** Tailwind v4 supplies utilities and a `@theme` token block; a thin layer of `@apply` component classes keeps the design language in one file rather than smeared across templates. New leaf components (threshold field, result blocks, photo capture, health badge) are built and tested first; the six panels then adopt them one at a time, each panel its own task. No API behaviour changes.

**Tech Stack:** Angular 22 (zoneless, standalone components, signal state), Tailwind CSS v4 via `@tailwindcss/postcss`, Vitest + jsdom, FastAPI serving the built bundle under `/ui` behind `WEB_UI_ENABLED`.

**Spec:** `docs/superpowers/specs/2026-11-28-faceid-web-ui-design-pass.md`

## Global Constraints

- **Angular 22 is unconditionally zoneless.** All asynchronously-written component state must be `signal()`. A plain property written after an `await` or inside a `subscribe` updates the object but never re-renders, and nothing throws.
- **Test command is `cd web && npm test -- --watch=false`.** The runner is Vitest under jsdom; globals are `vi.*` (`vi.spyOn`, `vi.fn`), never Jasmine's `spyOn`. Never pass `--browsers=`.
- `vi.useFakeTimers()` must be restored in a `finally`, or it poisons later spec files in the same worker.
- **Python test command is `.venv/bin/python -m pytest -q`** from the repo root.
- **No new API behaviour**, no change to request/response shapes, and no change to the OpenAPI signature.
- **No image persistence.** No `localStorage`, no logging of frames or base64, no analytics.
- **The string `WEB_UI_ENABLED` must not appear in either Dockerfile** (`tests/test_docker_contract.py` enforces this).
- **Hash routing** under `baseHref: /ui/`; every documented UI URL uses the `/ui/#/<panel>` form.
- **`null` is the wire signal for "use the server default".** A threshold the user never edited must still serialise as absent/null — a placeholder is display only, never a value.
- **Baseline to preserve: 117 frontend tests across 13 spec files, 325 Python tests passing / 1 skipped.** A task may add or replace tests; a task that reduces coverage must say which test it deleted and why.
- Palette tokens are fixed by the spec's table and must be used by name, not by hex, outside the `@theme` block.

## Review Focus

Five failure modes the spec implies that no task's happy path exercises. Each is pinned by a test in the task named.

1. **A camera that fails to start must still show its error after the restyle.** This exact bug shipped in the 2026-11-27 build: the error surface lived on the `@else` side of `@if (!stream())`, so a failed `start()` changed nothing on screen. → Task 5.
2. **An untouched threshold field must still send `null`, not its placeholder.** The placeholder is the whole point of the feature and also the easiest way to violate the anti-goal. → Task 3.
3. **The health badge must stop polling when destroyed and while the tab is hidden, and must never stack requests.** A leaked `setInterval` survives navigation; the Groups panel shipped the overlapping-request version of this bug. → Task 6.
4. **Challenge must not gain per-step removal or a mid-flow camera restart** by adopting the shared photo component. Removing a step desynchronises `stepIndex()` from the challenge; a restart breaks `cross_step.scale_growth`, which compares absolute bbox pixels. → Task 8.
5. **The out-of-band warning must not fire at exactly 10× and must never disable submit.** These panels exist partly to tune thresholds. → Task 3.

---

## File Structure

**Created**

| File | Responsibility |
|---|---|
| `web/.postcssrc.json` | Registers `@tailwindcss/postcss` for the `@angular/build` builder. |
| `web/src/app/api/threshold-defaults.ts` | The seventeen shipped defaults plus the two mirrored server limits, as one exported constant. |
| `web/src/app/shared/threshold-field.component.ts` | One labelled number input: placeholder hint, out-of-band mark, reset control. |
| `web/src/app/shared/result-blocks.component.ts` | The five designed result views (verdict, score, hits, count). |
| `web/src/app/camera/photo-capture.component.ts` | The whole capture interaction, driven by per-panel policy inputs. |
| `web/src/app/shell/health-badge.component.ts` | Ambient `/health` poller and its four-state pill. |
| `tests/test_threshold_defaults_drift.py` | Asserts the UI's constants match `Settings()`. |

**Modified**

| File | Change |
|---|---|
| `web/src/styles.css` | From one comment to the `@theme` token block and the `@apply` component layer. |
| `web/src/app/app.html`, `app.css`, `app.ts` | Dark console header; mounts the health badge. |
| `web/src/app/shared/override-fields.component.ts` | Rebuilt on `ThresholdFieldComponent`. |
| `web/src/app/shared/json-result.component.ts` | Restyled; gains a designed-vs-JSON branch. |
| `web/src/app/panels/*/**.component.ts` | Each panel adopts the new components and the two-column layout. |
| `docs/WEB_UI_VERIFICATION.md`, `README.md` | Checklist items for the new surfaces. |

**Unchanged by design:** `web/src/app/camera/camera.service.ts` (except a documentation comment in Task 5) and `web/src/app/camera/camera-preview.component.ts`. The photo component wraps the preview rather than replacing it.

---

## Task 1: Tailwind v4 toolchain and design tokens

**Files:**
- Create: `web/.postcssrc.json`
- Modify: `web/src/styles.css`, `web/package.json`
- Test: `tests/test_web_ui_theme.py`

**Interfaces:**
- Produces: the CSS custom properties `--color-ground`, `--color-surface`, `--color-input`, `--color-border`, `--color-border-subtle`, `--color-accent`, `--color-accent-ink`, `--color-text`, `--color-text-muted`, `--color-text-dim`, `--color-text-faint`, `--color-danger`, `--color-danger-text`, `--color-danger-surface`, usable as Tailwind colour utilities (`bg-ground`, `text-accent`, …).
- Produces: component classes `.btn`, `.btn-primary`, `.btn-ghost`, `.card`, `.field`, `.field-input`, `.pill`, `.result-block`, `.error-block`.

- [ ] **Step 1: Install Tailwind v4**

```bash
cd web && npm install -D tailwindcss @tailwindcss/postcss
```

- [ ] **Step 2: Create `web/.postcssrc.json`**

```json
{ "plugins": { "@tailwindcss/postcss": {} } }
```

- [ ] **Step 3: Write the failing contract test**

CSS cannot be meaningfully asserted in jsdom — global `styles.css` is not loaded by Vitest and computed styles come back empty — so this is a text contract, matching the repo's existing `test_docker_contract.py` pattern.

Create `tests/test_web_ui_theme.py`:

```python
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
STYLES = ROOT / "web" / "src" / "styles.css"

TOKENS = {
    "--color-ground": "#0f141a",
    "--color-surface": "#1a222b",
    "--color-input": "#070b0f",
    "--color-border": "#243040",
    "--color-border-subtle": "#1e2832",
    "--color-accent": "#3ddc97",
    "--color-accent-ink": "#07140e",
    "--color-text": "#e6edf3",
    "--color-text-muted": "#9fb0c3",
    "--color-text-dim": "#7d8da0",
    "--color-text-faint": "#4a5866",
    "--color-danger": "#e5484d",
    "--color-danger-text": "#ff8f7a",
    "--color-danger-surface": "#1b1113",
}

def test_theme_declares_every_approved_token():
    text = STYLES.read_text(encoding="utf-8")
    assert '@import "tailwindcss"' in text
    assert "@theme" in text
    for name, value in TOKENS.items():
        assert f"{name}: {value}" in text, f"{name} missing or off-palette"

def test_component_classes_exist():
    text = STYLES.read_text(encoding="utf-8")
    for cls in (".btn", ".btn-primary", ".btn-ghost", ".card",
                ".field", ".field-input", ".pill", ".result-block", ".error-block"):
        assert cls in text
```

- [ ] **Step 4: Run it to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_web_ui_theme.py -q`
Expected: FAIL — `@import "tailwindcss"` not in the one-comment stylesheet.

- [ ] **Step 5: Write `web/src/styles.css`**

`@import "tailwindcss";` then an `@theme` block declaring the fourteen tokens at the exact values above, then the component classes in an `@layer components` block composed with `@apply`. The ground colour and default text colour apply to `body`. Keep each component class to the smallest set of utilities that renders the mockup's treatment — the spacing and type scale are yours.

- [ ] **Step 6: Run the test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_web_ui_theme.py -q`
Expected: PASS (2 tests)

- [ ] **Step 7: Verify the bundle still builds and the suite is green**

Run: `cd web && npm run build && npm test -- --watch=false`
Expected: build succeeds; 117 tests pass.

- [ ] **Step 8: Commit**

```bash
git add web/.postcssrc.json web/src/styles.css web/package.json web/package-lock.json tests/test_web_ui_theme.py
git commit -m "feat(web): add Tailwind v4 with the approved design tokens"
```

---

## Task 2: Shipped threshold defaults and the drift test

**Files:**
- Create: `web/src/app/api/threshold-defaults.ts`, `tests/test_threshold_defaults_drift.py`
- Test: both of the above

**Interfaces:**
- Produces: `export const SHIPPED_DEFAULTS: Record<string, number>` keyed by the **UI field name** (the `name=` attribute already used in the templates), and `export const SERVER_LIMITS: { maxFrames: number; maxImageSide: number }`.

The seventeen field names and their sources in `app/config.py`:

| UI field name | `Settings` attribute |
|---|---|
| `blur_min_variance` | `face_blur_min_variance` |
| `brightness_min` | `face_brightness_min` |
| `brightness_max` | `face_brightness_max` |
| `min_side_px` | `face_min_side_px` |
| `liveness_threshold` | `liveness_threshold` |
| `match_threshold` | `face_match_threshold` |
| `liveness_min_distance` | `liveness_min_distance` |
| `liveness_min_planarity` | `liveness_min_planarity` |
| `liveness_min_view_change` | `liveness_min_view_change` |
| `center_tolerance` | `challenge_center_tolerance` |
| `fill_ratio_far_min` | `challenge_fill_far_min` |
| `fill_ratio_far_max` | `challenge_fill_far_max` |
| `fill_ratio_near_min` | `challenge_fill_near_min` |
| `fill_ratio_near_max` | `challenge_fill_near_max` |
| `min_scale_growth` | `challenge_min_scale_growth` |
| `same_subject_max_distance` | `challenge_same_subject_max_distance` (derived `@property`) |
| `min_distance` | `liveness_min_distance` |

`SERVER_LIMITS.maxFrames` mirrors `liveness_max_frames`; `SERVER_LIMITS.maxImageSide` mirrors `max_image_side`.

- [ ] **Step 1: Write the failing drift test**

It imports `Settings` rather than parsing `config.py` as text — `challenge_same_subject_max_distance` is a derived property and has no literal to parse — and reads the TypeScript with a regex.

Create `tests/test_threshold_defaults_drift.py` with three tests:

- `test_every_ui_default_matches_settings()` — builds `Settings()`, parses `SHIPPED_DEFAULTS` out of the `.ts` file, and asserts each of the seventeen values equals `getattr(settings, attr)` using the mapping table above.
- `test_server_limits_match_settings()` — asserts `maxFrames == settings.liveness_max_frames` and `maxImageSide == settings.max_image_side`.
- `test_ui_constants_match_server_limits()` — asserts `MAX_FRAMES` in `web/src/app/panels/liveness/liveness.component.ts` equals `liveness_max_frames`, and `MAX_CAPTURE_SIDE` in `web/src/app/camera/camera.service.ts` equals `max_image_side`.

Instantiate `Settings()` with no environment overrides so the test reads shipped defaults, not the developer's `.env`.

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_threshold_defaults_drift.py -q`
Expected: FAIL — `threshold-defaults.ts` does not exist.

- [ ] **Step 3: Write `web/src/app/api/threshold-defaults.ts`**

A single exported object literal per the table, plus `SERVER_LIMITS`. Format the values as plain number literals so the test's regex can read them. Add a file comment stating that `tests/test_threshold_defaults_drift.py` pins this file to `app/config.py` and that editing one without the other fails the suite.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_threshold_defaults_drift.py -q`
Expected: PASS (3 tests)

- [ ] **Step 5: Prove the test actually catches drift**

Temporarily change one value in `threshold-defaults.ts`, re-run, confirm FAIL naming that field, then revert. Record the observed failure message in the task report.

- [ ] **Step 6: Commit**

```bash
git add web/src/app/api/threshold-defaults.ts tests/test_threshold_defaults_drift.py
git commit -m "feat(web): pin the UI's shipped threshold defaults to app/config.py"
```

---

## Task 3: Threshold field with default hint and out-of-band warning

**Files:**
- Create: `web/src/app/shared/threshold-field.component.ts`, `web/src/app/shared/threshold-field.component.spec.ts`
- Modify: `web/src/app/shared/override-fields.component.ts` (it has no spec file of its own today; its fields are covered through the four panels that embed it)

**Interfaces:**
- Consumes: `SHIPPED_DEFAULTS` from Task 2.
- Produces: `ThresholdFieldComponent`, selector `app-threshold-field`, with inputs `field: string` (the key into `SHIPPED_DEFAULTS`, also the input's `name`), `value: number | null`, and output `valueChange: EventEmitter<number | null>`.
- Produces: `export function isOutOfBand(field: string, value: number | null): boolean`.

**Out-of-band rule:** `true` when `value !== null` and the shipped default is non-zero and `value < default / 10` or `value > default * 10`. Exactly `default * 10` and exactly `default / 10` are **in** band.

- [ ] **Step 1: Write the failing tests**

In `threshold-field.component.spec.ts`:

```typescript
describe('isOutOfBand', () => {
  it('is false for an untouched field', () => {
    expect(isOutOfBand('liveness_min_view_change', null)).toBe(false);
  });
  it('is true for the value that caused the original 422', () => {
    expect(isOutOfBand('liveness_min_view_change', 2)).toBe(true);     // 80x of 0.025
  });
  it('is true for 83x the planarity default', () => {
    expect(isOutOfBand('liveness_min_planarity', 5)).toBe(true);       // 83x of 0.06
  });
  it('is false at exactly ten times the default', () => {
    expect(isOutOfBand('liveness_min_view_change', 0.25)).toBe(false);
  });
  it('is false at exactly one tenth of the default', () => {
    expect(isOutOfBand('liveness_min_view_change', 0.0025)).toBe(false);
  });
  it('is false for ordinary tuning', () => {
    expect(isOutOfBand('liveness_threshold', 0.4)).toBe(false);
  });
});
```

Component tests, each asserting on the rendered DOM:

- `'shows the shipped default as the input placeholder'` — mounts with `field="liveness_min_view_change"`, reads `input.placeholder`, expects it to contain `'0.025'`.
- `'leaves the input value empty when untouched'` — expects `input.value` to be `''`, **not** `'0.025'`. *(Review Focus 2.)*
- `'emits null, not the default, when the field is cleared'` — sets the input to `''`, dispatches `input`, expects the last `valueChange` emission to be `null`. *(Review Focus 2.)*
- `'marks the field and offers a reset when out of band'` — sets `2`, expects an element matching `.threshold-field__warning` to exist and a button whose text contains `'Reset'`.
- `'renders no warning for an in-band value'` — sets `0.25`, expects `.threshold-field__warning` to be null.
- `'reset returns the field to null'` — sets `2`, clicks the reset button, expects the last emission to be `null` and the input to be empty.
- `'never renders a disabled attribute on anything'` — a guard for Review Focus 5: the component has no authority to block submission.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `ThresholdFieldComponent` and `isOutOfBand`**

The template is a `<label>` wrapping the field name, a `<input type="number">` carrying `name`, `placeholder` sourced from `SHIPPED_DEFAULTS`, and the `.field-input` class from Task 1; the warning block and reset button render only when `isOutOfBand` holds. The hint text must say **"shipped default"** — never "the default" — so it does not claim to describe this deployment. Use a signal for the warning state.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 5: Rebuild `OverrideFieldsComponent` on the new field**

Replace its six hand-written `<label><input>` pairs with six `<app-threshold-field>` instances. `Overrides`, `createEmptyOverrides()`, the `overrides` and `includeMatchThreshold` inputs, and every `name=` attribute keep their current names and semantics so existing panel tests continue to address the same fields.

- [ ] **Step 6: Run the full frontend suite**

Run: `cd web && npm test -- --watch=false`
Expected: all green. Any panel test that broke did so because a `name=` changed — restore the name rather than editing the test.

- [ ] **Step 7: Commit**

```bash
git add web/src/app/shared/threshold-field.component.ts web/src/app/shared/threshold-field.component.spec.ts web/src/app/shared/override-fields.component.ts
git commit -m "feat(web): show shipped defaults and flag out-of-band thresholds"
```

---

## Task 4: Designed result blocks

**Files:**
- Create: `web/src/app/shared/result-blocks.component.ts`, `web/src/app/shared/result-blocks.component.spec.ts`
- Modify: `web/src/app/shared/json-result.component.ts`

**Interfaces:**
- Produces four standalone components, each taking one typed signal input:
  - `MatchResultComponent` — `app-match-result`, input `result: VerifyResponse | null`. Headline from `match`, with `score` and `threshold` beneath.
  - `SearchHitsComponent` — `app-search-hits`, input `result: SearchResponse | null`. Ranked list over `results` — **the field is `results`, not `hits`** — each a `SearchHit` of `face_id` and `score`; renders an explicit empty state when `results` is empty.
  - `LivenessVerdictComponent` — `app-liveness-verdict`, input `result: LivenessResponse | ChallengeLivenessResponse | null`. Headline from `ok`, score from `liveness_score`. Those are the only two fields the two shapes share, which is why one component covers both.
  - `CountResultComponent` — `app-count-result`, input `result: CountResponse | null`. The `count`, large.


  Every field name above is from `web/src/app/api/models.ts` — read it rather than guessing.
- `JsonResultComponent` keeps its current selector, inputs and error rendering; only its classes change (`.result-block`, `.error-block`).

- [ ] **Step 1: Write the failing tests**

One spec file covering all four. Assert on rendered text, not on internal state:

- `'renders a match as its headline'` — `{ face_id: 'a', match: true, score: 0.91, threshold: 0.4 }` renders text containing `'Match'`, `'0.91'`, `'0.4'`.
- `'renders a non-match distinctly from a match'` — same shape with `match: false` renders text containing `'No match'`.
- `'ranks search hits by the order received'` — `{ results: [...], threshold: 0.4 }` with two hits renders them in the order given, both `face_id`s present.
- `'renders an empty search result as a stated no-hits state'` — `{ results: [], threshold: 0.4 }` renders text containing `'No matches'` and no list items.
- `'renders a liveness verdict and its score'` — `{ ok: true, liveness_score: 0.82, … }` renders `'Live'` and `'0.82'`; `ok: false` renders a distinct headline.
- `'renders a challenge verdict through the same component'` — a `ChallengeLivenessResponse` renders its `ok` and `liveness_score` identically.
- `'renders the face count'` — `{ count: 7 }` renders `'7'`.
- `'renders nothing at all when the input is null'` — for each of the four, the host element has no text content.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Implement the four components**

All four live in `result-blocks.component.ts` — they are small, they change together, and they share the `.result-block` treatment. Use signal inputs (`input<T | null>(null)`), matching `JsonResultComponent`'s existing pattern and required by the zoneless constraint.

- [ ] **Step 4: Restyle `JsonResultComponent`**

Apply `.error-block` to the error branch and `.result-block` to the `<pre>`. Do not change its selector, inputs, or the `kind`-based error branching — several panel specs assert on that text.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 6: Commit**

```bash
git add web/src/app/shared/result-blocks.component.ts web/src/app/shared/result-blocks.component.spec.ts web/src/app/shared/json-result.component.ts
git commit -m "feat(web): add designed result blocks for the headline operations"
```

---

## Task 5: PhotoCaptureComponent

**Files:**
- Create: `web/src/app/camera/photo-capture.component.ts`, `web/src/app/camera/photo-capture.component.spec.ts`
- Modify: `web/src/app/camera/camera.service.ts` (documentation comment only)

**Interfaces:**
- Consumes: `CameraService` (`isSecureContext()`, `start()`, `stop()`, `captureFrame()`), `CameraPreviewComponent`.
- Produces: `PhotoCaptureComponent`, selector `app-photo-capture`, inputs:
  - `capacity: number` — how many images may be held (1 for single-image panels).
  - `allowRemove: boolean` — whether each thumbnail gets a Remove control.
  - `allowRestart: boolean` — whether the camera may be stopped and restarted once capture has begun.
  - `ovalHeightFraction: number | null` — passed straight through to `CameraPreviewComponent`.
  - `prompt: string | null` — coaching text rendered over the preview.
- Produces outputs: `imagesChange: EventEmitter<string[]>` (full data URLs, in capture order) and `captureError: EventEmitter<string>`.
- Produces a public method `clear(): void`, which empties the held images without touching the camera.

**Policy semantics, exactly:** `allowRemove === false` renders no per-item Remove control at all. `allowRestart === false` hides the Stop control once at least one image is held, so the stream cannot be torn down and re-acquired mid-sequence. `clear()` must **not** call `stop()`.

- [ ] **Step 1: Write the failing tests**

Stub `CameraService` with `vi.fn()`s. Assert on the DOM throughout — the previous build's camera bug was invisible to state-level assertions.

- `'renders the camera error where a user whose camera failed is standing'` — `start()` rejects with `'boom'`; after the click settles, an element matching `.photo-capture__error` exists, contains `'boom'`, **and** the Start control is still rendered. *(Review Focus 1 — write this one first and watch it fail against an empty component.)*
- `'surfaces the insecure-context message'` — `isSecureContext()` returns false and `start()` rejects with the service's secure-context message; the rendered error contains `'secure context'`.
- `'emits each captured image as a full data URL'` — `captureFrame()` returns `'data:image/jpeg;base64,AAA'`; after one shutter click the emission is `['data:image/jpeg;base64,AAA']`, prefix intact.
- `'renders one thumbnail per captured image'` — after two captures, two `img.photo-capture__thumb` elements exist and their `src` equals the captured data URLs.
- `'disables the shutter at capacity'` — `capacity=2`, after two captures the shutter button has `disabled`.
- `'renders no Remove control when allowRemove is false'` — after two captures, no button whose text contains `'Remove'` exists. *(Review Focus 4.)*
- `'hides Stop once capture has begun when allowRestart is false'` — Stop exists before the first capture and is absent after it. *(Review Focus 4.)*
- `'removes the indicated image when allowRemove is true'` — three captures, remove the second, emission is the first and third in order.
- `'clear() empties the images without stopping the camera'` — asserts the emission is `[]` and `stop` was not called.
- `'stops the camera on destroy'` — `fixture.destroy()` calls `stop()` exactly once.
- `'assumes one camera consumer at a time'` — mount two instances, start both, and assert `CameraService.start` was called twice against the same singleton; the test's comment records that `start()` calls `stop()` first, so a second concurrent mount would kill the first's stream. This pins the assumption rather than the behaviour, so a future split-screen layout fails here loudly.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`
Expected: FAIL — component does not exist.

- [ ] **Step 3: Implement `PhotoCaptureComponent`**

Template structure, which the first test constrains: the Start control and the error block render on the **no-stream** side of `@if (!stream())`; the preview, prompt, shutter, Stop and thumbnail strip render on the stream side. `startCamera()` wraps `camera.start()` in `try`/`catch`, writes the message to a `cameraError = signal<string | null>(null)`, and emits `captureError`. All state is signals. `ngOnDestroy` calls `stop()`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 5: Document the single-consumer rule on `CameraService`**

Add to the class doc comment: the service is a root singleton, `start()` releases any previous stream first, so exactly one `PhotoCaptureComponent` may be mounted at a time; hash routing guarantees this today and `photo-capture.component.spec.ts` pins the assumption. No code change.

- [ ] **Step 6: Commit**

```bash
git add web/src/app/camera/photo-capture.component.ts web/src/app/camera/photo-capture.component.spec.ts web/src/app/camera/camera.service.ts
git commit -m "feat(web): add the shared photo-capture component"
```

---

## Task 6: App shell and health badge

**Files:**
- Create: `web/src/app/shell/health-badge.component.ts`, `web/src/app/shell/health-badge.component.spec.ts`
- Modify: `web/src/app/app.html`, `web/src/app/app.css`, `web/src/app/app.ts`, `web/src/app/app.spec.ts`

**Interfaces:**
- Consumes: `FaceIdApiService.health(): Observable<HealthResponse>`; the `.pill` class from Task 1.
- Produces: `HealthBadgeComponent`, selector `app-health-badge`, no inputs.
- Produces: `export type HealthState = 'unknown' | 'healthy' | 'degraded' | 'unreachable'`.

**State mapping:** `unknown` before any response has landed; `healthy` on a 2xx; `degraded` on HTTP 503; `unreachable` on any other error or transport failure. The pill shows the state word and, when healthy, the round-trip time in milliseconds.

**Polling rule:** every 10000 ms; skip the tick entirely while `document.hidden`; never more than one request in flight — if a tick arrives while a request is outstanding, skip it rather than queueing.

- [ ] **Step 1: Write the failing tests**

Use `HttpTestingController` for wire-level control and `vi.useFakeTimers()` restored in a `finally`.

- `'shows unknown before the first response'` — rendered text contains `'unknown'` and no request has been flushed.
- `'shows healthy after a 200'`.
- `'shows degraded on a 503'` — flush `{ status: 503 }`, text contains `'degraded'`.
- `'shows unreachable on a transport error'` — `req.error(new ProgressEvent('error'))`, text contains `'unreachable'`.
- `'polls on the ten-second interval'` — advance 10000 ms twice, expect two further requests.
- `'skips the tick while the document is hidden'` — stub `document.hidden` true, advance 10000 ms, expect `httpMock.expectNone`. *(Review Focus 3.)*
- `'never stacks requests'` — advance 10000 ms three times without flushing the first, then assert exactly one outstanding request. *(Review Focus 3.)*
- `'stops polling on destroy'` — `fixture.destroy()`, advance 30000 ms, expect `httpMock.verify()` to pass and no new request. *(Review Focus 3.)*
- `'aborts an in-flight request on destroy'` — assert `req.cancelled` is true after destroy.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Implement `HealthBadgeComponent`**

Hold the poll handle and the in-flight `Subscription` as two separate fields and release both in `ngOnDestroy` — `clearInterval` stops future ticks but cannot abort a request already issued, and unsubscribing an `HttpClient` subscription does abort it. State is a `signal<HealthState>`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 5: Restyle the shell and mount the badge**

`app.html`: the header gets the dark treatment, the title, the six nav links with the accent active state, and `<app-health-badge />` at the right. `app.ts` imports the badge. Move whatever the tokens now provide out of `app.css`. Keep every `routerLink` and the `is-active` class — `app.spec.ts` asserts on them.

- [ ] **Step 6: Run the full suite**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 7: Commit**

```bash
git add web/src/app/shell web/src/app/app.html web/src/app/app.css web/src/app/app.ts
git commit -m "feat(web): add the polling health badge to a restyled shell"
```

---

## Task 7: Liveness panel

**Files:**
- Modify: `web/src/app/panels/liveness/liveness.component.ts`, `liveness.component.spec.ts`

**Interfaces:**
- Consumes: `PhotoCaptureComponent` (Task 5), `ThresholdFieldComponent` (Task 3), `LivenessVerdictComponent` (Task 4), `SERVER_LIMITS` (Task 2).

**Policy for this panel:** `capacity = SERVER_LIMITS.maxFrames` (5), `allowRemove = true`, `allowRestart = true`, `ovalHeightFraction = 0.7`, `prompt` from the existing `FRAME_PROMPTS` cycle.

- [ ] **Step 1: Write the failing tests**

- `'keeps the captured thumbnails after a successful check'` — capture two frames, flush a success, assert the thumbnails are still in the DOM. *(This reverses current behaviour; the existing test asserting frames are cleared on success must be replaced, not kept.)*
- `'clears the thumbnails on an explicit Clear'` — click Clear, assert no thumbnails and that the camera was not stopped.
- `'clears the thumbnails when a new capture sequence begins'`.
- `'renders the verdict through the designed block'` — a success renders `'Live'` and the score rather than raw JSON.
- `'sends null for every threshold the user never touched'` — flush and inspect the request body: none of the nine threshold keys carry a number. *(Review Focus 2 at the panel level.)*

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Replace the hand-rolled camera block with `<app-photo-capture>`**

Delete `startCamera`, `stopCamera`, `captureFromCamera`, `removeFrame`, the local `stream`/`cameraError` signals and the `frames` list rendering; bind `frames` to the component's `imagesChange`. Keep `MIN_FRAMES`/`MAX_FRAMES` validation and the prompt cycle. Replace the three liveness-only number inputs with `<app-threshold-field>`. Remove the success-callback line that discarded the images.

- [ ] **Step 4: Apply the two-column layout**

Camera left, thresholds and results right, per the approved mockup.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 6: Commit**

```bash
git add web/src/app/panels/liveness
git commit -m "feat(web): rebuild the liveness panel on the shared components"
```

---

## Task 8: Challenge panel

**Files:**
- Modify: `web/src/app/panels/challenge/challenge.component.ts`, `challenge.component.spec.ts`

**Policy for this panel:** `capacity = 2`, **`allowRemove = false`**, **`allowRestart = false`**, `ovalHeightFraction` from the existing `currentOvalFraction()`, `prompt` from the existing step coaching.

Both `false` values are load-bearing and are the subject of Review Focus 4: removing one of two steps leaves `stepIndex()` addressing the wrong challenge, and stopping then restarting the camera invalidates `cross_step.scale_growth`, which compares absolute bounding-box pixels across the two frames.

- [ ] **Step 1: Write the failing tests**

- `'offers no per-step removal'` — after capturing both steps, no button whose text contains `'Remove'` exists anywhere in the panel. *(Review Focus 4.)*
- `'offers no Stop control once the first step is captured'` — assert Stop is present before and absent after. *(Review Focus 4.)*
- `'resets both steps together'` — the existing reset clears all steps at once and must still not stop the camera.
- `'keeps the captured thumbnails after a successful check'`.
- `'renders the challenge verdict through the designed block'`.
- `'sends null for every threshold the user never touched'` — all eight challenge-only keys absent from the body.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Adopt `<app-photo-capture>` with the restrictive policy**

Replace the hand-rolled camera block. The existing reset becomes a call to the component's `clear()`, which by contract does not stop the camera. Replace the eight challenge-only inputs with `<app-threshold-field>`. Remove the success-callback image discard.

- [ ] **Step 4: Apply the two-column layout**

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 6: Commit**

```bash
git add web/src/app/panels/challenge
git commit -m "feat(web): rebuild the challenge panel, preserving its capture constraints"
```

---

## Task 9: Matching panel

**Files:**
- Modify: `web/src/app/panels/matching/matching.component.ts`, `matching.component.spec.ts`

**Policy for this panel:** `capacity = 1`, `allowRemove = true`, `allowRestart = true`, `ovalHeightFraction = 0.7`, `prompt = null`.

- [ ] **Step 1: Write the failing tests**

- `'replaces the held image when a second photo is taken'` — capture twice, exactly one thumbnail, `src` equal to the second data URL.
- `'enables Verify once a photo has been taken'` — the DOM button's `disabled` is false. (The file-picker equivalent already exists and must keep passing.)
- `'renders the verify outcome through the designed match block'` — `'Match'`, the score and the threshold, not raw JSON.
- `'renders search hits through the designed hits block'`, and the no-hits case renders the stated empty state.
- `'keeps Camera and Upload as alternative sources'` — selecting a file after taking a photo replaces the image, and vice versa, with exactly one image held either way.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Adopt `<app-photo-capture>` and the designed result blocks**

Keep the file input and `readFileAsDataUrl`; the two sources write the same `imageBase64` signal. Keep every existing submit guard.

- [ ] **Step 4: Apply the two-column layout**

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 6: Commit**

```bash
git add web/src/app/panels/matching
git commit -m "feat(web): rebuild the matching panel on the shared components"
```

---

## Task 10: Faces panel gains a camera

**Files:**
- Modify: `web/src/app/panels/faces/faces.component.ts`, `faces.component.spec.ts`

**Policy for this panel:** `capacity = 1`, `allowRemove = true`, `allowRestart = true`, `ovalHeightFraction = 0.7`, `prompt = null`.

This is the panel the spec calls out: the primary screen for registering a person currently cannot photograph them.

- [ ] **Step 1: Write the failing tests**

- `'defaults to the Upload source'` — on first render the file input is present and the camera Start control is not.
- `'switches to the Camera source'` — clicking Camera reveals the Start control.
- `'enrols the photograph taken with the camera'` — switch to Camera, capture, click Enroll, assert the request body's `image_base64` equals the captured data URL, prefix intact.
- `'enables Enroll, Check and Update once a photo has been taken'` — all three DOM buttons' `disabled` are false.
- `'replaces an uploaded image when a photo is then taken'`.
- `'still requires typing DELETE ALL to arm the wipe, and re-disarms afterwards'` — the existing behaviour, re-asserted because this task restyles those controls.

This panel gets **no** designed result block. None of its seven operations is on the spec's designed list, and it has no face-count call — that endpoint is Diagnostics'. Every result here stays a styled `<app-json-result>`.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Add the Camera/Upload source switch**

Upload stays the default so the existing flow and its tests are undisturbed. Both sources write the same `imageBase64` signal. Keep every existing submit guard and the clear-all confirmation exactly as they are.

- [ ] **Step 4: Apply the two-column layout**

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 6: Commit**

```bash
git add web/src/app/panels/faces
git commit -m "feat(web): let the faces panel photograph the person it enrols"
```

---

## Task 11: Diagnostics and Groups panels

**Files:**
- Modify: `web/src/app/panels/diagnostics/diagnostics.component.ts`, `diagnostics.component.spec.ts`, `web/src/app/panels/groups/groups.component.ts`, `groups.component.spec.ts`

Neither panel has a camera, so neither takes the two-column camera layout. Cards and the shared primitives only.

- [ ] **Step 1: Write the failing tests**

- Diagnostics: `'renders the face count through the designed count block'`; `'keeps the explicit health probe alongside the ambient badge'` — the `GET /health` button still exists and still renders its full response body.
- Groups: `'renders the rebuild status in a card'`; `'still disables Rebuild while polling'` and `'still skips a tick while a status request is outstanding'` — both re-asserted because this task touches those controls.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 3: Restyle both panels**

Apply `.card`, `.btn`, `.field` and the result blocks. Change no polling logic, no guard, and no request shape.

Diagnostics holds every result as `signal<unknown | null>`, which will not bind to a typed result block. Narrow `countResult` to `signal<CountResponse | null>`; leave `healthResult` and `statsResult` as `unknown` — `GET /health` and `GET /v1/stats` keep their raw JSON by design, since seeing the whole body is the point of a diagnostics panel.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test -- --watch=false`

- [ ] **Step 5: Commit**

```bash
git add web/src/app/panels/diagnostics web/src/app/panels/groups
git commit -m "feat(web): restyle the diagnostics and groups panels"
```

---

## Task 12: Documentation and the manual checklist

**Files:**
- Modify: `docs/WEB_UI_VERIFICATION.md`, `README.md`
- Test: `tests/test_web_ui_theme.py` (extended)

The camera cannot be exercised in jsdom, so the manual checklist is the only place the capture interaction is genuinely verified.

- [ ] **Step 1: Write the failing doc test**

Extend `tests/test_web_ui_theme.py` with `test_verification_checklist_covers_the_new_surfaces()`, asserting `docs/WEB_UI_VERIFICATION.md` contains: `'health badge'`, `'thumbnail'`, `'shipped default'`, `'out of band'`, and that every `/ui/` URL in the file uses the `/ui/#/` hash form.

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_web_ui_theme.py -q`

- [ ] **Step 3: Extend the checklist**

Add items for: the badge showing `healthy` with a latency and turning `unreachable` when the API is stopped; thumbnails appearing after each capture and surviving a successful check; the shipped-default placeholders; the out-of-band warning and its reset, using `liveness_min_view_change = 2` as the worked example, including that **submit still works**; the Faces panel's Camera source; and that Challenge offers neither Remove nor Stop mid-sequence.

- [ ] **Step 4: Update `README.md`**

One short paragraph on the design pass. Keep the existing `http://localhost:8000/ui/` URL and the `WEB_UI_ENABLED` instructions unchanged.

- [ ] **Step 5: Run the full suite, both sides**

Run: `.venv/bin/python -m pytest -q && cd web && npm test -- --watch=false && npm run build`
Expected: Python green, frontend green, bundle builds.

- [ ] **Step 6: Commit**

```bash
git add docs/WEB_UI_VERIFICATION.md README.md tests/test_web_ui_theme.py
git commit -m "docs: cover the design pass in the manual verification checklist"
```
