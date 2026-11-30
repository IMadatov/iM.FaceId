# iM.FaceId Web UI — Design Pass

**Date:** 2026-11-28
**Status:** Draft, pending approval
**Supersedes nothing.** Builds on `2026-11-27-faceid-web-ui-design.md`, which specified the *coverage* of the UI. This document specifies its *design*.

---

## Intent and the why

The web UI shipped on 2026-11-27 covers every API feature correctly, and it is unstyled. `web/src/styles.css` contains one comment and nothing else; the whole visual treatment is thirty lines in `app.css` for the nav bar. Our human partner's words: *"now there is no design. it is only html."*

That is not only a cosmetic complaint. Four concrete failures follow from it, and the fourth cost them real time:

1. **No hierarchy.** Every control on a panel has the same weight, so nothing tells you where to start or what the primary action is.
2. **No feedback on captured images.** After taking five photos, the Liveness panel shows `frame 1 [Remove] frame 2 [Remove] …` as a bulleted list. You never see the picture you took, so you cannot tell a good frame from a black one.
3. **No service status.** Nothing on screen says whether the backend is alive. You find out by navigating to Diagnostics and clicking.
4. **Bare threshold inputs produced an unexplainable 422.** The override fields are unlabelled number boxes with no indication of range or default. Our human partner typed `liveness_min_view_change = 2` (the shipped default is `0.025`) and `liveness_min_planarity = 5` (default `0.06`), then got `HTTP 422 — not enough head movement: view change=0.1152 < 2.0000`. Their actual head movement would have passed the real default more than four times over. The UI had every piece of information needed to prevent this and surfaced none of it.

The purpose of this work is to make the tool legible: you can see the state of the service, see the photographs you have taken, see which of your settings are non-default, and understand an error well enough to act on it.

---

## Goals

- **One coherent visual language across all six panels** — Diagnostics, Faces, Matching, Liveness, Challenge, Groups — in the dark operator-console direction chosen from mockups.
- **A reusable photo-capture component** owning the full capture interaction: live preview, shutter, captured stills as visible thumbnails, retake and remove, and camera-failure messaging. Used by Liveness, Challenge, Matching, **and Faces**.
- **Faces gains a camera.** Today the enrol/check/update panel accepts only a file upload, so the primary screen for registering a person cannot take their photograph.
- **A health badge in the header**, polling the existing `GET /health`, visible from every panel.
- **Threshold fields that show the shipped default** and visibly flag a value far outside it.
- **Errors that name the cause and, where the client can determine it, the remedy.**
- **Designed result blocks for the operations whose answer you actually read** — verify (match and score), search (ranked hits), liveness and challenge verdicts, and face count — showing the number that matters at a glance. Every other operation keeps a styled JSON block.

## Non-goals

- Any change to API behaviour, request/response shapes, or the OpenAPI signature. (See Constraints — this was re-confirmed in conversation on 2026-11-28.)
- Authentication, authorisation, or multi-user support. The UI inherits the service's lack of auth and remains an internal tool reached over localhost.
- A light theme, or a theme switcher.
- Internationalisation. The UI is English.
- Phone or tablet layouts. Desktop-first; narrow viewports must not be *broken*, but are not designed for. The camera only works on localhost-desktop anyway.
- Re-architecting the panel structure. Navigation stays organised by API area, as today.

## Anti-goals

These are failure states even if the work technically ships.

- **A redesign that breaks the camera.** A silently dead camera is worse than no camera UI. The 2026-11-27 build shipped exactly this bug and it took a whole-branch review to catch; the restyle must not reintroduce it. Every camera failure path keeps a visible, tested surface.
- **A health badge that degrades the service.** Polling that continues in a hidden tab, stacks overlapping requests, or hammers `/health` on a short interval is worse than no badge.
- **Client-side defaults leaking onto the wire.** The override model's contract is `null` means "use the server default". Showing a default as a *placeholder* is the goal; *prefilling* it as a value would silently start sending thresholds the user never chose. This was an explicit rule in the original build and it still holds.
- **A hint that lies.** The UI's idea of the defaults must not drift from the server's.
- **Tailwind classes smeared across templates with no shared language.** If changing the accent colour means editing forty templates, the design is not maintainable and the next person will not keep it coherent.
- **Image persistence.** No `localStorage`, no logging of frames or base64, no analytics. Images are biometric PII; the API already strips image data from validation errors deliberately, and the UI must not reintroduce that leak from the other side.

---

## Constraints

- **Angular 22, unconditionally zoneless.** All asynchronously-written component state must be `signal()`. A plain property written after an `await` or inside a `subscribe` updates the object but never re-renders — silently, with nothing thrown.
- **Vitest under jsdom** is the test runner (Angular CLI 22's default, not Karma). Globals are `vi.*`. Never pass `--browsers=`. Command: `cd web && npm test -- --watch=false`.
- **Hash routing** under `baseHref: /ui/`, because FastAPI serves the bundle with `StaticFiles(html=True)`, which is directory-index fallback and not SPA fallback.
- The UI mount stays behind `WEB_UI_ENABLED`, **off by default in the deployed image**, and the string `WEB_UI_ENABLED` must not appear in either Dockerfile (enforced by `tests/test_docker_contract.py`).
- **117 existing frontend tests across 13 spec files** query semantic DOM — buttons by role and text, inputs by name. The restyle must keep those queries meaningful rather than rewriting every assertion to match markup churn.
- The bundle ships inside the Docker image; dependency weight is a modest but real consideration.
- The server does **not** expose its effective threshold configuration. `/v1/stats` returns only `faces_count`, `store_ok`, `pipeline_ok`.

---

## Approaches

### How the styling gets built

Three were considered. Our human partner chose **C**.

| | Approach | Trades off |
|---|---|---|
| A | **Hand-rolled CSS design system.** Tokens in `styles.css`, shared primitive classes, restyle panels on top. No new dependencies. | No tooling to enforce consistency; every primitive written from scratch. (This was my recommendation.) |
| B | **Angular Material.** Accessible widgets and theming for free. | Large dependency; generic Material look; every panel template rewritten, breaking most of the 117 tests for what is largely a re-skin. |
| **C** | **Tailwind CSS.** ✅ **Chosen.** Utility-first, fast to iterate, no bespoke CSS build. | Ships no components, so the primitives still get hand-rolled; puts the design language in templates unless deliberately centralised (see the anti-goal, and the mitigation under "Decisions"). |

### Visual direction

Three full-screen mockups of the Liveness panel were shown in the browser. Our human partner chose **A — dark operator console**: dark slate ground, mint accent, dense two-column layout with the camera on the left and controls on the right, a health pill in the header, captured frames as a row of thumbnails beneath the shutter, and errors as a left-bordered block that names the cause.

The other two — a roomy light "product" treatment with a step indicator, and a full-bleed "focused stage" where the camera occupies the page — were not chosen.

All three mockups are preserved at [`assets/2026-11-28-web-ui-mockups.html`](assets/2026-11-28-web-ui-mockups.html); open it in a browser to see direction A as approved. Its palette is tabulated under "Decisions already made" below, so the builder does not have to read hex values out of the markup.

### How the UI learns the server's defaults

This crosses the no-API-change boundary, so it was put to our human partner directly. They chose **1**.

1. **Hardcode the shipped defaults in the UI.** ✅ **Chosen.** No API change. Risk: a deployment that overrides a threshold via env makes the hint inaccurate.
2. **Expose effective config from the API** (a `defaults` block on `/v1/stats`, or a new `/v1/config`). Always accurate, and makes Diagnostics genuinely useful. Cost: new API behaviour, new tests, and it widens what an unauthenticated caller learns about the deployment. *(This was my recommendation; it was not chosen.)*

---

## Decisions already made

These were settled in conversation and are not open.

- Tailwind, dark operator-console direction, hardcoded defaults — as above.
- The camera is **localhost-desktop only**. No TLS, no mkcert. A phone on the LAN gets no camera prompt, and the insecure-context warning must remain reachable.
- Navigation keeps its current structure and panel set.
- **Out-of-band threshold values warn but never block.** The field is marked and an inline note offers a one-click reset to the shipped default, but submit always works. These panels exist partly to tune thresholds — two of which carry `# NEEDS TUNING` comments — so a blocking guard would stop the tool doing its job.
- **Captured thumbnails survive a successful check** and are dropped only on an explicit Clear or when a new capture begins. This reverses the previous behaviour, where images were discarded in the success callback as PII hygiene and kept only on failure — which would have made the photographs vanish at exactly the moment the verdict appeared. Nothing is persisted to disk, storage, or logs either way, so the image-persistence anti-goal is untouched.
- **Result treatment is tiered:** designed blocks for verify, search, liveness, challenge and face count; a styled JSON block everywhere else.

### Palette

The tokens from the approved mockup. These are the `@theme` values; spacing and type scale remain the builder's.

| Token | Value | Use |
|---|---|---|
| `ground` | `#0f141a` | Page background |
| `surface` | `#1a222b` | Cards, panels, secondary buttons |
| `input` | `#070b0f` | Input wells |
| `border` | `#243040` | Card and input borders |
| `border-subtle` | `#1e2832` | Header rule, dividers |
| `accent` | `#3ddc97` | Primary action, active nav, healthy state |
| `accent-ink` | `#07140e` | Text on the accent fill |
| `text` | `#e6edf3` | Body text |
| `text-muted` | `#9fb0c3` | Labels, secondary text |
| `text-dim` | `#7d8da0` | Inactive nav, captions |
| `text-faint` | `#4a5866` | Placeholders (including the default hints) |
| `danger` | `#e5484d` | Error border accent |
| `danger-text` | `#ff8f7a` | Error headings, out-of-band marks |
| `danger-surface` | `#1b1113` | Error block fill |

## Decisions I made on our human partner's behalf

Flagged explicitly so they can be checked and overridden.

- **Tailwind v4**, not v3 — it is the current line and integrates with the esbuild-based `@angular/build` builder through `@tailwindcss/postcss` and a `.postcssrc.json`, with no `tailwind.config.js`.
- **Design tokens as CSS custom properties** declared in Tailwind's `@theme` block, so colour, spacing and type live in one file.
- **A thin layer of component classes** (card, button, field, pill, result-block) composed with `@apply`, rather than raw utility strings repeated across templates. This is the mitigation for approach C's named trade-off; without it the "smeared classes" anti-goal is reached by default.
- **A drift test.** A Python test parses the threshold defaults out of `app/config.py` and asserts they match the UI's constants file, so a server retune cannot silently make the UI's hint wrong. This is the mitigation for chosen option 1's named risk, and it follows the repo's existing text-contract test pattern.
- **Hint wording says "shipped default"**, not "the default", so it does not claim to describe this particular deployment.
- **Health polling: every 10 seconds, paused while `document.hidden`, with at most one request in flight.** The single-in-flight rule is not speculative — the Groups panel's rebuild poller shipped with exactly this bug and a stale response could strand the panel.
- **`CameraPreviewComponent` stays as it is** — a dumb video-plus-oval element. The new photo component wraps it rather than replacing it, so the oval guide and its insecure-context handling are not rewritten.
- **The Faces panel offers Camera and Upload as two modes**, with upload remaining the default so the existing flow and its tests are undisturbed.
- **The photo component takes per-panel policy inputs** — capacity, whether removal is allowed, whether restarting the camera is allowed — rather than adopting any one panel's rules as the contract. The four panels genuinely disagree: Challenge must forbid per-step removal (dropping a step desynchronises `stepIndex()` from the challenge, a bug already caught and fixed) and must never stop/start mid-flow, because `cross_step.scale_growth` compares absolute bounding-box pixels; Liveness allows per-frame removal across 2–5 frames; Faces and Matching hold a single image where retake means overwrite and may need to restart a stopped camera. A component that hardcoded Challenge's rules would break the others, and one that hardcoded Liveness's would reintroduce a fixed bug.
- **`CameraService` stays `providedIn: 'root'`.** Its `start()` begins by calling `stop()`, so two simultaneously-mounted photo components would silently kill each other's stream — the "silently dead camera" anti-goal. Hash routing mounts exactly one panel at a time, so this cannot currently happen; the rule is documented on the service, the photo component owns `ngOnDestroy` teardown now that panels no longer hold the stream signal, and a test pins the one-at-a-time assumption so a future split-screen layout fails loudly rather than silently.
- **"Far outside the default" means an order of magnitude or more** — a value below one tenth or above ten times the shipped default. None of the override fields carry pydantic bounds, so there is no server-side rule to borrow and this threshold is a UI invention. It catches the 80× and 83× values that caused the original 422 without firing on ordinary tuning.
- **The drift test imports `Settings()` rather than parsing `config.py` as text**, and covers all seventeen override inputs, not the nine in the appendix. Parsing cannot read `challenge_same_subject_max_distance`, which is a derived `@property` returning `1.0 - face_match_threshold`. Importing also lets the test pin the two UI constants that mirror server limits — `MAX_FRAMES` in the liveness panel against `liveness_max_frames`, and `MAX_CAPTURE_SIDE` in the camera service against `max_image_side`.
- **The health badge has four states:** *unknown* (first paint, before any response), *healthy* (`200`), *degraded* (`503`, the dependencies-not-ready case), and *unreachable* (transport failure). `/health` never says which dependency failed and `HealthResponse.detail` is always null on success, so the badge shows status and round-trip latency only. It sits alongside the existing `GET /health` button in Diagnostics rather than replacing it — the button is an explicit probe with a full response body, the badge is ambient.

---

## What the builder is left to decide

- The exact spacing and type scale, within the chosen direction.
- Whether to use an icon set at all, and which.
- The per-panel layout for the five panels other than Liveness, following the two-column pattern where it fits and departing where it does not. Diagnostics and Groups have no camera and will not fit it.
- The internal component boundaries of the photo-capture component, beyond its public inputs and outputs.
- Test structure for the restyle, subject to the constraint that existing semantic queries stay meaningful.

---

## Appendix: shipped threshold defaults

From `app/config.py` as of this writing, covering the six shared and three liveness-only override inputs. The eight challenge-only inputs (`config.py:47-52`) have defaults too and get the same treatment; they are omitted here only because one of them is derived rather than literal. The drift test pins all seventeen by importing `Settings()`, so this table is a reader's aid, not the test's source of truth.

| Field | Default |
|---|---|
| `face_blur_min_variance` | 50.0 |
| `face_brightness_min` | 40.0 |
| `face_brightness_max` | 220.0 |
| `face_min_side_px` | 80.0 |
| `face_match_threshold` | 0.40 |
| `liveness_threshold` | 0.50 |
| `liveness_min_distance` | 0.05 |
| `liveness_min_planarity` | 0.06 |
| `liveness_min_view_change` | 0.025 |
| `liveness_max_frames` | 5 |

Two of these carry `# NEEDS TUNING` comments in `config.py` (`liveness_min_distance`, `liveness_min_planarity`), which is further reason the drift test matters.
