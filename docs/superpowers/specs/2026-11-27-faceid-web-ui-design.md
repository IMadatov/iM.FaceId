# iM.FaceId Web UI — Design

Date: 2026-11-27
Status: Draft — awaiting approval

## Intent and why

The service in `app/` is JSON-only. Every feature is exercised today by
hand-built curl calls or Swagger's **Try it out**, and two features —
passive multi-frame liveness and the two-step challenge flow — cannot be
exercised by hand at all, because they require several camera frames of a
moving person captured under framing constraints. Nobody can see those
endpoints work without writing a client first.

This project builds an Angular single-page app, served by the API itself,
that covers every existing endpoint, with real webcam capture for the
liveness flows.

The scope was set in conversation as "what features we have, so we do":
full coverage of the current API surface, no new API behaviour.

## Goals

- A clickable panel for every endpoint in the live API surface.
- Webcam capture driving `/v1/faces/liveness` and
  `/v1/faces/liveness/challenge`, including the on-screen guide oval at
  the client fractions the docs specify (`fit_oval` ≈ 0.37 of preview
  height, `approach` ≈ 0.72).
- Rejections on the challenge panel rendered as coaching text keyed off
  `failed_check` — not a raw JSON dump.
- Ships with the API: one image, one port, no separate deployment.
- `docs/CLIENT_API.md` corrected for `/v1/faces/liveness` (see below).

## The source of truth is the code, not CLIENT_API.md

`docs/CLIENT_API.md` is **stale** for `POST /v1/faces/liveness`. The code
(`app/api/schemas.py:73-84`, `app/api/routes.py:180-280`) enforces a
motion-parallax / planarity gate that the client doc does not mention:

- extra request fields `liveness_min_planarity`,
  `liveness_min_view_change`
- extra response field `planarity_residual` (null when planarity is
  relaxed to 0)
- extra rejections: "not enough head movement", "face looks flat", and a
  503 when the model pack exposes no keypoints

`docs/LIVENESS_API.md:26-132` documents the real behaviour, including
that frames need a genuine ~13° head rotation — "straight → right →
left → straight works well; three frontal selfies do not".

This is load-bearing for the capture wizard. Built from CLIENT_API.md's
"frames vary enough" wording, the UI would coach a slight shift, users
would fail on `view_change`, and the flagship feature would be
unpassable while looking correct.

**Decided:** build to the code. The multi-frame panel prompts an explicit
head turn, exposes both override fields, and displays
`planarity_residual`. Fixing the `/v1/faces/liveness` section of
`docs/CLIENT_API.md` is in scope for this project.

## Non-goals

- No changes to API behaviour, routes, or schemas. If the UI needs
  something the API does not expose, that is a separate conversation.
  (Doc corrections are not API changes and are in scope.)
- No authentication or multi-user support. The service has none, and the
  UI inherits that; it stays an internal tool reached over `localhost`.
- No i18n framework. The UI is **English**. The Uzbek coaching strings
  from `docs/CLIENT_API.md` are displayed verbatim where the challenge
  contract prescribes them, because they are the real client-facing copy
  and seeing them is the point — but they are literals, not a
  translation layer.
- No persistence of captured images anywhere. Frames live in browser
  memory for the duration of a request.
- No mobile-browser support in this iteration (see Constraints).
- Not a production operator dashboard: no charts, no audit history, no
  role separation.

## Anti-goals

Things that would make this a failure even if every panel worked:

- **Shipping biometric images anywhere they persist.** No logging of
  frames, no localStorage, no analytics. The API already strips image
  data from validation errors on purpose (`app/main.py`
  `_validation_exception_handler`); the UI must not reintroduce that leak
  from the other side.
- **A silently dead camera.** A blocked `getUserMedia` that looks like a
  broken app, with no explanation, is worse than no camera UI.
- **Becoming a second source of truth for API semantics.** Thresholds,
  bands, and defaults live on the server. The UI sends `null` to mean
  "server default" and must not hardcode its own copies of the numbers
  as behaviour, only as display hints.
- **A node toolchain that breaks the Python build.** `pytest` and
  `docker compose up` must keep working for someone who never installs
  npm.

## Constraints

- **Secure context for camera.** `getUserMedia` requires HTTPS or
  `localhost`. The service serves plain HTTP. Decision (chosen in
  conversation, option A): support the desktop `localhost` case only. No
  TLS work, no mkcert, no cert distribution. A phone on the LAN at
  `http://192.168.x.x:8000` will not get a camera prompt.
  - **My call, folded in:** the UI detects `window.isSecureContext ===
    false` and shows an explanatory banner on the camera panels instead
    of appearing broken. This is the cheap half of option C and
    forecloses the worst failure mode above.
  - If phone testing is wanted later, the path is an HTTPS tunnel
    (e.g. `ngrok`) with no code change.
- **Same origin, no CORS.** `app/main.py` installs no CORS middleware.
  Serving the built SPA from the API as static files keeps the UI on
  `:8000` and avoids adding one. A separately-served dev build does need
  a proxy — see Local development.
- **OpenAPI baseline test.** `tests/test_openapi_contract.py` pins the
  path signature. A `StaticFiles` mount does not appear in
  `openapi.json`, so this stays green — but the UI must be mounted, not
  added as routes.
- **Docker contract test.** `tests/test_docker_contract.py` asserts the
  Dockerfile bakes models and runs uvicorn, and asserts against
  `Dockerfile` and `Dockerfile.gpu` independently. A build-stage addition
  must keep those assertions true.
- **The deployed instance is the same artifact.** `docker-compose.yml`
  publishes `8000:8000` on all interfaces — unlike qdrant, pinned to
  `127.0.0.1` — and the Jenkinsfile deploys that image. An
  unconditionally-mounted UI would therefore put an unauthenticated
  one-click `DELETE /v1/faces` (wipes every embedding) and a
  group-rebuild trigger in front of anyone who can reach the deploy
  host, while the camera panels could not work there anyway.
  **Decided: the mount is behind an env flag, off by default in the
  deployed image**, on for local use. This keeps the "localhost tool"
  framing honest and costs one setting.
- **Model availability.** With no liveness model loaded the server
  returns 503 on liveness paths (`challenge` returns it as
  `<step>.liveness_ready`). The UI must present that as a server
  configuration problem, not user error.
- Toolchain present: Node 24.15, npm 11.12, Angular CLI available.

## Approaches

Three were considered.

1. **Static HTML/JS served by FastAPI, no build step.** Zero toolchain
   cost, no Dockerfile change, same origin. Rejected by the user in
   favour of 2; its weakness is hand-rolled state management across ~15
   panels and a stateful capture wizard.
2. **Angular SPA in `web/`, built to static, served by FastAPI.
   — CHOSEN.** Real component and state structure for the panel count
   and the multi-step wizard; typed models for the request/response
   shapes. Costs a node toolchain in a Python repo, a build step, and a
   multi-stage Dockerfile. The user chose Angular specifically.
3. **Streamlit or Gradio.** Stays in Python, pip-installable. Rejected:
   it is a second server process, and camera capture is weakest exactly
   where this project needs it most — two separately-triggered captures
   with live on-screen framing guidance fights the framework.

## The how, as decided

- **Framework:** Angular (user's choice). Standalone components, Angular
  CLI defaults.
- **Location:** `web/` at the repo root, its own `package.json`. Not
  inside `app/`.
- **Serving:** build output mounted into FastAPI via `StaticFiles` with
  `html=True` so client-side routes resolve, gated on the env flag
  above. Mounted at a path that cannot shadow `/v1`, `/health`, or
  `/docs`.
- **Delivery:** multi-stage build — a node stage builds `web/`, the
  python stage copies the built assets in. Applied to **both**
  `Dockerfile` and `Dockerfile.gpu`: compose runs `api-gpu` on the same
  port 8000, so building the UI into only one image means it silently
  404s for anyone on the GPU profile.
- **Thresholds:** every optional override field sends `null` unless the
  user explicitly sets it, matching the documented "omit means server
  default" contract.
- **Server-configured limits** (`liveness_max_frames`, the fill bands,
  centre tolerance) are not exposed by any endpoint, and adding one is a
  non-goal. The documented defaults are hardcoded as **display hints
  only** — the oval geometry and the frame-picker cap. The server's 422
  remains the sole authority on pass/fail. Consequence accepted: against
  a server running non-default env values, the oval and frame cap can
  disagree with it; the rejection message is still correct.
- **Error handling:** on the challenge panel, branch on the type of
  `detail` exactly as the client contract requires — string means a real
  rejection with coaching context, array means a malformed request, i.e.
  a UI bug. On every other panel, show the raw `detail` string. No
  substring-sniffing of English error text to synthesise coaching
  elsewhere: that is brittle and recreates the second-source-of-truth
  anti-goal.
- **Verification:** this development machine has no `/dev/video*`, so
  neither capture flow can be seen working here. The plan ends with a
  manual webcam checklist to be run on a machine with a camera at
  `localhost`. Automated UI tests use a fake/synthetic video source at
  most; a green test run is not evidence either capture flow works.

## Left to the builder

- Angular project layout within `web/`: module/component boundaries,
  routing structure, state approach, styling choice.
- The specific mount path and whether assets sit under a prefix.
- How panels are grouped into screens — the endpoints fall into natural
  clusters (enrollment, matching, liveness, groups, diagnostics), but the
  exact navigation is a UI judgement.
- Whether the generated OpenAPI schema is used to produce typed models or
  they are hand-written. If hand-written, take them from
  `app/api/schemas.py`, not from `docs/CLIENT_API.md` — see the staleness
  note above.
- The env flag's name and where it is read (`app/config.py` `Settings`
  alongside the existing settings is the obvious home).
- Whether the node build stage can reach an npm registry on the deploy
  host. Assumed yes, since that is the standard arrangement; if a deploy
  fails on it, the fallback is building the asset in a separate CI stage
  rather than inside the image.
- Local development ergonomics: `ng serve` with a dev proxy to `:8000`
  versus always building. Either is fine; the built path is what ships.
- Test approach for the UI. Note that the Python suite must not come to
  depend on node being installed.
