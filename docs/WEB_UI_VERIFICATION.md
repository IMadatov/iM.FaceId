# Web UI manual verification checklist

This checklist is the handoff for a human tester with a real webcam. It exists
because the development/CI machines that built this feature have no
`/dev/video*`: no automated test can prove that a real face passes the
liveness or challenge gates, only that the capture *geometry* and *wiring*
work against a fake video track (see `web/` Karma/Vitest specs, 108 tests /
13 files, and `tests/test_web_ui_mount.py`). A green test run is not evidence
that either camera flow works against a real face.

**Nothing in this document has been run.** Every item below is unchecked by
design. Check a box only after you personally observed the stated result on
real hardware.

## Before you start: this is biometric data

Every capture in this checklist is a photo of your own face. The service
already treats this as sensitive — it strips the request body (`input`/`ctx`)
from its own validation error responses (`app/main.py`'s
`RequestValidationError` handler) specifically so a face image never ends up
in a log or an error payload — and the UI persists nothing itself: no
`localStorage`, no capture logging, no base64 written anywhere client-side.

**If you file a bug while running this checklist:**
- Do **not** paste a captured frame's base64 data into a ticket, chat, or
  commit message.
- Do **not** attach or save a captured image file.
- Describe what you saw (status code, `failed_check`, numeric measurements,
  on-screen text) instead. Every item below asks you to record numbers and
  text, never the image itself.

## Prerequisites

- A machine with a working webcam and a browser that supports
  `getUserMedia` (Chrome, Firefox, or Safari).
- This repo checked out, with `requirements.txt` installed in `.venv` and
  `web/` buildable (`cd web && npm install` once, if not already done).
- One known, clearly-lit face available to the camera (yourself, or another
  consenting person) for the non-camera panel checks and the capture flows.
- A still photo of a face (printed, or shown full-screen on a second device)
  for the anti-spoof item.

## 1. Start the stack with the UI enabled

- [ ] Build the Angular app and start the API with the mount turned on:

  ```bash
  cd web && npm run build
  cd ..
  WEB_UI_ENABLED=true uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

  (Or `WEB_UI_ENABLED=true docker compose up --build -d` if testing the
  container image instead of a host venv.)

  **Expected:** the server starts with no "WEB_UI_ENABLED is true but ...
  does not exist" warning in the log — that warning means the build in the
  previous step did not produce `web/dist/im-faceid-web/browser/index.html`.

- [ ] Open **`http://localhost:8000/ui/`** — not `http://127.0.0.1:8000/ui/`
  and not the machine's LAN IP.

  **Why `localhost` specifically:** `getUserMedia` requires a *secure
  context*. The browser treats `http://localhost` (the hostname, not just
  loopback) as secure by a special-case exemption; `http://127.0.0.1` is
  usually also exempted but `http://<LAN-IP>` (e.g. `http://192.168.1.23:8000`)
  is plain HTTP on a non-localhost host and is **not** a secure context. On
  that origin `navigator.mediaDevices` is often entirely absent, and no
  permission prompt ever appears — there is nothing to approve or deny.

  **Expected:** the page loads, title bar / heading reads "iM.FaceId
  diagnostics", and the nav bar shows six links: Diagnostics, Faces,
  Matching, Liveness, Challenge, Groups.

## 2. Non-camera panels, against a known face image

Use a saved face photo (file picker, not camera) for this section so these
checks don't depend on the camera working yet.

- [ ] **Diagnostics panel** (`/ui/#/diagnostics`): click each of "GET /health",
  "GET /v1/stats", "GET /v1/faces/count". **Expected:** each button's result
  renders a 2xx JSON body with no error panel.

- [ ] **Faces panel** (`/ui/#/faces`): choose the known face image via the file
  input, click **Enroll**. **Expected:** JSON result shows a `face_id`
  (UUID-looking string) and no error.

- [ ] Still on Faces: paste that `face_id` into the `face_id` field, click
  **Exists**. **Expected:** result shows `exists: true` (or equivalent
  truthy field) for that id.

- [ ] Still on Faces: click **List** with default `limit`/`offset`.
  **Expected:** the just-enrolled `face_id` appears in the returned list and
  `total` is at least 1.

- [ ] **Matching panel** (`/ui/#/matching`): with the same image loaded via the
  file input, enter the enrolled `face_id` under "Verify (1:1)", click
  **Verify**. **Expected:** result shows `match: true` and a `score` above
  the configured threshold (default 0.40).

- [ ] Still on Matching: click **Search** under "Search (1:N)". **Expected:**
  the result list is non-empty and includes the enrolled `face_id` at the
  top with a high score.

- [ ] **Groups panel** (`/ui/#/groups`): click **Start rebuild**, then poll
  (the panel polls automatically) until `status` shows `completed`.
  **Expected:** `status: completed`, `face_count` ≥ 1, no `error` text. Then
  click **Load snapshot** under "Groups snapshot". **Expected:** `run_id` is
  not null and matches the rebuild just completed.

- [ ] On Faces, clean up: type `DELETE ALL` into the clear-all confirmation
  field, click **Delete all faces**. **Expected:** `deleted_count` ≥ 1 and a
  subsequent **List** click shows `total: 0`.

## 3. Multi-frame liveness — genuine head turn (`/ui/#/liveness`)

This is the item the stale doc used to get wrong: the server's
`liveness_min_view_change` default (0.025) corresponds to roughly **13
degrees of yaw**. A small wobble is not enough — a synthetic 5-degree wobble
scores about 0.009, well under the floor. You must actually turn your head.

- [ ] Click **Start camera**. **Expected:** the browser's camera permission
  prompt appears (first time) and, once granted, a live video preview
  renders inside the oval guide — not a black or frozen frame.

- [ ] Capture exactly 4 frames, performing the **literal motion** the on-screen
  prompt names for each one, pausing at each position before capturing:
  1. "Look straight at the camera." — face the camera directly.
  2. "Turn your head to the right." — rotate your head a real ~15-20
     degrees to your right, not just your eyes.
  3. "Turn your head to the left." — rotate a real ~15-20 degrees to your
     left (past straight, past where frame 2 was).
  4. "Look straight at the camera again." — return to facing the camera.

- [ ] Click **Check liveness**. **Expected:** HTTP 200, `liveness_score`
  comfortably above 0.50 (the default `liveness_threshold`), and
  `planarity_residual` is a non-null number above the configured floor
  (default 0.06) — **not** the string "planarity check disabled". Record
  both numbers.

- [ ] **Negative control — flat photo.** Start the camera again, hold the
  printed/on-screen still photo in front of the camera at each of the 4
  prompts (do not actually rotate the photo in a way that fakes parallax —
  hold it flat and steady). Click **Check liveness**.

  **Expected:** the request is rejected (HTTP 422), and the rendered
  coaching text or raw JSON names a liveness/planarity-related failure
  (e.g. `liveness_score` below threshold, or a planarity/view-change
  complaint) — the flat photo must **not** pass. If it passes, that is a
  bug: file it with the numeric scores you recorded, not the image.

## 4. Challenge-response liveness — two real steps (`/ui/#/challenge`)

- [ ] Click **Start camera**. **Expected:** live preview with a tighter oval
  guide than the Liveness panel's (fit_oval ≈ 0.37 of frame height).

- [ ] Step 1 of 2 (`fit_oval`): position yourself so your face fills the
  drawn oval at a comfortable distance, then click **Capture step**.

- [ ] Step 2 of 2 (`approach`): without stopping the camera, move closer so
  your face fills the larger drawn oval (≈ 0.72 of frame height), then click
  **Capture step**.

- [ ] Click **Submit challenge**. **Expected:** HTTP 200; the steps table
  shows both `fit_oval` and `approach` as `ok`. Record `fill_ratio` for both
  rows (expect roughly 0.30-0.45 for `fit_oval` and 0.60-0.85 for
  `approach` — the server's accept bands) and record the rendered
  `cross_step.scale_growth` (expect ≥ 1.30, the default
  `challenge_min_scale_growth`) and `cross_step.inter_frame_distance`.

- [ ] **Retry without restarting the camera.** Deliberately fail a step (e.g.
  capture `approach` while still far away, so `fill_ratio` lands outside the
  near band) and submit to provoke a 422. Then click **"Start over (keep
  camera on)"** — *not* "Stop camera" — and redo both steps correctly.

  **Expected:** the camera preview never flickers, freezes, or re-prompts
  for permission across the reset (confirming the camera genuinely kept
  running, not just the UI state resetting), and the retried submission
  succeeds. Note there is no per-step "remove" control — only this
  all-or-nothing reset — so this is the only recovery path to test.

## 5. Insecure-context banner (deliberate)

- [ ] Find this machine's LAN IP (e.g. `ip addr` / `ifconfig`) and, with the
  server still running and bound to `0.0.0.0` or the LAN interface, open
  `http://<LAN-IP>:8000/ui/#/liveness` (or `/ui/#/challenge`, or `/ui/#/matching`)
  from the **same** machine's browser (a second tab is fine).

  **Expected:** the camera preview area renders the red-bordered banner
  text "Camera access requires a secure context (HTTPS or localhost)...",
  **no** camera permission prompt ever appears, and no video element is
  present in the DOM for that panel.

- [ ] If you ever need to test from a **phone** or a second machine on the
  LAN (which this item cannot substitute for, since both browser and server
  are on the same box above): do **not** try to make this work over plain
  HTTP. The fix is an HTTPS tunnel (e.g. a `localhost`-forwarding tunnel
  tool that gives you a `https://*.<provider>.app`-style URL) pointed at
  port 8000, so the phone's browser sees a secure context. This project does
  not ship or configure TLS termination anywhere; standing up a tunnel is
  outside the scope of this checklist and should be done ad hoc only if
  phone testing is actually needed.

## 6. Carry-forward items (cannot be covered by any automated test)

These accumulated across the implementation tasks specifically because the
fake video track used in `ng test` cannot exhibit them. Each needs its own
pass/fail on real hardware.

- [ ] **6.1 — Real frame size, not the fake track's degenerate size.** Open
  browser dev tools while a camera panel is active and inspect the captured
  image dimensions (e.g. log `canvas.width`/`canvas.height`, or check a
  captured data URL's decoded size). **Expected:** dimensions reflect your
  webcam's real resolution scaled to the 640px-longest-side cap (e.g.
  640x480, 640x360), never a 1x1 or otherwise degenerate size. A low-end
  webcam must never reproduce the test suite's fake-track geometry.

- [ ] **6.2 — Non-black, non-stale pixels after backgrounding the tab.** With
  a camera panel active, switch to another application or tab for at least
  15 seconds (long enough for the browser to potentially throttle a
  background tab), then switch back and capture a frame immediately.
  Repeat this in **Chrome, Firefox, and Safari** (three separate rows).
  **Expected (per browser):** the captured frame shows a live, current
  image of whatever is in front of the camera right now — not a black
  frame, not a frozen frame from before you backgrounded the tab.

  | Browser | Pass/fail | Notes |
  |---|---|---|
  | Chrome  | [ ] |  |
  | Firefox | [ ] |  |
  | Safari  | [ ] |  |

- [ ] **6.3 — Camera indicator light actually goes out on stop.** Start the
  camera on any panel, confirm your device's physical/OS camera indicator
  light is on, then click "Stop camera" (or navigate away so
  `ngOnDestroy` fires). **Expected:** the indicator light turns off within a
  second or two — confirming the underlying `MediaStreamTrack` was stopped
  (`track.stop()`), not just that the UI stopped showing a `<video>` element.
  A UI-only state change with the light still on is a failure even though
  nothing on screen looks wrong.

- [ ] **6.4 — Rapid stop/start cycling during the frame-size wait.** Click
  **Start camera**, then immediately click **Stop camera** (or navigate
  away) before the preview has visibly appeared, and repeat this rapid
  stop/start cycle 5-10 times in under the ~3 second frame-size wait window.
  **Expected:** no uncaught exception in the browser console, the camera
  indicator light is off after the final stop, and a subsequent clean
  **Start camera** still produces a working live preview. A stuck "camera
  light on with no preview" state, or a console error, is a failure.

- [ ] **6.5 — Challenge rejection recovery without restarting the camera.**
  Covered in detail in section 4's retry item above — re-confirm here as a
  standalone check: after a 422 challenge rejection, the *only* recovery
  control is "Start over (keep camera on)". Confirm clicking it does not
  stop the camera track (cross-check against the indicator light from 6.3)
  and that the subsequent two captures still come from the same running
  track.

- [ ] **6.6 — Real 503 from multi-frame liveness, no model installed.**
  Temporarily point `LIVENESS_MODEL_PATH` at a path that does not exist (or
  rename `models/liveness/minifasnet_v2.onnx` aside) and restart the server.
  Confirm the startup log warns `Liveness model not loaded ... requests with
  liveness=true will return 503`. On the **Liveness** panel, capture frames
  normally and click **Check liveness**.

  **Expected:** HTTP 503, and the panel renders the red-bordered
  "Liveness check unavailable (HTTP 503)" server-fault banner naming
  `scripts/download_liveness_model.py` as the operator fix — **not** the
  normal coaching copy for a failed capture, and not a raw unstyled JSON
  error. This distinguishes "the server isn't configured" from "you failed
  the check," which the UI is required to get right since the two have
  completely different remedies. Restore the model path/file afterward and
  confirm a normal **Check liveness** call succeeds again (HTTP 200).

## Sign-off

Record the date, browser(s)/OS used, and a one-line summary of any box left
unchecked (with the reason) at the bottom of this section when the pass is
complete. Do not include any captured image or base64 payload here.
