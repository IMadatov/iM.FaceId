# iM.FaceId

iM.FaceId is an on-premise FaceID microservice for internal student attendance verification. The default Docker Compose stack runs on CPU; an optional GPU profile uses NVIDIA hardware when available. It enrolls face embeddings in Qdrant, supports 1:1 verify and 1:N search for duplicate detection, and exposes a FastAPI OpenAPI surface at `/docs` for manual testing. MVP is intended for internal network use only; there is no authentication layer.

## Prerequisites

- Docker and Docker Compose (API + Qdrant)
- Optional for host-side development: Python 3.11+

## Deploy with Docker Compose (recommended)

Build the API image (downloads InsightFace + liveness models into the image) and start the stack:

```bash
docker compose up --build -d
```

**Daily restarts** (no download): omit `--build` so Docker reuses the existing image:

```bash
docker compose up -d
```

Rebuild only when `requirements.txt` / download scripts change, or after a cache wipe. Model download is a separate Docker layer, so editing `app/` code does **not** re-download models.

- API / Swagger: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Qdrant HTTP/gRPC are bound to loopback only (`127.0.0.1:6333` / `6334`) for local debug; the API reaches Qdrant on the Compose network

Resource defaults (edit `docker-compose.yml` to change):

| Service | CPUs | Memory |
|---------|------|--------|
| `api` | 4.0 | 4g |
| `qdrant` | 1.0 | 2g |

Postgres is **not** started by Compose — the API uses the host OS Postgres instance. Copy `.env.example` → `.env` (gitignored) with `DATABASE_URL` pointing at `host.docker.internal:5432` for Compose, or `localhost:5432` for host uvicorn. Ensure DB/user exist and `pg_hba.conf` allows Docker bridge connections.

Stop:

```bash
docker compose down
```

## GPU deploy (optional)

Requires NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host.

Do **not** run default `api` and `api-gpu` together (both bind host port `8000`). `docker compose --profile gpu up` starts every service in the profile **and** unprofiled services, so start only Qdrant and the GPU API:

```bash
docker compose --profile gpu up --build -d qdrant api-gpu
```

`FACE_DEVICE` defaults to `auto` (CUDA when available, otherwise CPU fallback).

| Service | CPUs | Memory | Notes |
|---------|------|--------|-------|
| `api-gpu` | 2.0 | 4g | needs NVIDIA GPU |
| `qdrant` | 1.0 | 2g | same as CPU stack |

## Local setup (optional host venv)

Use this only when iterating on Python code without rebuilding the image.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Start Qdrant only (Postgres must already be running on the host):

```bash
docker compose up -d qdrant
```

Download InsightFace models (SCRFD + `buffalo_sc`):

```bash
python scripts/download_models.py
```

Optional liveness / anti-spoof model (MiniFASNet-V2 ONNX):

```bash
python scripts/download_liveness_model.py
```

Optional gender model (InsightFace `genderage.onnx`) — the `/v2` face endpoints
return `503` without it:

```bash
python scripts/download_gender_model.py
```

This pulls the official `buffalo_l` pack from InsightFace's own GitHub release,
extracts only `genderage.onnx` into `./models/gender/`, and discards the rest.
It is a ~288 MB download for a 1.3 MB file, traded deliberately for upstream
provenance; the extracted file is verified against a pinned SHA-256 and the
script exits non-zero naming both digests if it does not match. Re-running with
a valid file present verifies it and exits without re-downloading.
`GENDER_MODEL_URL` overrides the source.

InsightFace writes weights under `MODEL_DIR` (default `./models`). The library typically stores the pack at `<MODEL_DIR>/models/buffalo_sc` — set `MODEL_DIR` before running the script if you want a different location. Liveness defaults to `./models/liveness/minifasnet_v2.onnx`.

Run the API on the host:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Client integration:** full endpoint reference (request/response JSON, errors, flows) → [docs/CLIENT_API.md](docs/CLIENT_API.md)

## Swagger manual checklist

Use **Try it out** on each endpoint in order:

1. **Enroll** — `POST /v1/faces` JSON (`image_base64` + optional knobs) → save `face_id`. `"liveness": true` runs MiniFASNet first.
2. **Update** — `PUT /v1/faces/{face_id}` same JSON shape → `"updated": true`.
3. **Search** — `POST /v1/faces/search` JSON (`image_base64`, optional `limit` / `min_score` / liveness knobs).
4. **List faces** — `POST /v1/faces/list` JSON (`limit`, `offset` optional).
5. **Groups rebuild** — `POST /v1/faces/groups/rebuild` JSON (`min_score`, `min_size`, `top_k` optional) → `202` + `run_id`. Poll `GET /v1/faces/groups/rebuild/{run_id}` or list runs with `GET /v1/faces/groups/rebuild`. Concurrent rebuilds → `409`.
6. **Groups** — `POST /v1/faces/groups/list` JSON (`min_size` optional) → latest **completed** Postgres snapshot.
7. **Liveness** — `POST /v1/faces/liveness` JSON (`images_base64`, optional quality / liveness knobs) → multi-frame passive liveness; rejects static photo/screen.
8. **Challenge liveness** — `POST /v1/faces/liveness/challenge` — guided two-step liveness (oval, then move closer). See [docs/CLIENT_API.md](docs/CLIENT_API.md).
9. **Verify** — `POST /v1/faces/{face_id}/verify` JSON (`image_base64`, optional `match_threshold` / liveness knobs).
10. **Delete** — `DELETE /v1/faces/{face_id}` → `"deleted": true`.
11. **Clear all** — `DELETE /v1/faces` → wipe embeddings (`deleted_count`).
12. **Count / exists / stats** — `GET /v1/faces/count`, `GET /v1/faces/{face_id}`, `GET /v1/stats` (no body).

Mutating / query endpoints that take client options use **`application/json`** Request bodies (Swagger like Login). Image endpoints require `image_base64`; optional knobs: `liveness`, quality thresholds, `liveness_threshold`, verify `match_threshold`, search `limit`/`min_score`. Omit a key → env default.

Liveness is **off by default**. When `liveness` is `true`, the service detects the face first, runs **face quality** checks, then crops with `LIVENESS_CROP_SCALE` (Silent-Face 2.7) and runs MiniFASNet. Quality or spoof fail → `422` (distinct messages); if the ONNX model is missing → `503`.

```bash
IMG=$(base64 -w0 face.png)
curl -s http://localhost:8000/v1/faces \
  -H 'Content-Type: application/json' \
  -d "{\"image_base64\":\"$IMG\",\"liveness\":true,\"blur_min_variance\":80,\"liveness_threshold\":0.7}"
```

Optional: enroll a second photo of the same person, then **rebuild groups** or **Search** — both ids should appear together (fraud signal).

## Web UI (optional, off by default)

An Angular app under `web/` gives a browser UI over every endpoint above —
enroll/search/verify, multi-frame liveness, the two-step challenge flow with
a live camera guide, and group rebuild — for manual exploration without
Swagger's raw JSON forms.

**It is not served by default, even though the built assets ship inside both
Docker images.** `WEB_UI_ENABLED` defaults to `false` in `.env.example` and in
`docker-compose.yml`. Turn it on explicitly, from your shell, not by editing
the compose file:

```bash
WEB_UI_ENABLED=true docker compose up -d
```

or for a host venv:

```bash
WEB_UI_ENABLED=true uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open **`http://localhost:8000/ui/`**.

**Why off by default:** Compose publishes the API port on all interfaces
(`8000:8000`), this service has no authentication layer anywhere in front of
it, and the UI includes a one-click "Delete all faces" control that calls
`DELETE /v1/faces` — an unauthenticated, always-on UI would turn that into a
one-click wipe of every enrolled face for anyone who can reach the port.

**Building `web/` yourself** (only needed if you are not using the images
built by `docker compose build`, which already bake in the compiled assets):

```bash
cd web
npm install
npm run build
```

This produces `web/dist/im-faceid-web/browser/`, which `WEB_UI_DIST` (default
`./web/dist/im-faceid-web/browser`, baked to `/app/web-ui` in both Docker
images) points at.

**Camera access is `localhost`-only.** Browsers only expose
`navigator.mediaDevices.getUserMedia` in a *secure context*, and `http://
localhost` (and usually `http://127.0.0.1`) is specially exempted from the
HTTPS requirement — `http://<your-LAN-IP>:8000` is not. Opening the UI from
a phone or another machine on the LAN over plain HTTP gets no camera prompt
at all; the UI shows an explicit banner explaining this instead of failing
silently. If you ever need to test from a phone, put an HTTPS tunnel in
front of port 8000 (any `localhost`-forwarding tunnel tool works) so the
phone's browser sees a secure context — this project does not configure TLS
itself, and setting one up is outside the normal workflow.

**Manual verification:** no `/dev/video*` exists on the machines used to
build this feature, so the camera-dependent flows (multi-frame liveness, the
challenge flow, and several camera-lifecycle edge cases) cannot be exercised
by any automated test here. See
[docs/WEB_UI_VERIFICATION.md](docs/WEB_UI_VERIFICATION.md) for the manual
checklist a tester with real hardware should run before relying on either
liveness flow.

## Environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `QDRANT_URL` | Qdrant HTTP URL | `http://localhost:6333` (Compose: `http://qdrant:6333`) |
| `QDRANT_COLLECTION` | Collection name | `faces` |
| `DATABASE_URL` | SQLAlchemy URL for group runs (host Postgres) | See `.env` / `.env.example` (`imfaceid` @ `localhost` or `host.docker.internal`) |
| `FACE_DEVICE` | Inference device (`auto`, `cpu`, or `cuda`) | `auto` |
| `FACE_MATCH_THRESHOLD` | Default 1:1 verify cutoff (JSON `match_threshold` overrides) | `0.40` |
| `FACE_SEARCH_MIN_SCORE` | Default min score for search / group rebuild (JSON `min_score` overrides) | `0.40` |
| `FACE_SEARCH_DEFAULT_LIMIT` | Default top-K | `5` |
| `FACE_SEARCH_MAX_LIMIT` | Maximum search limit | `20` |
| `FACE_GROUPS_MIN_SIZE` | Default minimum group size | `2` |
| `FACE_GROUPS_ANN_TOP_K` | ANN neighbor edges per face during rebuild | `20` |
| `FACE_GROUPS_KEEP_RUNS` | Completed runs retained after prune | `2` |
| `FACE_GROUPS_MAX_FACES` | Legacy soft-warning threshold on rebuild size | `5000` |
| `FACE_LIST_DEFAULT_LIMIT` | Default page size for `GET /v1/faces` | `100` |
| `FACE_LIST_MAX_LIMIT` | Max page size for face id listing | `1000` |
| `MODEL_DIR` | ONNX / InsightFace weights directory | `./models` (Compose image: `/app/models`) |
| `LIVENESS_MODEL_PATH` | MiniFASNet-V2 ONNX path | `./models/liveness/minifasnet_v2.onnx` (Compose: `/app/models/liveness/minifasnet_v2.onnx`) |
| `GENDER_MODEL_PATH` | InsightFace `genderage.onnx` path (`/v2` endpoints return `503` if missing) | `./models/gender/genderage.onnx` (Compose: `/app/models/gender/genderage.onnx`) |
| `LIVENESS_THRESHOLD` | Default min live-class probability (JSON `liveness_threshold` overrides) | `0.50` |
| `LIVENESS_CROP_SCALE` | Face crop expansion for MiniFASNet | `2.7` |
| `FACE_BLUR_MIN_VARIANCE` | Default min Laplacian variance (`liveness=true`); JSON override; `0` disables | `50` |
| `FACE_BRIGHTNESS_MIN` | Default min mean gray; JSON override; `0` disables low check | `40` |
| `FACE_BRIGHTNESS_MAX` | Default max mean gray; JSON override; `255` disables high check | `220` |
| `FACE_MIN_SIDE_PX` | Default min face bbox side in px; JSON override; `0` disables | `80` |
| `MAX_IMAGE_SIDE` | Max image side after resize | `640` |
| `MAX_UPLOAD_BYTES` | Upload size limit (bytes) | `5000000` |
| `WEB_UI_ENABLED` | Mount the built Angular UI at `/ui` (see [Web UI](#web-ui-optional-off-by-default)) | `false` |
| `WEB_UI_DIST` | Directory of built UI assets served at `/ui` | `./web/dist/im-faceid-web/browser` |

You can place these in a `.env` file in the project root (see `app/config.py`).

## Security (MVP)

- **Internal network only** — do not expose this service to the public internet without auth (API key, mTLS, etc.).
- **No auth in MVP** — callers are trusted on the internal network.
- Uploaded images are not durably stored by the service; only embeddings live in Qdrant. Note that Starlette may spool large multipart uploads (over ~1 MB) to temporary files, which are deleted when the request ends.

## Tests

```bash
pytest tests/ -v -k "not insightface_smoke"
```

Set `RUN_INSIGHTFACE_SMOKE=1` to include the optional InsightFace integration smoke test (requires downloaded models).

Set `RUN_GENDER_SMOKE=1` to include the gender oracle smoke test, which checks
our `P(male)` against upstream InsightFace's own answer on the same weights and
faces (requires `scripts/download_gender_model.py` to have run):

```bash
RUN_GENDER_SMOKE=1 pytest tests/test_gender_smoke.py -v
```
