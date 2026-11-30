# Gender Classification — `/v2` Endpoints (Design)

Date: 2026-11-30

## Intent and the why

External systems need to know how likely it is that an enrolled student is
male. They do the deciding — which cutoff counts as male, what to do with a
borderline value, whether to store it. This service's only job is to return
the number.

Those same external systems are live against `/v1` today. Their contract
cannot move: not the response bodies, not the request bodies, not the
per-request latency, not the behavior of a deployment that happens to have
a new model file on disk. So gender arrives as a second API version,
`/v2`, bolted beside `/v1` rather than through it.

## Goals

- `POST /v2/faces` and `POST /v2/faces/check` return v1's body plus one new
  field: the probability that the detected face is male.
- The gender model is downloaded by a script and baked into the Docker
  image, like the other two model packs.
- `/v1` is byte-identical in behavior — same responses, same latency, same
  recognition weights.

## Non-goals

- No gender label, no threshold, no "male"/"female" string. A probability
  only.
- No age. The underlying model emits age alongside gender; we drop it,
  because the agreed contract has no field for it.
- No persistence. Nothing about gender is written to Qdrant or Postgres,
  and no store port changes.
- No `/v2` for `search`, `{id}/verify`, `liveness`, `groups`, or any other
  path. Only `faces` and `faces/check`.
- No v1 deprecation. Both versions serve indefinitely.
- **No Angular UI work.** The `/ui` admin app keeps calling `/v1` and shows
  no probability. Decided explicitly, so it doesn't get added by
  assumption later — there is an in-flight UI design pass on this branch
  that this feature must not collide with.
- No quality gating beyond v1's. See "Garbage in, garbage out" below.

## Anti-goals

Things that would make this a failure even if the endpoint works:

- **Any change to the recognition embedding.** The tempting way to get
  gender is to switch the model pack from `buffalo_sc` to `buffalo_l`,
  which also swaps the recognition model (`w600k_mbf` → `w600k_r50`).
  Every vector already in Qdrant would silently stop matching new ones.
  This must not happen.
- **`/v1` paying for a feature it doesn't expose.** If gender inference
  ends up inside the shared detect path, v1 enroll/check/search/verify all
  slow down for nothing.
- **A deployment behaving differently because a file exists.** Dropping
  `genderage.onnx` into the `buffalo_sc` pack directory would change v1's
  behavior by presence alone, with no code or config to point at.

## Constraints

- The shipped model pack is `buffalo_sc`
  ([models/models/buffalo_sc](../../../models/models/buffalo_sc)): only
  `det_500m.onnx` and `w600k_mbf.onnx`. There is no gender model in the
  image today — this feature cannot be built from what's on disk.
- `insightface`'s `FaceAnalysis.get()` runs **every** `.onnx` model found in
  the pack directory. Adding a file there is not inert.
- `DetectedFace` ([app/domain/face.py](../../../app/domain/face.py)) is
  pinned by `tests/test_port_signatures.py`,
  `tests/test_ports_satisfied.py`, and `app/pipeline/fake.py`. Widening it
  touches the whole domain surface.
- The OpenAPI contract is pinned by
  `tests/test_openapi_contract.py` against
  `tests/contract/openapi_baseline.json`. New paths and a new response
  schema mean that baseline must be regenerated — and the diff reviewed to
  confirm no v1 entry changed.
- `tests/test_docker_contract.py` asserts the model-download layer sits
  before `COPY app`, so code edits don't re-download. A new download step
  has to land in that same layer.
- Validation errors must never echo image data
  ([app/main.py](../../../app/main.py) `_validation_exception_handler`).
  Nothing in this feature may widen what appears in an error body.

## Approaches

Both candidates download the same `genderage.onnx`. They differ in where it
runs.

**A. A separate scorer, beside the liveness checker.** A `GenderScorer`
port in `app/domain/ports/`, an ONNX session in
`app/infrastructure/pipeline/onnx_gender.py`, wired onto `app.state` in the
lifespan and reached through a `gender_dep` — structurally identical to
what [app/domain/ports/liveness.py](../../../app/domain/ports/liveness.py)
and `onnx_liveness.py` already do for anti-spoofing. The v2 routes run v1's
logic, then make one extra scoring call.

- *For:* `/v1`'s code path is untouched. `DetectedFace` keeps its shape.
  The model file lives in its own directory, so its presence can't leak
  into v1. The pattern is already in the codebase, so there's nothing novel
  to review.
- *Against:* the face is aligned and cropped twice — once inside
  `FaceAnalysis`, once for the gender session. A few milliseconds, on v2
  only. And that second crop is ours to get right; see the correction
  below.

**B. Fold the model into the pack.** Put `genderage.onnx` in
`models/models/buffalo_sc/`, let `FaceAnalysis` pick it up, add a `gender`
field to `DetectedFace`, and have v2 read it off the existing result.

- *For:* zero duplicated preprocessing; one inference pass total.
- *Against:* it violates two of the three anti-goals. `FaceAnalysis.get()`
  runs all loaded models, so v1 starts paying gender inference on every
  request, and an image with the file behaves differently on v1 than one
  without it.

**Rejected without a full sketch:** a standalone `POST /v2/faces/gender`
that callers hit as a second request — doubles detection cost and isn't the
contract asked for.

**Correction, from the design review.** An earlier draft of A said to reuse
`insightface.model_zoo`'s `Attribute` wrapper and get preprocessing "for
free." That is not available. `Attribute.get(img, face)` does the crop, the
blob, `session.run` **and** `gender = np.argmax(pred[:2])` in one method,
returns `(gender, age)`, and discards the raw `pred` — there is no
probability out of it and no preprocess-only hook. It also wants an
insightface `Face` object, not our `DetectedFace`. So A necessarily
reimplements the preprocessing; see "Scoring" below. This does not change
the choice of A over B, but it does mean the risky part of this feature is
preprocessing fidelity, not routing.

**Chosen: A**, because "the old API is working in external systems" means
v1's behavior must not move, and B moves it.

## The decided design

### The response field

```json
{ "face_id": "string", "liveness_score": 0.0, "is_male_gender_procent": 0.7 }
```

- The name is `is_male_gender_procent`, spelled exactly that way,
  including the `procent` spelling. External systems key off it; it is not
  ours to tidy.
- The value is a **fraction in 0.0–1.0**, not 0–100, matching
  `liveness_score`'s scale on the same body — confirmed, despite the
  `procent` in the name. `0.7` means 70% likely male.
- It is **non-nullable**. If we answer 2xx, the number is there.
- `liveness_score` keeps v1's semantics on these endpoints: `null` unless
  the request asked for `liveness: true`.

### Endpoints

| Method | Path | Request | Response |
|--------|------|---------|----------|
| POST | `/v2/faces` | `FaceImageRequest` (unchanged) | `FaceIdGenderResponse`, 201 |
| POST | `/v2/faces/check` | `FaceImageRequest` (unchanged) | `CheckGenderResponse`, 200 |

Request bodies are v1's `FaceImageRequest` as-is — same fields, same
defaults, same validation. Only the response grows. *(My call: a `v2`
request schema that merely aliases v1's would be a second thing to keep in
sync for no gain.)*

`/v2/faces` enrolls identically to v1: same detection, same quality and
liveness gates in the same order, same `uuid4` face id, same
`store.upsert`. `/v2/faces/check` is the same preflight as v1 — all gates,
no store write.

**Order within the route, and why it matters.** Gender scoring runs *after*
every existing gate passes and *before* `store.upsert`:

1. decode → 2. detect → 3. quality + liveness gates → 4. **gender score**
→ 5. `store.upsert` → 6. respond.

A rejection at 3 fails exactly as v1 does, same status and message, and we
spend no inference on a request we're about to reject. Putting 4 before 5
means a scoring failure leaves **nothing** in Qdrant: if the upsert landed
first and scoring then raised, the store would keep a vector under a
`face_id` the caller never received — an orphan that the `groups/rebuild`
job would later happily cluster. There is no 2xx we could give for that
request, so there must also be no write.

### Garbage in, garbage out — accepted deliberately

On v1, `_maybe_face_quality` ([app/api/routes.py:93](../../../app/api/routes.py)) early-returns
unless the request sets `liveness: true` — and it defaults to `false`. So a
default `/v2` request skips blur, brightness and `min_side_px`, and will
return a confident probability for a 40-pixel motion-blurred face.

**This is intended.** `/v2` mirrors v1's gating exactly; it does not add a
quality floor of its own. The alternative — always enforcing quality on
`/v2` — would reject requests v1 accepts, which is a behavioral divergence
between versions, and the point of this design is that the two versions
differ by exactly one response field. Callers who want a trustworthy number
send `liveness: true`, which turns the quality gates on as it does on v1.
`docs/CLIENT_API.md` must say this plainly in the `/v2` section.

Consequently, the test list's "every v1 rejection still rejects" holds for
blur *only* with `liveness: true`; the default-request case is a test that
asserts a number comes back, not a 422.

### Where the code goes

- `app/domain/ports/gender.py` — `GenderScorer` protocol: `ready() -> bool`
  and `score_male_bgr(image_bgr, bbox=None) -> float`, mirroring
  `LivenessScorer`'s shape and its positional-or-keyword `bbox`.
- `app/infrastructure/pipeline/onnx_gender.py` — the real scorer, plus a
  `load_gender_scorer(...)` factory with the same CUDA→CPU fallback
  `load_liveness_checker` has, returning an `UnavailableGenderScorer` when
  the file is missing or won't load.
- `app/pipeline/onnx_gender.py`, `app/pipeline/fake_gender.py` — the
  thin re-export shims the sibling modules use.
- `app/api/v2_routes.py` — a second `APIRouter`, included in `create_app`
  after the v1 router. v1's `routes.py` is not edited. *(My call: a
  separate module, so "did this touch v1?" is answerable from the file
  list alone.)*
- `app/api/schemas.py` — the two new response models, added at the end.
  Existing models are not touched.
- `app/deps.py` — `gender_dep`, following `liveness_dep` exactly.

The shared helpers in `routes.py` that v2 needs —
`_decode_base64_image`, `_run_quality_and_liveness`, `_resolve` — are
imported, not copied, so a gate change can't drift between versions. *(My
call. They're private-by-underscore but same-package; the alternative is
moving them to a shared module, which edits v1's file.)*

### The model and its download

- `scripts/download_gender_model.py` fetches `genderage.onnx` into
  `MODEL_DIR/gender/`, with `GENDER_MODEL_URL` overriding the default
  source — a direct copy of
  [download_liveness_model.py](../../../scripts/download_liveness_model.py)'s
  structure.
- New settings: `gender_model_path: str = "./models/gender/genderage.onnx"`.
- Both `Dockerfile` and `Dockerfile.gpu` gain the script to the existing
  `COPY scripts/...` line and `&& python scripts/download_gender_model.py`
  to the existing `RUN`, keeping it inside the pre-`COPY app` layer.
- **`docker-compose.yml` sets `GENDER_MODEL_PATH:
  /app/models/gender/genderage.onnx` on both the `api` and `api-gpu`
  services**, and `tests/test_docker_contract.py` asserts it. The default
  resolves correctly under `WORKDIR /app` without this, but only by
  accident, and every other model path is explicit there
  (`LIVENESS_MODEL_PATH` at `docker-compose.yml:36,59`). Implicit-by-luck is
  how staging surprises happen.
- The download script **pins a SHA-256 of the weights** and fails loudly on
  mismatch. Unlike the liveness model, a wrong-but-loadable gender model
  returns plausible numbers forever instead of crashing.
- `.gitignore` should already cover `models/`; confirm, so the weights
  aren't committed.
- The builder picks the exact download URL — a mirror serving the
  `buffalo_l`/`antelopev2` `genderage.onnx`.

### Scoring

The preprocessing must be reimplemented (see the Approaches correction), and
it must match upstream exactly, because every way of getting it wrong
produces finite, in-range, confident, wrong numbers. Mirror
`insightface/model_zoo/attribute.py`:

- `face_align.transform(center, size, input_size[0] / (max(w, h) * 1.5), rotate=0)`
  — note the **1.5** crop expansion,
- `cv2.dnn.blobFromImage(scalefactor=1/128.0, mean=127.5, swapRB=True)`,
- input size `(96, 96)`; assert the loaded session's input shape is
  `(1, 3, 96, 96)` **at load time**, not by one-off manual inspection.

The model emits 3 values: two gender logits and a scaled age. Softmax the
two logits; `P(male)` is index **1**, per upstream's
`gender = np.argmax(pred[:2])` where `1` means male. Age is computed and
discarded.

### Verifying the number is really P(male)

The unit tests below exercise softmax and shape handling, and
`FakeGenderScorer` bypasses the model entirely — so **nothing in that set
would catch a preprocessing error or an inverted index.** Those are the two
bugs that matter here and they are invisible to every cheap test. So the
plan includes one test that runs the real weights:

`tests/test_gender_smoke.py`, gated behind `RUN_GENDER_SMOKE=1` exactly as
`tests/test_insightface_smoke.py` gates on `RUN_INSIGHTFACE_SMOKE=1`. It
loads the real `.onnx` and, for a handful of faces, asserts that
`our P(male) > 0.5` agrees with upstream `Attribute.get()`'s own `gender`
label on the same images. Upstream becomes the oracle, so the test pins
preprocessing fidelity and index orientation together without needing
ground-truth labels of our own. It must fail if `swapRB`, the mean/std, the
1.5 crop scale, or the index is changed — the builder should confirm that
by breaking each one.

This step is not optional. Without it the feature ships unverified, and
"unverified" here means plausibly backwards.

### When the model is missing or scoring fails

Both cases answer **503**, both by raising `DependencyUnavailableError`,
which `_register_exception_handlers` ([app/main.py:97](../../../app/main.py))
already maps:

- **Missing / unloadable at startup:** the scorer's `ready()` is false, and
  the route raises before doing any work — the shape `_maybe_liveness`
  ([app/api/routes.py:105](../../../app/api/routes.py)) already uses, message
  naming `scripts/download_gender_model.py`. The lifespan also logs a
  warning at boot, matching the liveness one.
- **Loaded but scoring raises at runtime** (non-finite output, unexpected
  shape): the infrastructure layer raises `DependencyUnavailableError` too,
  rather than letting an arbitrary exception escape. An unmapped exception
  would become a 500 with a traceback, which is both wrong — the service,
  not the request, is broken — and a disclosure risk next to this codebase's
  care about error bodies.

The probability is mandatory in the contract, so there is no honest 2xx for
either case. Per the ordering above, neither leaves a write behind. `/v1` is
unaffected throughout: it never consults the gender scorer.

### Tests

- `tests/test_api_faces_v2.py` — both endpoints: happy path returns the
  field in 0–1; every v1 rejection (no face, multiple faces, bad base64,
  spoof; blur with `liveness: true`) still rejects with v1's status;
  `/v2/faces/check` writes nothing; `/v2/faces` stores a retrievable id.
- A test that a scoring failure on `/v2/faces` leaves the store unchanged —
  the orphan-write case, as an assertion.
- A test that a missing scorer yields 503 on `/v2` and leaves `/v1`
  answering 2xx — the anti-goal, as an assertion.
- `tests/test_onnx_gender_unit.py` — softmax orientation (a male-leaning
  logit pair gives > 0.5), output in `[0, 1]`, non-finite and wrong-shape
  outputs raising `DependencyUnavailableError`. These cover the plumbing
  only; preprocessing fidelity is the smoke test's job.
- `tests/test_gender_smoke.py` — the real-weights oracle test described
  above, gated on `RUN_GENDER_SMOKE=1`.
- `tests/contract/openapi_baseline.json` regenerated; the existing
  contract test then proves no v1 signature moved. Review that diff by eye:
  it should add paths and schemas and change nothing else.
- `tests/test_docker_contract.py` extended for the new download script and
  the two `GENDER_MODEL_PATH` entries.
- `FakeGenderScorer` added to `create_app(testing=True)`'s wiring, beside
  `FakeLivenessChecker`, with a settable probability and a settable
  failure mode.

### Docs

`docs/CLIENT_API.md` gains a `/v2` section documenting both endpoints and
`` `is_male_gender_procent` `` in backticks — `tests/test_client_api_doc.py`
enforces that style for liveness fields, and this follows it. It must state
the 0–1 scale, and that the probability is only quality-gated when
`liveness: true`. `README.md` gains the new download command next to the
existing two.

## Left to the builder

- The download URL, and the SHA-256 to pin once a source is chosen.
- Whether `GenderScorer` warrants an `app/domain/ports/__init__.py` export,
  following whatever the neighbors do.
- Whether to call into `Attribute`'s private attributes or copy the
  preprocessing outright — the smoke test makes either safe. Prefer
  whichever keeps `onnx_gender.py` closest in shape to `onnx_liveness.py`.
- Test fixture mechanics for the "model missing" and "scoring fails" cases.
- Which faces the smoke test uses (`tests/synthetic_face.py` may not drive
  a gender model meaningfully; real sample images may be needed, in which
  case keep them out of git and skip when absent).
- `graphify update .` after the code lands.
