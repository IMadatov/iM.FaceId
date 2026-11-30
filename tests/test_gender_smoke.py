"""Oracle smoke test: our P(male) must agree with upstream's own answer.

Task 2's unit tests prove the softmax arithmetic and the load-time shape
guard. They cannot prove the crop, the colour order, the normalisation, or
the index orientation, because all four produce plausible numbers when they
are wrong. This test is the only thing that pins them.

Upstream ``insightface.model_zoo.Attribute`` is the oracle: it runs the same
``genderage.onnx``, does its own crop, its own blob, and its own
``argmax(pred[:2])``. Agreement pins preprocessing fidelity *and* index
orientation together, without us needing ground-truth labels of our own.

Two assertions, deliberately:

* **Label agreement** -- the readable one: which side of 0.5 we land on must
  match upstream's own male/female call.
* **Probability agreement** -- the one with teeth. Every face in the sample
  images is gender-unambiguous: upstream scores all of them with a margin of
  at least 0.42 from the 0.5 boundary. A *label* comparison therefore cannot
  resolve a moderate preprocessing error -- shrinking the crop expansion from
  1.5 to 1.0 was measured to leave every label unchanged across all 24 faces,
  while moving the probabilities by up to 7.2e-2. Comparing the probabilities
  numerically catches it on all 24: with the correct preprocessing the worst
  deviation from upstream is 1.4e-5.

Faces come from the real photographs shipped inside the installed insightface
package, so nothing has to be committed to git. ``t1.jpg`` carries several
faces at varying scales, and each image is additionally mirrored and
rescaled, which exercises a range of crop geometries rather than one.
"""

import glob
import os

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_GENDER_SMOKE") != "1",
    reason="set RUN_GENDER_SMOKE=1 with models downloaded",
)

# Honor the same env vars app/config.py and scripts/download_gender_model.py
# honor. Hardcoding these would make the gate reachable from one cwd only: an
# operator who sets MODEL_DIR (as README invites) would download the weights
# successfully and then be told by the skip reason that they are missing. A
# silently-skipped oracle is the worst outcome this test can produce.
MODEL_DIR = os.getenv("MODEL_DIR", "./models")
GENDER_MODEL_PATH = os.getenv(
    "GENDER_MODEL_PATH", f"{MODEL_DIR}/gender/genderage.onnx"
)
# Where FaceAnalysis(name="buffalo_sc", root=MODEL_DIR) expects the detector.
DETECTOR_PACK_DIR = f"{MODEL_DIR}/models/buffalo_sc"

# t1.jpg holds several faces at different scales; Tom_Hanks is a single
# pre-aligned 112x112 crop, a weak signal for the crop constant but a free
# extra sample. The mask_* images are deliberately excluded.
SAMPLE_IMAGE_NAMES = ("t1", "Tom_Hanks_54745")

# Measured on this model across all 24 samples: correct preprocessing
# reproduces upstream to a worst deviation of 1.4e-5, while the subtlest of
# the four preprocessing perturbations this test exists to catch (crop
# 1.5 -> 1.0) moves it to 7.2e-2. 1e-4 sits ~720x below that while keeping
# ~7x headroom over observed float noise.
PROB_TOLERANCE = 1e-4

# The variants below yield 24 faces. Guard against this test silently
# degrading into a near-vacuous check if detection behaviour changes.
MIN_SAMPLES = 12


def _variants(img):
    """The image plus mirrored and rescaled copies, for crop-geometry spread."""
    yield img
    yield cv2.flip(img, 1)
    for factor in (0.75, 1.25):
        yield cv2.resize(
            img, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR
        )


def _detected_faces():
    """[(image_bgr, face)] for every face detected across the sample images."""
    from insightface.app import FaceAnalysis
    from insightface.data import get_image

    app = FaceAnalysis(
        name="buffalo_sc",
        root=MODEL_DIR,
        providers=["CPUExecutionProvider"],
        allowed_modules=["detection"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))

    samples = []
    for name in SAMPLE_IMAGE_NAMES:
        base = get_image(name)  # BGR, as cv2.imread returns
        for img in _variants(base):
            for face in app.get(img):
                samples.append((img, face))
    return samples


def _require_gender_model():
    if not os.path.isfile(GENDER_MODEL_PATH):
        pytest.skip(
            f"{GENDER_MODEL_PATH} missing; run scripts/download_gender_model.py"
        )


def _require_detector_pack():
    """``FaceAnalysis`` auto-fetches buffalo_sc when absent.

    Without this check a fresh machine running the gate gets a surprise
    network download instead of a fast pass or a clear skip.
    """
    if not glob.glob(os.path.join(DETECTOR_PACK_DIR, "*.onnx")):
        pytest.skip(
            f"detector pack {DETECTOR_PACK_DIR} missing; "
            "run scripts/download_models.py"
        )


@pytest.fixture(scope="module")
def samples():
    _require_gender_model()
    _require_detector_pack()
    found = _detected_faces()
    assert len(found) >= MIN_SAMPLES, (
        f"only {len(found)} faces detected across {SAMPLE_IMAGE_NAMES}; "
        f"need >= {MIN_SAMPLES} for this test to mean anything"
    )
    return found


class _Oracle:
    """Upstream ``Attribute``, with its raw prediction observed.

    Upstream's ``get()`` returns only ``(gender, age)``, discarding the raw
    logits we want to compare against. Rather than rebuild upstream's crop
    and blob here -- which would make us the oracle for our own code and
    defeat the entire point -- this wraps its session's ``run`` to record the
    tensor on the way out. Upstream still does 100% of the preprocessing and
    inference; we only observe the result.
    """

    def __init__(self, model_path: str) -> None:
        from insightface.model_zoo.attribute import Attribute

        self._model = Attribute(model_file=model_path)
        self._model.prepare(ctx_id=-1)
        assert self._model.taskname == "genderage"
        self._pred = None
        inner_run = self._model.session.run

        def recording_run(output_names, input_feed, **kwargs):
            outputs = inner_run(output_names, input_feed, **kwargs)
            self._pred = np.asarray(outputs[0][0]).reshape(-1)
            return outputs

        self._model.session.run = recording_run

    @property
    def input_norm(self) -> tuple[float, float]:
        return self._model.input_mean, self._model.input_std

    def evaluate(self, img, face) -> tuple[int, float]:
        """Upstream's own (gender label, P(male)) for this face. 1 means male."""
        # Clear first: if get() ever returns without reaching the wrapped
        # run(), a stale _pred would silently compare our fresh value against
        # the previous face's upstream logits, and the test would pass or fail
        # for reasons unrelated to our code.
        self._pred = None
        gender, _age = self._model.get(img, face)
        assert self._pred is not None, (
            "upstream Attribute.get() returned without invoking the wrapped "
            "session.run; the recorded prediction would be stale"
        )
        logits = self._pred[:2].astype(np.float64)
        exp = np.exp(logits - logits.max())
        return int(gender), float((exp / exp.sum())[1])


@pytest.fixture(scope="module")
def oracle():
    _require_gender_model()
    return _Oracle(GENDER_MODEL_PATH)


@pytest.fixture(scope="module")
def scorer():
    from app.pipeline.onnx_gender import OnnxGenderScorer

    _require_gender_model()
    return OnnxGenderScorer(GENDER_MODEL_PATH)


def test_scorer_loads_real_weights(scorer):
    assert scorer.ready()


def test_input_norm_matches_upstreams_derivation(scorer, oracle):
    # buffalo_l's genderage.onnx is an mxnet export: the 127.5/128.0
    # normalisation is baked into the graph as _minusscalar0/_mulscalar0, so
    # upstream derives (0.0, 1.0) and feeds raw pixels. Hardcoding 127.5/128.0
    # normalises twice -- it does not crash, it just squashes every logit pair
    # together and labels almost everyone female.
    assert (scorer._input_mean, scorer._input_std) == oracle.input_norm


def test_our_probability_agrees_with_upstream_label(scorer, oracle, samples):
    # Upstream is the oracle: it does the same crop and takes argmax(pred[:2]).
    # Agreement pins preprocessing fidelity AND index orientation together,
    # with no ground-truth labels of our own.
    disagreements = []
    for index, (img, face) in enumerate(samples):
        ours = scorer.score_male_bgr(img, bbox=np.asarray(face.bbox))
        theirs, _ = oracle.evaluate(img, face)
        if (ours > 0.5) != (theirs == 1):
            disagreements.append(
                f"face {index}: ours P(male)={ours:.4f} -> "
                f"{'male' if ours > 0.5 else 'female'}, "
                f"upstream -> {'male' if theirs == 1 else 'female'}"
            )
    assert not disagreements, (
        f"{len(disagreements)}/{len(samples)} faces disagree with upstream:\n"
        + "\n".join(disagreements)
    )


def test_our_probability_matches_upstream_numerically(scorer, oracle, samples):
    # The assertion with teeth. Every sample face is gender-unambiguous, so
    # the label check above survives preprocessing errors that visibly move
    # the probability; this one does not.
    worst = []
    for index, (img, face) in enumerate(samples):
        ours = scorer.score_male_bgr(img, bbox=np.asarray(face.bbox))
        _, theirs = oracle.evaluate(img, face)
        delta = abs(ours - theirs)
        if delta > PROB_TOLERANCE:
            worst.append(
                f"face {index}: ours={ours:.6f} upstream={theirs:.6f} "
                f"|delta|={delta:.3e}"
            )
    assert not worst, (
        f"{len(worst)}/{len(samples)} faces exceed tolerance "
        f"{PROB_TOLERANCE:.0e} against upstream:\n" + "\n".join(worst)
    )
