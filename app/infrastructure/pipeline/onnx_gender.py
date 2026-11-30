"""InsightFace genderage ONNX scorer: P(male) from a 96x96 BGR crop.

Mirrors upstream ``insightface/model_zoo/attribute.py`` preprocessing
exactly (crop via ``face_align.transform``, then ``cv2.dnn.blobFromImage``
with the mean/std upstream *derives from the graph*), but exposes the raw
softmax probability instead of upstream's ``argmax``-only
``Attribute.get()``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from insightface.utils import face_align

from app.domain.errors import DependencyUnavailableError
from app.infrastructure.pipeline.onnx_liveness import _softmax

logger = logging.getLogger(__name__)

_INPUT_SIZE = 96
_MALE_INDEX = 1


def _derive_input_norm(model_path: str) -> tuple[float, float]:
    """(mean, std) for the blob, derived exactly as upstream ``Attribute`` does.

    This is not a style choice — it is load-bearing. The ``genderage.onnx``
    shipped in InsightFace's ``buffalo_l`` pack is an **mxnet export** whose
    first two graph nodes are ``_minusscalar0`` (Sub) and ``_mulscalar0``
    (Mul): the 127.5/128.0 normalisation is already baked into the graph, so
    upstream feeds it raw 0-255 pixels (mean 0.0, std 1.0). Applying
    127.5/128.0 in the blob as well normalises twice, which does not crash
    and does not look wrong — it just squashes every logit pair toward each
    other, collapsing P(male) into a narrow band near 0.4 and silently
    labelling almost everyone female.

    Other exports have no such nodes and genuinely need 127.5/128.0, so the
    branch is kept rather than hardcoding the buffalo_l answer: callers can
    repoint ``gender_model_path`` / ``GENDER_MODEL_URL`` at either flavour.
    """
    import onnx

    graph = onnx.load(model_path).graph
    find_sub = False
    find_mul = False
    for nid, node in enumerate(graph.node[:8]):
        if node.name.startswith("Sub") or node.name.startswith("_minus"):
            find_sub = True
        if node.name.startswith("Mul") or node.name.startswith("_mul"):
            find_mul = True
        if nid < 3 and node.name == "bn_data":
            find_sub = True
            find_mul = True
    if find_sub and find_mul:
        return 0.0, 1.0
    return 127.5, 128.0


def male_probability(pred: np.ndarray) -> float:
    """P(male) from the model's raw 3-value [female, male, age] output.

    Upstream: ``gender = np.argmax(pred[:2])``, where ``1`` means male.
    Age (index 2) is not used here.
    """
    arr = np.asarray(pred)
    if arr.shape != (3,):
        raise DependencyUnavailableError(
            f"gender model output has unexpected shape {arr.shape}, expected (3,)"
        )
    if not np.all(np.isfinite(arr)):
        raise DependencyUnavailableError(
            f"gender model output is not finite: {arr.tolist()}"
        )
    probs = _softmax(arr[:2])
    return float(probs[_MALE_INDEX])


class OnnxGenderScorer:
    """InsightFace genderage: input (1,3,96,96) BGR → softmax[:2] index 1 = P(male).

    Preprocessing matches upstream ``Attribute.get()``: crop via an affine
    similarity transform centred on the bbox (whole frame when ``bbox`` is
    ``None``), scaled so ``max(w, h) * 1.5`` maps to the 96px input size,
    then ``cv2.dnn.blobFromImage`` BGR→RGB with the mean/std that
    :func:`_derive_input_norm` reads off the graph (0.0/1.0 for the
    mxnet-exported buffalo_l ``genderage.onnx``, 127.5/128.0 otherwise).
    """

    def __init__(
        self,
        model_path: str,
        *,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"gender model not found: {model_path}")
        self._session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )
        input_cfg = self._session.get_inputs()[0]
        input_shape = tuple(input_cfg.shape)
        expected = (1, 3, _INPUT_SIZE, _INPUT_SIZE)
        # Channel and spatial dims must match exactly — a wrong model file has
        # to fail here rather than return plausible numbers forever. The batch
        # dim is only enforced when it is a concrete int: onnxruntime reports a
        # dynamic batch as a symbolic str (e.g. 'batch', 'None'), which a
        # correctly exported genderage.onnx legitimately has, and upstream
        # attribute.py reads only input_shape[2:4] for the same reason.
        batch_ok = not isinstance(input_shape[0], int) or input_shape[0] == 1
        if input_shape[1:] != expected[1:] or not batch_ok:
            raise ValueError(
                f"gender model input shape {input_shape} != expected {expected}"
            )
        self._input_name = input_cfg.name
        self._input_mean, self._input_std = _derive_input_norm(str(path))
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    def _preprocess(
        self, image_bgr: np.ndarray, bbox: np.ndarray | None = None
    ) -> np.ndarray:
        src_h, src_w = image_bgr.shape[:2]
        if bbox is None:
            x1, y1, x2, y2 = 0.0, 0.0, float(src_w), float(src_h)
        else:
            x1, y1, x2, y2 = (
                float(v) for v in np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]
            )
        box_w = x2 - x1
        box_h = y2 - y1
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        scale = _INPUT_SIZE / (max(box_w, box_h) * 1.5)
        aimg, _ = face_align.transform(image_bgr, center, _INPUT_SIZE, scale, 0)
        blob = cv2.dnn.blobFromImage(
            aimg,
            1.0 / self._input_std,
            (_INPUT_SIZE, _INPUT_SIZE),
            (self._input_mean,) * 3,
            swapRB=True,
        )
        return blob

    def score_male_bgr(
        self, image_bgr: np.ndarray, bbox: np.ndarray | None = None
    ) -> float:
        inp = self._preprocess(image_bgr, bbox=bbox)
        outputs = self._session.run(None, {self._input_name: inp})
        pred = np.asarray(outputs[0]).reshape(-1)
        return male_probability(pred)


def load_gender_scorer(model_path: str, *, providers: list[str] | None = None):
    """Return OnnxGenderScorer or UnavailableGenderScorer."""
    from app.infrastructure.pipeline.fake_gender import UnavailableGenderScorer

    try:
        return OnnxGenderScorer(model_path, providers=providers)
    except Exception as exc:
        if not providers or "CUDAExecutionProvider" not in providers:
            return UnavailableGenderScorer()
        logger.warning("CUDA gender init failed (%s); falling back to CPU", exc)
        try:
            return OnnxGenderScorer(
                model_path, providers=["CPUExecutionProvider"]
            )
        except Exception:
            return UnavailableGenderScorer()
