import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from app.config import Settings
from app.domain.errors import DependencyUnavailableError
from app.infrastructure.pipeline.onnx_gender import (
    OnnxGenderScorer,
    _derive_input_norm,
    load_gender_scorer,
    male_probability,
)


def _write_dummy_onnx(path, input_shape):
    """A minimal real ONNX model with the given input shape.

    Built so the shape guard is tested against onnxruntime's actual
    reporting: a symbolic dim comes back as a ``str``, an int dim as an
    ``int``. ``input_shape`` entries may be ints or strings.
    """
    inp = helper.make_tensor_value_info("data", TensorProto.FLOAT, list(input_shape))
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, list(input_shape))
    node = helper.make_node("Identity", ["data"], ["out"])
    graph = helper.make_graph([node], "g", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8  # this onnxruntime build caps IR at 13
    onnx.save(model, str(path))
    return str(path)


def _write_named_nodes_onnx(path, node_names):
    """A minimal ONNX model whose graph nodes carry the given names.

    ``_derive_input_norm`` decides the blob's mean/std purely from the names
    of the first eight graph nodes, exactly as upstream ``Attribute.__init__``
    does, so a chain of named ``Identity`` nodes is enough to pin every branch
    without any real weights.
    """
    inp = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 3, 96, 96])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 96, 96])
    nodes = []
    prev = "data"
    for i, name in enumerate(node_names):
        nxt = "out" if i == len(node_names) - 1 else f"t{i}"
        nodes.append(helper.make_node("Identity", [prev], [nxt], name=name))
        prev = nxt
    graph = helper.make_graph(nodes, "g", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return str(path)


# The mean/std pair is load-bearing and has exactly one correct value per
# export flavour. buffalo_l's genderage.onnx bakes the 127.5/128.0
# normalisation into the graph, so it must be fed raw pixels; applying
# 127.5/128.0 as well normalises twice, which never raises and never looks
# wrong -- it just collapses P(male) into a narrow band near 0.4 and labels
# almost everyone female. These cases exist so that branch cannot be
# "simplified away" with a green build.
@pytest.mark.parametrize(
    "node_names,expected",
    [
        # mxnet export, as in buffalo_l: feed raw 0-255 pixels.
        (["_minusscalar0", "_mulscalar0", "conv_1_conv2d"], (0.0, 1.0)),
        # The same intent spelled with ONNX-style op names.
        (["Sub_0", "Mul_0", "Conv_0"], (0.0, 1.0)),
        # bn_data in the first three nodes implies both, per upstream.
        (["bn_data", "conv_1_conv2d"], (0.0, 1.0)),
        # No baked-in normalisation: the blob has to do it.
        (["conv_1_conv2d", "conv_1_batchnorm", "conv_1_relu"], (127.5, 128.0)),
        # Sub without Mul is not enough -- upstream requires both.
        (["_minusscalar0", "conv_1_conv2d"], (127.5, 128.0)),
        # bn_data at index >= 3 does not count, per upstream's nid < 3.
        (["conv_a", "conv_b", "conv_c", "bn_data"], (127.5, 128.0)),
        # Only the first eight nodes are inspected.
        ([f"conv_{i}" for i in range(8)] + ["_minusscalar0", "_mulscalar0"],
         (127.5, 128.0)),
    ],
)
def test_derive_input_norm_branches(tmp_path, node_names, expected):
    path = _write_named_nodes_onnx(tmp_path / "graph.onnx", node_names)
    assert _derive_input_norm(path) == expected


def test_softmax_index_one_is_male():
    # Upstream insightface: gender = argmax(pred[:2]), 1 == male.
    assert male_probability(np.array([0.0, 4.0, 25.0], np.float32)) > 0.9
    assert male_probability(np.array([4.0, 0.0, 25.0], np.float32)) < 0.1


def test_equal_logits_give_one_half():
    assert male_probability(np.array([1.0, 1.0, 30.0], np.float32)) == pytest.approx(0.5)


def test_saturated_logits_stay_in_range():
    # A confident answer must not be clamped away or rejected.
    p = male_probability(np.array([-400.0, 400.0, 20.0], np.float32))
    assert 0.0 <= p <= 1.0
    assert p > 0.99


def test_non_finite_output_raises_dependency_unavailable():
    with pytest.raises(DependencyUnavailableError):
        male_probability(np.array([np.nan, 1.0, 20.0], np.float32))


def test_wrong_shape_output_raises_dependency_unavailable():
    with pytest.raises(DependencyUnavailableError):
        male_probability(np.array([1.0], np.float32))


def test_load_gender_scorer_returns_unavailable_when_file_missing(tmp_path):
    scorer = load_gender_scorer(str(tmp_path / "nope.onnx"))
    assert scorer.ready() is False


def test_default_gender_model_path():
    assert Settings().gender_model_path == "./models/gender/genderage.onnx"


@pytest.mark.parametrize("batch", ["batch", "None", "?"])
def test_symbolic_batch_dim_loads(tmp_path, batch):
    # onnxruntime reports a dynamic batch dim as a str, not an int. Two of the
    # three .onnx models already in this repo do exactly that, and upstream
    # attribute.py only ever reads input_shape[2:4]. Rejecting it would make a
    # correctly exported genderage.onnx permanently unavailable.
    path = _write_dummy_onnx(tmp_path / "dyn.onnx", (batch, 3, 96, 96))
    scorer = OnnxGenderScorer(path)
    assert scorer.ready() is True


def test_integer_batch_dim_of_one_loads(tmp_path):
    path = _write_dummy_onnx(tmp_path / "fixed.onnx", (1, 3, 96, 96))
    scorer = OnnxGenderScorer(path)
    assert scorer.ready() is True


def test_wrong_spatial_size_raises_value_error_naming_the_shape(tmp_path):
    path = _write_dummy_onnx(tmp_path / "big.onnx", (1, 3, 112, 112))
    with pytest.raises(ValueError) as excinfo:
        OnnxGenderScorer(path)
    assert "112" in str(excinfo.value)


def test_wrong_channel_count_raises_value_error(tmp_path):
    path = _write_dummy_onnx(tmp_path / "gray.onnx", (1, 1, 96, 96))
    with pytest.raises(ValueError):
        OnnxGenderScorer(path)


def test_integer_batch_dim_other_than_one_is_rejected(tmp_path):
    # A real fixed-batch-4 export is the wrong file for a per-face scorer.
    path = _write_dummy_onnx(tmp_path / "batch4.onnx", (4, 3, 96, 96))
    with pytest.raises(ValueError):
        OnnxGenderScorer(path)


def test_load_gender_scorer_returns_unavailable_on_wrong_shape(tmp_path):
    # The guard must degrade through the loader, not escape as a ValueError.
    path = _write_dummy_onnx(tmp_path / "wrong.onnx", (1, 3, 112, 112))
    assert load_gender_scorer(path).ready() is False
