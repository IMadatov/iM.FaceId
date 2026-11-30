import numpy as np
import pytest

from app.config import Settings
from app.domain.errors import DependencyUnavailableError
from app.infrastructure.pipeline.onnx_gender import load_gender_scorer, male_probability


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
