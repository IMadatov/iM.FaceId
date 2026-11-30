import numpy as np
import pytest

from app.domain.errors import DependencyUnavailableError
from app.domain.ports.gender import GenderScorer
from app.pipeline.fake_gender import FakeGenderScorer, UnavailableGenderScorer


def test_fake_scorer_is_ready_and_returns_its_probability():
    s = FakeGenderScorer(probability=0.73)
    assert s.ready() is True
    assert s.score_male_bgr(np.zeros((10, 10, 3), np.uint8)) == pytest.approx(0.73)


def test_fake_scorer_force_failure_raises_dependency_unavailable():
    s = FakeGenderScorer(force_failure=True)
    with pytest.raises(DependencyUnavailableError):
        s.score_male_bgr(np.zeros((10, 10, 3), np.uint8))


def test_unavailable_scorer_is_not_ready_and_raises():
    s = UnavailableGenderScorer()
    assert s.ready() is False
    with pytest.raises(DependencyUnavailableError):
        s.score_male_bgr(np.zeros((10, 10, 3), np.uint8))


def test_both_doubles_satisfy_the_port():
    assert isinstance(FakeGenderScorer(), GenderScorer)
    assert isinstance(UnavailableGenderScorer(), GenderScorer)
