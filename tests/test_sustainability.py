import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sustainability import score


def test_sustainability_score_is_100_for_zero_inputs():
    assert score(0, 0) == 100


def test_sustainability_score_never_falls_below_zero():
    assert score(1000, 10000) == 0


def test_sustainability_score_decreases_as_inputs_increase():
    assert score(20, 100) < score(10, 50)
