"""Match-level bootstrap."""
import numpy as np
import pytest

from football_active_rest.inference import bootstrap_mean_by_match


# TEST: the mean is that of all the values; the CI comes from the variation BETWEEN matches (many equal rests do not narrow it).
def test_bootstrap_mean_by_match():
    values = np.r_[np.zeros(1000), np.ones(1000)]
    game = np.r_[np.zeros(1000), np.ones(1000)]
    mean, low, high = bootstrap_mean_by_match(values, game)
    assert mean == pytest.approx(0.5) and low == 0.0 and high == 1.0
    same = bootstrap_mean_by_match(np.full(30, 2.0), np.repeat([1, 2, 3], 10))
    assert same == (2.0, 2.0, 2.0)
    mean, low, high = bootstrap_mean_by_match([1.0, 3.0], [7, 7])
    assert mean == 2.0 and np.isnan(low) and np.isnan(high)
