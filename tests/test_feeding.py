"""Feed profiles and the breakpoints they declare."""

import numpy as np
import pytest

from fedbatch import feeding
from fedbatch.model import Conditions, Parameters


def test_batch_never_feeds():
    feed = feeding.batch()
    assert all(feed(t) == 0.0 for t in np.linspace(0, 24, 25))
    assert feed.breakpoints == ()


def test_constant_waits_for_its_start():
    feed = feeding.constant(0.05, start=6.0)
    assert feed(5.9) == 0.0
    assert feed(6.0) == 0.05
    assert feed(24.0) == 0.05
    assert feed.breakpoints == (6.0,)


def test_exponential_doubles_on_schedule():
    feed = feeding.exponential(0.01, np.log(2), start=2.0)
    assert feed(1.0) == 0.0
    assert feed(2.0) == pytest.approx(0.01)
    assert feed(3.0) == pytest.approx(0.02)
    assert feed(4.0) == pytest.approx(0.04)


def test_designed_feed_matches_the_substrate_balance():
    """F0 must supply exactly what the cells take up at the chosen rate."""
    parameters, conditions = Parameters(), Conditions()
    X, V, mu_set = 10.0, 1.2, 0.2
    feed = feeding.design_exponential(parameters, conditions, X, V, mu_set, start=5.0)
    expected = (mu_set / parameters.Yxs + parameters.m) * X * V / conditions.Sf
    assert feed(5.0) == pytest.approx(expected)


class TestPiecewise:
    def test_each_slice_gets_its_rate(self):
        feed = feeding.piecewise([0.01, 0.02, 0.03], duration=12.0, start=0.0)
        assert feed(1.0) == 0.01
        assert feed(5.0) == 0.02
        assert feed(9.0) == 0.03

    def test_the_last_slice_covers_the_end(self):
        feed = feeding.piecewise([0.01, 0.02], duration=10.0, start=0.0)
        assert feed(10.0) == 0.02
        assert feed(99.0) == 0.02

    def test_negative_rates_are_clipped(self):
        feed = feeding.piecewise([-0.5, 0.02], duration=10.0, start=0.0)
        assert feed(1.0) == 0.0

    def test_breakpoints_mark_every_edge(self):
        feed = feeding.piecewise([0.01, 0.02, 0.03], duration=12.0, start=3.0)
        assert feed.breakpoints == (3.0, 6.0, 9.0, 12.0)

    def test_empty_rates_are_rejected(self):
        with pytest.raises(ValueError, match="at least one rate"):
            feeding.piecewise([], duration=10.0)

    def test_a_start_after_the_end_is_rejected(self):
        with pytest.raises(ValueError, match="duration"):
            feeding.piecewise([0.01], duration=5.0, start=6.0)


def test_fed_volume_integrates_the_flow():
    feed = feeding.constant(0.05, start=10.0)
    assert feeding.fed_volume(feed, 20.0) == pytest.approx(0.5, rel=1e-2)
