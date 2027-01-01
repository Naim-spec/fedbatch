"""Choosing the feed profile."""

import numpy as np
import pytest

from fedbatch import feeding
from fedbatch.model import Conditions, Parameters, simulate
from fedbatch.optimise import compare, optimise

SMALL = {"n_slices": 3, "starts": 1, "max_iterations": 4, "duration": 20.0, "start": 10.0}


@pytest.fixture(scope="module")
def result():
    return optimise(Parameters(), Conditions(), **SMALL)


def test_one_rate_per_slice(result):
    assert result.rates.shape == (SMALL["n_slices"],)


def test_rates_respect_the_pump(result):
    conditions = Conditions()
    assert (result.rates >= 0).all()
    assert (result.rates <= conditions.F_max + 1e-9).all()


def test_it_makes_more_product_than_a_plain_batch(result):
    parameters, conditions = Parameters(), Conditions()
    _, states = simulate(parameters, conditions, feeding.batch(),
                         duration=SMALL["duration"])
    assert result.product > float(states[2, -1] * states[3, -1])


def test_the_reported_product_matches_a_fresh_simulation(result):
    parameters, conditions = Parameters(), Conditions()
    feed = result.feed(SMALL["duration"], SMALL["start"])
    _, states = simulate(parameters, conditions, feed, duration=SMALL["duration"])
    assert result.product == pytest.approx(float(states[2, -1] * states[3, -1]), rel=1e-6)


def test_the_substrate_limit_holds_back_the_feed():
    """A tight limit must lead to a gentler profile than a loose one."""
    parameters, conditions = Parameters(), Conditions()
    strict = optimise(parameters, conditions, max_substrate=0.5, penalty=50.0, **SMALL)
    relaxed = optimise(parameters, conditions, max_substrate=50.0, penalty=50.0, **SMALL)
    assert strict.peak_substrate <= relaxed.peak_substrate + 1e-6


def test_the_batch_phase_is_not_counted_as_overfeeding(result):
    """The broth starts at 20 g/L by design; that must not look like a breach."""
    assert result.peak_substrate < Conditions().S0


def test_comparison_lines_up_the_usual_profiles():
    table, best, profiles = compare(Parameters(), Conditions(), **SMALL)
    assert list(table["profile"]) == ["batch", "constant", "exponential", "optimised"]
    assert set(profiles) == set(table["profile"])
    assert np.isfinite(table["product_g"]).all()
    assert table.set_index("profile").loc["optimised", "product_g"] == \
        pytest.approx(best.product, rel=1e-6)
