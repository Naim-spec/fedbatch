"""The dynamics themselves: conservation, bounds and solver independence."""

import numpy as np
import pytest

from fedbatch import feeding
from fedbatch.model import Conditions, Parameters, growth_rate, simulate


@pytest.fixture
def setup():
    return Parameters(), Conditions()


class TestGrowthRate:
    def test_no_substrate_means_no_growth(self, setup):
        parameters, _ = setup
        assert growth_rate(0.0, parameters) == 0.0

    def test_negative_substrate_is_treated_as_none(self, setup):
        """A solver step can overshoot below zero; that must not reverse growth."""
        parameters, _ = setup
        assert growth_rate(-1e-9, parameters) == 0.0

    def test_growth_never_exceeds_the_maximum(self, setup):
        parameters, _ = setup
        rates = growth_rate(np.linspace(0, 200, 400), parameters)
        assert rates.max() < parameters.mu_max

    def test_excess_substrate_inhibits(self, setup):
        """Above the optimum, more substrate slows the culture down."""
        parameters, _ = setup
        rates = growth_rate(np.linspace(0.01, 300, 600), parameters)
        assert rates.argmax() not in (0, len(rates) - 1)
        assert rates[-1] < rates.max() / 2


class TestBatch:
    def test_cells_grow_and_substrate_falls(self, setup):
        parameters, conditions = setup
        _, states = simulate(parameters, conditions, feeding.batch(), duration=24)
        assert states[0, -1] > 10 * conditions.X0
        assert states[1, -1] < conditions.S0

    def test_substrate_never_goes_negative(self, setup):
        """Maintenance must stop when the substrate runs out."""
        parameters, conditions = setup
        _, states = simulate(parameters, conditions, feeding.batch(), duration=48)
        assert states[1].min() > -1e-6

    def test_volume_is_unchanged_without_feed(self, setup):
        parameters, conditions = setup
        _, states = simulate(parameters, conditions, feeding.batch(), duration=24)
        assert states[3] == pytest.approx(conditions.V0)

    def test_yield_is_respected(self, setup):
        """Cells made cannot exceed the yield on the substrate consumed."""
        parameters, conditions = setup
        _, states = simulate(parameters, conditions, feeding.batch(), duration=24)
        grown = states[0, -1] - conditions.X0
        eaten = conditions.S0 - states[1, -1]
        assert grown <= eaten * parameters.Yxs + 1e-6


class TestFeeding:
    def test_volume_follows_the_feed(self, setup):
        parameters, conditions = setup
        feed = feeding.constant(0.02, start=10.0)
        times, states = simulate(parameters, conditions, feed, duration=20)
        expected = conditions.V0 + feeding.fed_volume(feed, float(times[-1]))
        assert states[3, -1] == pytest.approx(expected, rel=1e-3)

    def test_the_vessel_never_overflows(self, setup):
        parameters, conditions = setup
        feed = feeding.constant(conditions.F_max, start=0.0)
        _, states = simulate(parameters, conditions, feed, duration=48)
        assert states[3].max() <= conditions.V_max + 1e-6

    def test_feeding_beats_batch(self, setup):
        parameters, conditions = setup
        _, without = simulate(parameters, conditions, feeding.batch(), duration=24)
        _, with_feed = simulate(parameters, conditions,
                                feeding.constant(0.02, start=10.0), duration=24)
        assert with_feed[0, -1] > without[0, -1]

    def test_the_pump_capacity_is_respected(self, setup):
        """Asking for more than the pump can do must not add more volume."""
        parameters, conditions = setup
        huge = feeding.constant(10 * conditions.F_max, start=0.0)
        capped = feeding.constant(conditions.F_max, start=0.0)
        _, fast = simulate(parameters, conditions, huge, duration=3)
        _, limit = simulate(parameters, conditions, capped, duration=3)
        assert fast[3, -1] == pytest.approx(limit[3, -1], rel=1e-6)


class TestNumerics:
    @pytest.mark.parametrize("mu_set", [0.15, 0.25, 0.35])
    def test_the_answer_does_not_depend_on_the_tolerance(self, setup, mu_set):
        """The reason the run is split at every jump in the feed."""
        parameters, conditions = setup
        feed = feeding.design_exponential(parameters, conditions, 8.9, 1.0,
                                          mu_set, start=10.0)
        tight = simulate(parameters, conditions, feed, duration=24, rtol=1e-9, atol=1e-11)[1]
        loose = simulate(parameters, conditions, feed, duration=24, rtol=1e-5, atol=1e-7)[1]
        assert tight[2, -1] == pytest.approx(loose[2, -1], rel=2e-3)

    def test_requested_times_come_back(self, setup):
        parameters, conditions = setup
        wanted = np.array([0.0, 3.0, 7.5, 12.0, 24.0])
        times, states = simulate(parameters, conditions,
                                 feeding.constant(0.02, start=10.0), times=wanted)
        np.testing.assert_allclose(times, wanted, atol=1e-9)
        assert states.shape == (4, len(wanted))

    def test_many_slices_still_integrate(self, setup):
        """A staircase feed adds one breakpoint per slice."""
        parameters, conditions = setup
        feed = feeding.piecewise(np.full(12, 0.03), 24.0, start=6.0)
        _, states = simulate(parameters, conditions, feed, duration=24)
        assert np.isfinite(states).all()
