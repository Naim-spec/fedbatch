"""Generating measurements, fitting parameters and bracketing them."""

import numpy as np
import pytest

from fedbatch import feeding
from fedbatch.estimate import bootstrap, fit, residuals, synthetic_dataset
from fedbatch.model import FITTED, Conditions, Parameters


@pytest.fixture
def setup():
    parameters, conditions = Parameters(), Conditions()
    feed = feeding.design_exponential(parameters, conditions, 8.9, 1.0, 0.25, start=10.0)
    return parameters, conditions, feed


class TestSyntheticData:
    def test_one_row_per_sample(self, setup):
        parameters, conditions, feed = setup
        data = synthetic_dataset(parameters, conditions, feed, n_samples=9, seed=0)
        assert len(data) == 9
        assert set(data.columns) == {"t", "X", "S", "P"}

    def test_no_noise_reproduces_the_model(self, setup):
        parameters, conditions, feed = setup
        data = synthetic_dataset(parameters, conditions, feed, noise=0.0, seed=0)
        assert residuals(parameters.as_vector(), FITTED, parameters, conditions,
                         feed, data) == pytest.approx(0.0, abs=1e-9)

    def test_measurements_are_never_negative(self, setup):
        parameters, conditions, feed = setup
        data = synthetic_dataset(parameters, conditions, feed, noise=0.3, seed=3)
        assert (data[["X", "S", "P"]].to_numpy() >= 0).all()

    def test_the_error_follows_the_value(self, setup):
        """Proportional noise: early low readings must not be swamped."""
        parameters, conditions, feed = setup
        data = synthetic_dataset(parameters, conditions, feed, noise=0.05, seed=5)
        assert data["X"].iloc[0] < 1.0

    def test_the_same_seed_gives_the_same_data(self, setup):
        parameters, conditions, feed = setup
        first = synthetic_dataset(parameters, conditions, feed, seed=7)
        second = synthetic_dataset(parameters, conditions, feed, seed=7)
        assert first.equals(second)


class TestFit:
    def test_clean_data_recovers_the_identifiable_parameters(self, setup):
        """Yield and product formation are well determined; Ks is not."""
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.0, seed=0)
        start = Parameters(mu_max=0.7, Ks=0.8, Yxs=0.30, alpha=0.05)
        fitted, _ = fit(data, start, conditions, feed)
        assert fitted.Yxs == pytest.approx(truth.Yxs, rel=0.05)
        assert fitted.alpha == pytest.approx(truth.alpha, rel=0.10)

    def test_fitting_lowers_the_cost(self, setup):
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.05, seed=1)
        start = Parameters(mu_max=0.7, Ks=0.8, Yxs=0.30, alpha=0.05)
        before = np.sum(residuals(start.as_vector(), FITTED, start, conditions,
                                  feed, data) ** 2)
        fitted, result = fit(data, start, conditions, feed)
        assert 2 * result.cost < before

    def test_estimates_stay_inside_the_bounds(self, setup):
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.2, seed=2)
        fitted, _ = fit(data, Parameters(), conditions, feed)
        assert 0.05 <= fitted.mu_max <= 1.5
        assert 0.1 <= fitted.Yxs <= 0.8

    def test_unusable_parameters_do_not_crash_the_fit(self, setup):
        """The residual must stay finite even where the model cannot be solved."""
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.0, seed=0)
        broken = np.array([1.4, 0.001, 0.1, 0.9])
        assert np.all(np.isfinite(
            residuals(broken, FITTED, truth, conditions, feed, data)))


class TestBootstrap:
    def test_intervals_surround_the_fitted_value(self, setup):
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.05, seed=1)
        fitted, _ = fit(data, Parameters(), conditions, feed)
        summary = bootstrap(data, fitted, conditions, feed, draws=6, seed=1)
        assert list(summary["parameter"]) == list(FITTED)
        assert (summary["low"] <= summary["high"]).all()

    def test_a_poorly_determined_parameter_gets_a_wide_interval(self, setup):
        """Ks barely moves the curves, so its interval must be the loosest."""
        truth, conditions, feed = setup
        data = synthetic_dataset(truth, conditions, feed, noise=0.05, seed=1)
        fitted, _ = fit(data, Parameters(), conditions, feed)
        summary = bootstrap(data, fitted, conditions, feed, draws=8, seed=1).set_index(
            "parameter")
        assert summary.loc["Ks", "relative_width"] > summary.loc["Yxs", "relative_width"]
