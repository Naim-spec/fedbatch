"""What the measurements can and cannot say about the parameters."""

import numpy as np
import pytest

from fedbatch import feeding
from fedbatch.identifiability import (
    collinearity_index,
    correlation_matrix,
    importance,
    report,
    sensitivity_matrix,
)
from fedbatch.model import FITTED, Conditions, Parameters


@pytest.fixture
def matrix():
    parameters, conditions = Parameters(), Conditions()
    feed = feeding.design_exponential(parameters, conditions, 8.9, 1.0, 0.25, start=10.0)
    return sensitivity_matrix(parameters, conditions, feed, np.linspace(0, 24, 13))


def test_one_column_per_parameter(matrix):
    assert matrix.shape[1] == len(FITTED)


def test_half_saturation_is_nearly_invisible(matrix):
    """In fed-batch the substrate sits near zero, so Ks is never exercised."""
    table = importance(matrix).set_index("parameter")
    assert table.loc["Ks", "sensitivity"] < table.loc["mu_max", "sensitivity"] / 50


def test_growth_rate_matters_most(matrix):
    assert importance(matrix)["parameter"].iloc[0] == "mu_max"


class TestCorrelation:
    def test_it_is_a_proper_correlation_matrix(self, matrix):
        correlation = correlation_matrix(matrix).to_numpy()
        np.testing.assert_allclose(np.diag(correlation), 1.0, atol=1e-8)
        np.testing.assert_allclose(correlation, correlation.T, atol=1e-8)
        assert np.abs(correlation).max() <= 1.0 + 1e-9

    def test_growth_and_half_saturation_are_entangled(self, matrix):
        correlation = correlation_matrix(matrix)
        assert abs(correlation.loc["mu_max", "Ks"]) > 0.7


class TestCollinearity:
    def test_it_is_at_least_one(self, matrix):
        assert collinearity_index(matrix) >= 1.0 - 1e-9

    def test_a_duplicated_column_is_flagged(self):
        """Two parameters with identical effects cannot both be identified."""
        base = np.array([[1.0, 0.5], [0.3, 0.9], [0.7, 0.2]])
        duplicated = np.column_stack([base[:, 0], base[:, 0]])
        assert collinearity_index(duplicated) > 1e6


def test_report_gathers_everything():
    parameters, conditions = Parameters(), Conditions()
    feed = feeding.design_exponential(parameters, conditions, 8.9, 1.0, 0.25, start=10.0)
    outcome = report(parameters, conditions, feed, np.linspace(0, 24, 9))
    assert set(outcome) == {"sensitivity", "correlation", "collinearity_index",
                            "worst_pair"}
    first, second, value = outcome["worst_pair"]
    assert {first, second} <= set(FITTED)
    assert abs(value) <= 1.0
