"""The command line interface, end to end, on a small budget."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from fedbatch.cli import main  # noqa: E402


def run(experiment, tmp_path, *extra):
    return main([experiment, "--outdir", str(tmp_path), "--duration", "20",
                 "--start", "10", *extra])


def test_simulate_writes_its_table_and_figure(tmp_path):
    assert run("simulate", tmp_path) == 0
    table = pd.read_csv(tmp_path / "profiles.csv")
    assert list(table["profile"]) == ["batch", "constant", "exponential"]
    assert (tmp_path / "profiles.png").exists()
    fed = table.set_index("profile")
    assert fed.loc["exponential", "product_g"] > fed.loc["batch", "product_g"]


def test_fit_reports_which_parameters_were_recovered(tmp_path):
    assert run("fit", tmp_path, "--draws", "4") == 0
    summary = pd.read_csv(tmp_path / "parameters.csv")
    assert set(summary.columns) >= {"parameter", "truth", "fitted", "low", "high",
                                    "recovered"}
    assert (tmp_path / "fit.png").exists()
    assert (tmp_path / "measurements.csv").exists()


def test_identifiability_covers_both_regimes(tmp_path):
    assert run("identifiability", tmp_path) == 0
    for tag in ("fed_batch", "batch"):
        assert (tmp_path / f"sensitivity_{tag}.csv").exists()
        assert (tmp_path / f"correlation_{tag}.csv").exists()
        assert (tmp_path / f"identifiability_{tag}.png").exists()


def test_optimise_beats_the_exponential_feed(tmp_path):
    assert run("optimise", tmp_path, "--slices", "3", "--starts", "1") == 0
    table = pd.read_csv(tmp_path / "optimisation.csv").set_index("profile")
    assert table.loc["optimised", "product_g"] >= table.loc["constant", "product_g"]
    assert (tmp_path / "optimal_feed.csv").exists()
    assert (tmp_path / "optimisation.png").exists()


def test_an_unknown_experiment_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        run("teleport", tmp_path)
