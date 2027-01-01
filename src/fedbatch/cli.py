"""Command line interface.

Run ``python -m fedbatch.cli --help`` for the list of experiments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import feeding, plots
from .estimate import bootstrap, fit, synthetic_dataset
from .identifiability import report
from .model import FITTED, Conditions, Parameters, simulate
from .optimise import compare


def _save(frame: pd.DataFrame, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(outdir / f"{name}.csv", index=False)
    print(f"wrote {outdir / f'{name}.csv'}")


def _save_figure(figure, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    figure.savefig(outdir / f"{name}.png", dpi=150)
    print(f"wrote {outdir / f'{name}.png'}")


def _reference_feed(parameters, conditions, duration, start, mu_set=0.25):
    """Exponential feed sized on the state the batch phase reaches at ``start``."""
    times = np.linspace(0.0, duration, 241)
    _, states = simulate(parameters, conditions, feeding.batch(), times=times)
    index = int(np.argmin(np.abs(times - start)))
    return feeding.design_exponential(
        parameters, conditions, float(states[0, index]), float(states[3, index]),
        mu_set, start=start,
    )


def run_simulate(args) -> None:
    """Simulate the four feed profiles and tabulate the outcome."""
    parameters, conditions = Parameters(), Conditions()
    feed = _reference_feed(parameters, conditions, args.duration, args.start)
    profiles = {
        "batch": feeding.batch(),
        "constant": feeding.constant(0.02, start=args.start),
        "exponential": feed,
    }
    rows = []
    for name, profile in profiles.items():
        times, states = simulate(parameters, conditions, profile, duration=args.duration)
        during = states[1][times >= args.start]
        rows.append({
            "profile": name,
            "product_g": float(states[2, -1] * states[3, -1]),
            "biomass_g_per_L": float(states[0, -1]),
            "peak_substrate_g_per_L": float(np.max(during)) if during.size else 0.0,
            "final_volume_L": float(states[3, -1]),
        })
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    _save(table, args.outdir, "profiles")
    _save_figure(plots.plot_profiles(parameters, conditions, profiles,
                                     args.duration, args.start), args.outdir, "profiles")


def run_fit(args) -> None:
    """Fit the parameters on a noisy synthetic run, then bracket them."""
    truth, conditions = Parameters(), Conditions()
    feed = _reference_feed(truth, conditions, args.duration, args.start)
    data = synthetic_dataset(truth, conditions, feed, duration=args.duration,
                             noise=args.noise, seed=args.seed)

    start = Parameters(mu_max=0.8, Ks=1.0, Yxs=0.30, alpha=0.05)
    fitted, result = fit(data, start, conditions, feed)
    print(f"converged in {result.nfev} evaluations, cost {result.cost:.4f}")

    summary = bootstrap(data, fitted, conditions, feed, draws=args.draws, seed=args.seed)
    summary.insert(1, "truth", [getattr(truth, name) for name in FITTED])
    summary["recovered"] = (summary["low"] <= summary["truth"]) & (
        summary["truth"] <= summary["high"])
    print(summary.round(4).to_string(index=False))

    _save(data, args.outdir, "measurements")
    _save(summary, args.outdir, "parameters")
    _save_figure(plots.plot_fit(data, fitted, conditions, feed, args.duration),
                 args.outdir, "fit")


def run_identifiability(args) -> None:
    """Say which parameters the data can pin down, and which it cannot."""
    parameters, conditions = Parameters(), Conditions()
    times = np.linspace(0.0, args.duration, 13)
    for label, feed in [
        ("fed-batch", _reference_feed(parameters, conditions, args.duration, args.start)),
        ("batch", feeding.batch()),
    ]:
        outcome = report(parameters, conditions, feed, times)
        first, second, value = outcome["worst_pair"]
        print(f"\n--- {label} ---")
        print(outcome["sensitivity"].round(5).to_string(index=False))
        print(f"collinearity index: {outcome['collinearity_index']:.1f}")
        print(f"most entangled pair: {first} and {second}, correlation {value:+.3f}")
        tag = label.replace("-", "_")
        _save(outcome["sensitivity"], args.outdir, f"sensitivity_{tag}")
        _save(outcome["correlation"].reset_index(names="parameter"),
              args.outdir, f"correlation_{tag}")
        _save_figure(plots.plot_identifiability(outcome), args.outdir,
                     f"identifiability_{tag}")


def run_optimise(args) -> None:
    """Optimise the feed profile and compare it with the usual ones."""
    parameters, conditions = Parameters(), Conditions()
    table, best, profiles = compare(parameters, conditions, duration=args.duration,
                                    start=args.start, n_slices=args.slices,
                                    starts=args.starts, seed=args.seed)
    print(table.round(3).to_string(index=False))
    print(f"\noptimised feed rates (L/h): {np.round(best.rates, 4).tolist()}")
    print(f"peak substrate while feeding: {best.peak_substrate:.2f} g/L "
          f"({best.evaluations} evaluations)")

    gain = table.set_index("profile").loc["optimised", "product_g"] / \
        table.set_index("profile").loc["exponential", "product_g"] - 1
    print(f"gain over the exponential feed: {gain:+.1%}")

    _save(table, args.outdir, "optimisation")
    _save(pd.DataFrame({"slice": range(len(best.rates)), "rate_L_per_h": best.rates}),
          args.outdir, "optimal_feed")
    _save_figure(plots.plot_profiles(parameters, conditions, profiles,
                                     args.duration, args.start),
                 args.outdir, "optimisation")


EXPERIMENTS = {
    "simulate": run_simulate,
    "fit": run_fit,
    "identifiability": run_identifiability,
    "optimise": run_optimise,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fedbatch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    parser.add_argument("--duration", type=float, default=24.0, help="hours")
    parser.add_argument("--start", type=float, default=10.0,
                        help="hour at which feeding begins")
    parser.add_argument("--noise", type=float, default=0.05,
                        help="relative measurement error of the synthetic data")
    parser.add_argument("--draws", type=int, default=30, help="bootstrap draws")
    parser.add_argument("--slices", type=int, default=8,
                        help="time slices of the optimised feed")
    parser.add_argument("--starts", type=int, default=2,
                        help="starting points of the optimiser")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    EXPERIMENTS[args.experiment](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
