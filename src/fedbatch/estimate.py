"""Fitting the kinetic parameters to measurements, with confidence intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .model import FITTED, Conditions, Parameters, simulate

#: Measured variables and their row in the state vector.
OUTPUTS = {"X": 0, "S": 1, "P": 2}

#: Bounds used when fitting, in the order of :data:`~fedbatch.model.FITTED`.
BOUNDS = {
    "mu_max": (0.05, 1.5),
    "Ks": (0.001, 5.0),
    "Yxs": (0.1, 0.8),
    "alpha": (0.0, 1.0),
    "Ki": (5.0, 500.0),
    "m": (0.0, 0.2),
    "beta": (0.0, 0.1),
}


def synthetic_dataset(
    parameters: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    duration: float = 24.0,
    n_samples: int = 13,
    noise: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate a run and add proportional noise, as a sampling campaign would.

    ``noise`` is the relative standard deviation, so 0.05 is a 5 % error, which
    is a fair order of magnitude for offline biomass and substrate assays.
    """
    times = np.linspace(0.0, duration, n_samples)
    times, states = simulate(parameters, conditions, feed, times=times)
    rng = np.random.default_rng(seed)

    data = pd.DataFrame({"t": times})
    for name, row in OUTPUTS.items():
        clean = states[row]
        # Proportional error, as assays have: the spread follows the value
        # rather than the largest value of the run.
        floor = 0.01 * max(float(np.max(np.abs(clean))), 1e-9)
        spread = noise * np.maximum(np.abs(clean), floor)
        data[name] = np.clip(clean + rng.normal(0.0, spread), 0.0, None)
    return data


def _scales(data: pd.DataFrame) -> dict[str, float]:
    """One scale per variable, so that g/L of biomass and of substrate weigh alike."""
    return {
        name: max(float(np.max(np.abs(data[name].to_numpy()))), 1e-9)
        for name in OUTPUTS if name in data
    }


def residuals(
    vector,
    names,
    parameters: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    data: pd.DataFrame,
) -> np.ndarray:
    """Scaled differences between measurements and simulation, stacked."""
    trial = parameters.with_vector(vector, names)
    try:
        _, states = simulate(trial, conditions, feed, times=data["t"].to_numpy())
    except RuntimeError:
        # An unusable parameter set: push the optimiser away rather than crash.
        return np.full(len(data) * len(_scales(data)), 1e3)

    scales = _scales(data)
    stacked = [
        (data[name].to_numpy() - states[row]) / scales[name]
        for name, row in OUTPUTS.items() if name in data
    ]
    return np.concatenate(stacked)


def fit(
    data: pd.DataFrame,
    start: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    names=FITTED,
):
    """Least-squares fit of the named parameters.

    Returns the fitted :class:`Parameters` and the raw SciPy result.
    """
    lower = [BOUNDS[name][0] for name in names]
    upper = [BOUNDS[name][1] for name in names]
    guess = np.clip(start.as_vector(names), lower, upper)

    result = least_squares(
        residuals, guess, bounds=(lower, upper),
        args=(names, start, conditions, feed, data),
        x_scale="jac", max_nfev=120,
    )
    return start.with_vector(result.x, names), result


def bootstrap(
    data: pd.DataFrame,
    fitted: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    names=FITTED,
    draws: int = 40,
    seed: int = 0,
) -> pd.DataFrame:
    """Confidence intervals by resampling the residuals.

    The fitted model is treated as the truth, its residuals are drawn again
    with replacement and added back, and the fit is repeated. The spread of the
    refits is the uncertainty. It makes no assumption that the errors are
    normal, which matters here because the model is non-linear.
    """
    _, states = simulate(fitted, conditions, feed, times=data["t"].to_numpy())
    rng = np.random.default_rng(seed)
    columns = [name for name in OUTPUTS if name in data]
    leftovers = {name: data[name].to_numpy() - states[OUTPUTS[name]] for name in columns}

    draws_done = []
    for _ in range(draws):
        resampled = data.copy()
        for name in columns:
            drawn = rng.choice(leftovers[name], size=len(data), replace=True)
            resampled[name] = np.clip(states[OUTPUTS[name]] + drawn, 0.0, None)
        try:
            refitted, _ = fit(resampled, fitted, conditions, feed, names)
        except (RuntimeError, ValueError):
            continue
        draws_done.append(refitted.as_vector(names))

    if not draws_done:
        raise RuntimeError("every bootstrap draw failed to converge")

    table = pd.DataFrame(draws_done, columns=list(names))
    summary = pd.DataFrame({
        "parameter": list(names),
        "fitted": fitted.as_vector(names),
        "low": table.quantile(0.025).to_numpy(),
        "high": table.quantile(0.975).to_numpy(),
    })
    summary["relative_width"] = (
        (summary["high"] - summary["low"]) / summary["fitted"].abs()
    )
    return summary
