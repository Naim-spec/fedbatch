"""Finding a feed profile that maximises the product at the end of the run."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import feeding
from .model import Conditions, Parameters, simulate


@dataclass(frozen=True)
class Result:
    """Outcome of one optimisation."""

    rates: np.ndarray          #: flow of each time slice, L/h
    product: float             #: product at the end of the run, g
    peak_substrate: float      #: highest substrate concentration reached, g/L
    final_volume: float        #: volume at the end, L
    evaluations: int

    def feed(self, duration: float, start: float):
        """The profile itself, ready to pass to :func:`~fedbatch.model.simulate`."""
        return feeding.piecewise(self.rates, duration, start=start)


def _outcome(rates, parameters, conditions, duration, start, times):
    """Product, peak substrate while feeding, and final volume.

    The peak ignores the batch phase: the broth starts rich in substrate by
    design, and penalising that would make the limit meaningless.
    """
    feed = feeding.piecewise(rates, duration, start=start)
    moments, states = simulate(parameters, conditions, feed, times=times)
    product = float(states[2, -1] * states[3, -1])
    while_feeding = states[1][moments >= start]
    peak = float(np.max(while_feeding)) if while_feeding.size else 0.0
    return product, peak, float(states[3, -1])


def optimise(
    parameters: Parameters,
    conditions: Conditions,
    duration: float = 24.0,
    start: float = 10.0,
    n_slices: int = 8,
    max_substrate: float = 2.0,
    penalty: float = 5.0,
    starts: int = 2,
    max_iterations: int = 40,
    seed: int = 0,
) -> Result:
    """Maximise the product by choosing the flow of each time slice.

    The feed is held constant within a slice, which turns a continuous profile
    into ``n_slices`` numbers. Substrate is kept under ``max_substrate`` by a
    quadratic penalty rather than a hard constraint: overfeeding a culture
    sends carbon to acetate instead of product, so the limit is a soft
    operating preference, not a law.

    Several starting points are tried because the objective is not convex.
    """
    times = np.linspace(0.0, duration, 121)
    bounds = [(0.0, conditions.F_max)] * n_slices

    def objective(rates) -> float:
        product, peak, _ = _outcome(rates, parameters, conditions, duration, start, times)
        excess = max(0.0, peak - max_substrate)
        return -product + penalty * excess**2

    # First guess: the exponential profile that feeds the cells what they use.
    _, batch_states = simulate(parameters, conditions, feeding.batch(), times=times)
    index = int(np.argmin(np.abs(times - start)))
    reference = feeding.design_exponential(
        parameters, conditions, float(batch_states[0, index]),
        float(batch_states[3, index]), 0.25, start=start,
    )
    width = (duration - start) / n_slices
    guess = np.clip(
        [reference(start + (k + 0.5) * width) for k in range(n_slices)],
        0.0, conditions.F_max,
    )

    rng = np.random.default_rng(seed)
    candidates = [guess]
    for _ in range(max(starts - 1, 0)):
        candidates.append(rng.uniform(0.0, conditions.F_max, size=n_slices))

    best, evaluations = None, 0
    for candidate in candidates:
        outcome = minimize(objective, candidate, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": max_iterations, "eps": 1e-4})
        evaluations += int(outcome.nfev)
        if best is None or outcome.fun < best.fun:
            best = outcome

    rates = np.clip(best.x, 0.0, conditions.F_max)
    product, peak, volume = _outcome(rates, parameters, conditions, duration, start, times)
    return Result(rates=rates, product=product, peak_substrate=peak,
                  final_volume=volume, evaluations=evaluations)


def compare(
    parameters: Parameters,
    conditions: Conditions,
    duration: float = 24.0,
    start: float = 10.0,
    **kwargs,
):
    """Batch, constant, exponential and optimised feed, side by side."""
    import pandas as pd

    times = np.linspace(0.0, duration, 121)
    _, batch_states = simulate(parameters, conditions, feeding.batch(), times=times)
    index = int(np.argmin(np.abs(times - start)))
    X_at_start = float(batch_states[0, index])
    V_at_start = float(batch_states[3, index])

    best = optimise(parameters, conditions, duration, start, **kwargs)
    profiles = {
        "batch": feeding.batch(),
        "constant": feeding.constant(0.02, start=start),
        "exponential": feeding.design_exponential(
            parameters, conditions, X_at_start, V_at_start, 0.25, start=start),
        "optimised": best.feed(duration, start),
    }

    rows = []
    for name, feed in profiles.items():
        _, states = simulate(parameters, conditions, feed, times=times)
        moments = times
        while_feeding = states[1][moments >= start]
        rows.append({
            "profile": name,
            "product_g": float(states[2, -1] * states[3, -1]),
            "biomass_g_per_L": float(states[0, -1]),
            "peak_substrate_g_per_L": float(np.max(while_feeding)) if while_feeding.size else 0.0,
            "final_volume_L": float(states[3, -1]),
        })
    return pd.DataFrame(rows), best, profiles
