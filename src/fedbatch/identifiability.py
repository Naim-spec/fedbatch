"""How much the data can actually say about each parameter.

A good fit does not mean the parameters are known. Two parameters can trade
off against each other so that many different pairs reproduce the same curves.
These functions measure that, before any value is reported as if it were
measured.

The sensitivity of an output to a parameter is taken with respect to
``ln p`` rather than ``p``, so that parameters with different units can be
compared: the entries read as "per cent of output per per cent of parameter".
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .estimate import OUTPUTS
from .model import FITTED, Conditions, Parameters, simulate


def sensitivity_matrix(
    parameters: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    times,
    names=FITTED,
    step: float = 1e-3,
) -> np.ndarray:
    """Relative sensitivities, one column per parameter.

    Central differences on ``ln p``; the rows stack the measured outputs at
    every sampling time, exactly as the residual vector does.
    """
    times = np.asarray(times, dtype=float)
    _, reference = simulate(parameters, conditions, feed, times=times)
    scales = {
        name: max(float(np.max(np.abs(reference[row]))), 1e-9)
        for name, row in OUTPUTS.items()
    }

    columns = []
    for name in names:
        value = getattr(parameters, name)
        high = parameters.with_vector([value * (1 + step)], [name])
        low = parameters.with_vector([value * (1 - step)], [name])
        _, up = simulate(high, conditions, feed, times=times)
        _, down = simulate(low, conditions, feed, times=times)
        derivative = (up - down) / (2 * step)      # d output / d ln p
        columns.append(np.concatenate([
            derivative[row] / scales[name_out] for name_out, row in OUTPUTS.items()
        ]))
    return np.column_stack(columns)


def importance(matrix: np.ndarray, names=FITTED) -> pd.DataFrame:
    """Root mean square sensitivity of each parameter, largest first.

    A parameter near zero leaves almost no trace in the data: no amount of
    fitting will pin it down.
    """
    values = np.sqrt(np.mean(matrix**2, axis=0))
    table = pd.DataFrame({"parameter": list(names), "sensitivity": values})
    return table.sort_values("sensitivity", ascending=False).reset_index(drop=True)


def correlation_matrix(matrix: np.ndarray, names=FITTED) -> pd.DataFrame:
    """Correlations between parameter estimates.

    Taken from the inverse of the Fisher information matrix. A pair close to
    plus or minus one means the data cannot separate the two: a change in one
    can be undone by a change in the other.
    """
    fisher = matrix.T @ matrix
    covariance = np.linalg.pinv(fisher)
    spread = np.sqrt(np.clip(np.diag(covariance), 1e-30, None))
    correlation = covariance / np.outer(spread, spread)
    return pd.DataFrame(np.clip(correlation, -1.0, 1.0),
                        index=list(names), columns=list(names))


def collinearity_index(matrix: np.ndarray) -> float:
    """Collinearity index of a set of parameters (Brun et al., 2001).

    The columns are normalised and the index is one over the smallest singular
    value. Above roughly 10 to 20, the set is usually taken to be
    unidentifiable from that experiment.
    """
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms < 1e-30] = 1e-30
    singular = np.linalg.svd(matrix / norms, compute_uv=False)
    smallest = float(singular[-1])
    return float("inf") if smallest < 1e-12 else 1.0 / smallest


def report(
    parameters: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    times,
    names=FITTED,
) -> dict:
    """Sensitivities, correlations and the collinearity index, in one call."""
    matrix = sensitivity_matrix(parameters, conditions, feed, times, names)
    worst = correlation_matrix(matrix, names)
    pairs = [
        (a, b, float(worst.loc[a, b]))
        for i, a in enumerate(names) for b in list(names)[i + 1:]
    ]
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    return {
        "sensitivity": importance(matrix, names),
        "correlation": worst,
        "collinearity_index": collinearity_index(matrix),
        "worst_pair": pairs[0] if pairs else None,
    }
