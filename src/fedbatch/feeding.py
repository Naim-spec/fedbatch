"""Feed profiles F(t), in litres per hour.

Each profile carries a ``breakpoints`` attribute listing the times where it
jumps. :func:`fedbatch.model.simulate` integrates between them instead of
letting the solver walk into a step, which is what makes the result
independent of the tolerance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _with_breakpoints(feed: Callable[[float], float], *times: float):
    feed.breakpoints = tuple(sorted({float(t) for t in times if t > 0.0}))
    return feed


def batch() -> Callable[[float], float]:
    """No feed at all: a plain batch culture."""
    return _with_breakpoints(lambda t: 0.0)


def constant(rate: float, start: float = 0.0) -> Callable[[float], float]:
    """A fixed flow, optionally after a batch phase of ``start`` hours."""
    return _with_breakpoints(lambda t: rate if t >= start else 0.0, start)


def exponential(rate0: float, mu_set: float, start: float = 0.0) -> Callable[[float], float]:
    """The textbook profile, ``F = F0 * exp(mu_set * (t - start))``.

    It holds the specific growth rate near ``mu_set`` while the culture grows,
    which is how most industrial fed-batch runs are operated.
    """
    def feed(t: float) -> float:
        if t < start:
            return 0.0
        return rate0 * float(np.exp(mu_set * (t - start)))

    return _with_breakpoints(feed, start)


def design_exponential(parameters, conditions, X: float, V: float,
                       mu_set: float, start: float = 0.0) -> Callable[[float], float]:
    """Exponential feed sized to sustain ``mu_set`` without accumulating substrate.

    From a substrate balance at quasi-steady state, the flow must supply what
    the cells take up::

        F0 = (mu_set / Yxs + m) * X * V / Sf

    ``X`` and ``V`` are the biomass and volume when feeding starts.
    """
    uptake = mu_set / parameters.Yxs + parameters.m
    rate0 = uptake * X * V / conditions.Sf
    return exponential(rate0, mu_set, start=start)


def piecewise(rates, duration: float, start: float = 0.0) -> Callable[[float], float]:
    """A staircase of equal time slices, one flow per slice.

    This is the parameterisation the optimiser works with: a continuous
    profile becomes a handful of numbers, one per slice.
    """
    rates = np.asarray(rates, dtype=float)
    if rates.size == 0:
        raise ValueError("at least one rate is needed")
    if duration <= start:
        raise ValueError("duration must be greater than start")
    width = (duration - start) / rates.size

    def feed(t: float) -> float:
        if t < start:
            return 0.0
        index = int((t - start) // width)
        index = min(max(index, 0), rates.size - 1)
        return float(max(rates[index], 0.0))

    edges = [start + k * width for k in range(rates.size + 1)]
    return _with_breakpoints(feed, *edges)


def fed_volume(feed: Callable[[float], float], duration: float, steps: int = 2000) -> float:
    """Volume added over the run, by trapezoidal integration."""
    times = np.linspace(0.0, duration, steps)
    flows = np.array([feed(float(t)) for t in times])
    return float(np.trapezoid(flows, times))
