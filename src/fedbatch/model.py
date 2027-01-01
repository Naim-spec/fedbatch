"""Dynamic model of a fed-batch fermentation.

Four states — biomass, substrate, product and volume — with Monod growth
inhibited by excess substrate, maintenance consumption and Luedeking-Piret
product formation. The feed rate F(t) is the manipulated variable.

    mu(S)  = mu_max * S / (Ks + S + S^2 / Ki)
    sigma  = mu / Yxs + m * S / (Ks + S)        substrate uptake per gram of cells
    qp     = alpha * mu + beta                  product formation per gram of cells

    dX/dt = mu * X        - (F / V) * X
    dS/dt = -sigma * X    + (F / V) * (Sf - S)
    dP/dt = qp * X        - (F / V) * P
    dV/dt = F

The last term of the first three equations is dilution: feeding adds volume, so
a constant amount of cells, substrate or product is spread more thinly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp

#: Names of the parameters that the estimation routines may fit, in order.
FITTED = ("mu_max", "Ks", "Yxs", "alpha")


@dataclass(frozen=True)
class Parameters:
    """Kinetic and stoichiometric parameters.

    Defaults are representative of a recombinant *E. coli* culture on glucose
    and are meant as a starting point, not as measured values.
    """

    mu_max: float = 0.45      #: maximum specific growth rate, 1/h
    Ks: float = 0.12          #: half-saturation constant, g/L
    Ki: float = 55.0          #: substrate inhibition constant, g/L
    Yxs: float = 0.45         #: biomass yield on substrate, g/g
    m: float = 0.025          #: maintenance coefficient, g substrate /g cells /h
    alpha: float = 0.18       #: growth-associated product formation, g/g
    beta: float = 0.008       #: non-growth-associated product formation, g/g/h

    def as_vector(self, names=FITTED) -> np.ndarray:
        values = asdict(self)
        return np.array([values[name] for name in names], dtype=float)

    def with_vector(self, vector, names=FITTED) -> Parameters:
        """Return a copy where the named parameters take the given values."""
        return replace(self, **dict(zip(names, map(float, vector), strict=True)))


@dataclass(frozen=True)
class Conditions:
    """Operating conditions of one run."""

    X0: float = 0.25          #: initial biomass, g/L
    S0: float = 20.0          #: initial substrate, g/L
    P0: float = 0.0           #: initial product, g/L
    V0: float = 1.0           #: initial volume, L
    Sf: float = 500.0         #: substrate concentration in the feed, g/L
    V_max: float = 2.0        #: working volume of the vessel, L
    F_max: float = 0.20       #: pump capacity, L/h

    def initial_state(self) -> np.ndarray:
        return np.array([self.X0, self.S0, self.P0, self.V0], dtype=float)


def _NO_FEED(t: float) -> float:
    """The feed once the vessel is full."""
    return 0.0


def growth_rate(S, parameters: Parameters) -> np.ndarray:
    """Specific growth rate.

    Substrate is clipped at zero: a solver step can overshoot into small
    negative values, which would otherwise give a negative growth rate.
    """
    S = np.clip(np.asarray(S, dtype=float), 0.0, None)
    return parameters.mu_max * S / (parameters.Ks + S + S**2 / parameters.Ki)


def derivatives(t: float, state, parameters: Parameters, conditions: Conditions,
                feed: Callable[[float], float]) -> list[float]:
    """Right-hand side of the system."""
    X, S, P, V = state
    V = max(V, 1e-9)
    F = min(max(float(feed(t)), 0.0), conditions.F_max)
    if V >= conditions.V_max:
        F = 0.0  # the vessel is full

    mu = float(growth_rate(S, parameters))
    # Maintenance saturates like growth does, so that uptake stops once the
    # substrate runs out instead of driving S negative.
    available = max(S, 0.0) / (parameters.Ks + max(S, 0.0))
    sigma = mu / parameters.Yxs + parameters.m * available
    qp = parameters.alpha * mu + parameters.beta
    dilution = F / V

    return [
        mu * X - dilution * X,
        -sigma * X + dilution * (conditions.Sf - S),
        qp * X - dilution * P,
        F,
    ]


def _integrate(parameters, conditions, feed, t_span, y0, t_eval, rtol, atol, events):
    return solve_ivp(
        derivatives, t_span, y0, args=(parameters, conditions, feed),
        t_eval=t_eval, method="BDF", rtol=rtol, atol=atol,
        max_step=0.25, events=events, dense_output=True,
    )


def simulate(
    parameters: Parameters,
    conditions: Conditions,
    feed: Callable[[float], float],
    duration: float = 24.0,
    times=None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
):
    """Integrate the culture over ``duration`` hours.

    Returns the times and a ``(4, n)`` array of states, in the order
    biomass, substrate, product, volume.

    The run is split at every jump in F(t): the times the profile declares in
    its ``breakpoints``, and the moment the vessel fills, caught by an event.
    Integrating each smooth stretch on its own keeps the answer from depending
    on the solver's tolerance, which it otherwise does.
    """
    if times is None:
        times = np.linspace(0.0, duration, 121)
    times = np.asarray(times, dtype=float)
    end = float(times[-1])

    def vessel_full(t, state, *args):
        return state[3] - conditions.V_max

    vessel_full.terminal = True
    vessel_full.direction = 1

    edges = sorted({0.0, end}.union(
        b for b in getattr(feed, "breakpoints", ()) if 0.0 < b < end
    ))

    collected_t, collected_y = [], []
    if times[0] <= 0.0:
        collected_t.append(times[:1])
        collected_y.append(conditions.initial_state().reshape(4, 1))
    pending = times[times > 0.0]

    state = conditions.initial_state()
    active = feed
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        cursor = left
        while right - cursor > 1e-9:
            wanted = pending[(pending > cursor) & (pending <= right)]
            solution = _integrate(parameters, conditions, active, (cursor, right),
                                  state, wanted, rtol, atol,
                                  events=None if active is _NO_FEED else vessel_full)
            if not solution.success:
                raise RuntimeError(f"integration failed: {solution.message}")
            reached = np.atleast_1d(np.asarray(solution.t, dtype=float))
            if reached.size:
                collected_t.append(reached)
                collected_y.append(np.asarray(solution.y, dtype=float).reshape(4, -1))

            fired = np.atleast_1d(np.asarray(solution.t_events[0])) \
                if solution.t_events else np.empty(0)
            if fired.size and fired[0] < right:
                # The vessel filled: no more feed, here and for the rest of the run.
                filled_at = float(fired[0])
                state = solution.sol(filled_at)
                active = _NO_FEED
                # Do not move the cursor backwards, and never stay put: with the
                # feed off the event cannot fire again, so the leg completes.
                cursor = max(cursor, filled_at)
            else:
                state = solution.sol(right)
                cursor = right

    return np.concatenate(collected_t), np.concatenate(collected_y, axis=1)


def final_product(states: np.ndarray) -> float:
    """Total product at the end of the run, in grams."""
    return float(states[2, -1] * states[3, -1])
