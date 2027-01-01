"""Figures. Every function returns a Matplotlib figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .estimate import OUTPUTS
from .model import simulate

DATA_COLOR, REFERENCE_COLOR, MAIN_COLOR = "#1f1f1e", "#8a8a85", "#2a78d6"
PALETTE = ["#8a8a85", "#2a78d6", "#eb6834", "#1baf7a", "#9b59b6"]
LABELS = [
    ("X", "Biomass [g/L]"),
    ("S", "Substrate [g/L]"),
    ("P", "Product [g/L]"),
]
STYLE = {
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e3", "grid.linewidth": 0.8,
}


def plot_profiles(parameters, conditions, profiles: dict, duration: float = 24.0,
                  start: float = 10.0):
    """Biomass, substrate, product and feed rate, one line per profile."""
    times = np.linspace(0.0, duration, 241)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
        for colour, (name, feed) in zip(PALETTE, profiles.items(), strict=False):
            moments, states = simulate(parameters, conditions, feed, times=times)
            for axis, (key, label) in zip(axes.flat, LABELS, strict=False):
                axis.plot(moments, states[OUTPUTS[key]], "-", color=colour, lw=2, label=name)
                axis.set_ylabel(label)
            # Show what the pump can actually deliver, which is what the model
            # uses, rather than what the profile asks for.
            delivered = np.clip([feed(float(t)) for t in times], 0.0, conditions.F_max)
            delivered[states[3] >= conditions.V_max - 1e-9] = 0.0
            axes[1, 1].plot(times, delivered, "-", color=colour, lw=2, label=name)
        axes[1, 1].set_ylabel("Feed rate [L/h]")
        axes[1, 1].axvline(start, color=DATA_COLOR, ls=":", lw=1)
        for axis in axes[1]:
            axis.set_xlabel("Time [h]")
        axes[0, 0].legend(frameon=False, fontsize=9)
        figure.tight_layout()
    return figure


def plot_fit(data, fitted, conditions, feed, duration: float = 24.0):
    """Measurements against the fitted model."""
    times = np.linspace(0.0, duration, 241)
    with plt.rc_context(STYLE):
        moments, states = simulate(fitted, conditions, feed, times=times)
        figure, axes = plt.subplots(1, 3, figsize=(13, 4))
        for axis, (key, label) in zip(axes, LABELS, strict=True):
            axis.plot(moments, states[OUTPUTS[key]], "-", color=MAIN_COLOR, lw=2,
                      label="fitted model")
            axis.plot(data["t"], data[key], "o", color=DATA_COLOR, mfc="white",
                      ms=7, mew=1.5, label="measurements")
            axis.set_xlabel("Time [h]")
            axis.set_ylabel(label)
        axes[0].legend(frameon=False, fontsize=9)
        figure.tight_layout()
    return figure


def plot_identifiability(report: dict):
    """Sensitivity of each parameter, and how the estimates correlate."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))

        table = report["sensitivity"]
        axes[0].barh(range(len(table)), table["sensitivity"], color=MAIN_COLOR,
                     edgecolor="white", linewidth=1.5)
        axes[0].set_yticks(range(len(table)))
        axes[0].set_yticklabels(table["parameter"])
        axes[0].invert_yaxis()
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Relative sensitivity (log scale)")
        axes[0].set_title("What the data can see")
        axes[0].grid(axis="y", visible=False)

        correlation = report["correlation"]
        image = axes[1].imshow(correlation.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        axes[1].set_xticks(range(len(correlation)))
        axes[1].set_xticklabels(correlation.columns, rotation=45, ha="right")
        axes[1].set_yticks(range(len(correlation)))
        axes[1].set_yticklabels(correlation.index)
        for i in range(len(correlation)):
            for j in range(len(correlation)):
                value = correlation.to_numpy()[i, j]
                axes[1].text(j, i, f"{value:.2f}", ha="center", va="center",
                             fontsize=9, color="white" if abs(value) > 0.6 else "black")
        axes[1].set_title("Correlation between estimates")
        axes[1].grid(visible=False)
        figure.colorbar(image, ax=axes[1], shrink=0.8)
        figure.tight_layout()
    return figure


def plot_optimisation(parameters, conditions, result, reference_feed,
                      duration: float = 24.0, start: float = 10.0):
    """The optimised feed next to the exponential reference."""
    profiles = {"exponential": reference_feed, "optimised": result.feed(duration, start)}
    return plot_profiles(parameters, conditions, profiles, duration, start)
