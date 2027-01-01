# fedbatch — a digital twin of a fed-batch fermentation

Simulate a fed-batch culture, fit its kinetic parameters to measurements, find
out which of them the data can actually pin down, and compute the feed profile
that makes the most product.

The four steps are the working loop of a process development or MSAT team:
a model is only useful once you know which of its numbers you believe.

## The model

Four states — biomass, substrate, product and volume — with Monod growth
inhibited by excess substrate, maintenance consumption and Luedeking-Piret
product formation:

```
mu(S) = mu_max * S / (Ks + S + S^2 / Ki)

dX/dt = mu * X          - (F/V) * X
dS/dt = -sigma * X      + (F/V) * (Sf - S)      sigma = mu / Yxs + m * S/(Ks+S)
dP/dt = qp * X          - (F/V) * P             qp    = alpha * mu + beta
dV/dt = F
```

The feed rate `F(t)` is the manipulated variable, limited by the pump and by
the working volume of the vessel.

## What comes out

### Feeding is worth more than the strain

A 10-hour batch phase, then feeding to 24 hours, in a 2 L vessel:

| Feed profile | Product (g) | Final biomass (g/L) | Peak substrate (g/L) |
|---|---|---|---|
| batch, no feed | 2.75 | 9.0 | 1.8 |
| constant 0.02 L/h | 17.24 | 55.0 | 2.5 |
| exponential at mu = 0.25 /h | 49.74 | 114.2 | 1.8 |
| **optimised, 8 slices** | **54.82** | 114.2 | 2.1 |

The optimised profile beats the textbook exponential feed by **10.2 %**. It
front-loads the feed so the vessel is full by hour 20 instead of 23, which
leaves the culture more time at maximum biomass.

![feed profiles](docs/figures/optimisation.png)

### A good fit is not a measured parameter

Fitting four parameters to a run sampled 13 times with 5 % measurement error:

| Parameter | True | Fitted | 95 % interval | Recovered |
|---|---|---|---|---|
| Yxs | 0.450 | 0.445 | 0.434 – 0.454 | yes |
| alpha | 0.180 | 0.177 | 0.171 – 0.184 | yes |
| mu_max | 0.450 | 0.504 | 0.488 – 0.522 | no |
| Ks | 0.120 | 1.012 | 0.328 – 1.437 | no |

The curves go through the points, yet half the parameters are wrong — and
`mu_max` is wrong with a *narrow* interval, which is the dangerous case.

![fit](docs/figures/fit.png)

### The sensitivity analysis says so in advance

| Parameter | Relative sensitivity |
|---|---|
| mu_max | 0.648 |
| Yxs | 0.389 |
| alpha | 0.207 |
| Ks | **0.0057** |

`Ks` moves the outputs a hundred times less than `mu_max`: a fed-batch holds
the substrate near zero, so the bend of the Monod curve is never visited. And
`mu_max` correlates with `Ks` at +0.81, which is what biases it.

Run the same analysis on a plain batch and the collinearity index rises from
2.8 to 13.6, with a correlation of +0.99 — worse, not better, because nothing
holds the two apart.

![identifiability](docs/figures/identifiability_fed_batch.png)

**So:** report `Yxs` and `alpha`; quote `mu_max` with its correlation; do not
quote `Ks` from this experiment at all. Pinning it down needs a run that sits
at low but varying substrate, such as a chemostat or a slow ramp.

## Install and run

```bash
git clone https://github.com/Naim-spec/fedbatch.git
cd fedbatch
pip install -e ".[dev]"
pytest                       # 59 tests, about 80 s
```

```bash
fedbatch simulate            # compare the usual feed profiles
fedbatch fit                 # fit parameters, bootstrap their intervals
fedbatch identifiability     # sensitivities, correlations, collinearity
fedbatch optimise            # optimise the feed (a few minutes)
```

Results land in `results/`. Add `--help` for the options.

As a library:

```python
from fedbatch import Parameters, Conditions, feeding, simulate

parameters, conditions = Parameters(), Conditions()
feed = feeding.design_exponential(parameters, conditions, X=8.9, V=1.0,
                                  mu_set=0.25, start=10.0)
times, states = simulate(parameters, conditions, feed, duration=24.0)
```

## Layout

```
src/fedbatch/
  model.py            the four balances and their integration
  feeding.py          batch, constant, exponential and staircase profiles
  estimate.py         synthetic measurements, least squares, bootstrap
  identifiability.py  sensitivities, correlations, collinearity index
  optimise.py         feed profile optimisation
  plots.py            figures
  cli.py              the four experiments
tests/                59 tests, no data files needed
```

## Two engineering notes

**The integration is split at every jump in F(t).** Feeding starts abruptly
and stops when the vessel fills. Left to walk into those steps, the solver gave
answers that changed with the tolerance, and one case ran for 84 seconds
instead of 30 milliseconds. The run is now integrated between the breakpoints
each profile declares, with an event catching the moment the vessel fills, and
the result is stable from `rtol=1e-9` to `rtol=1e-5`. A test pins this down.

**The substrate limit applies only while feeding.** The broth starts at 20 g/L
by design. An earlier version took the peak over the whole run, so the penalty
was the same for every profile and constrained nothing.

## Limitations

The measurements are synthetic, generated by the same model that is then
fitted, so this shows identifiability rather than whether the model is right
for a real organism. Growth, uptake and product formation are lumped into
seven constants: no oxygen balance, no temperature or pH, no acetate overflow,
no plasmid loss. The optimiser is local, run from two starting points, so the
profile it returns is good rather than proven optimal — the flat late slices in
the figure make no difference once the vessel is full.

## Licence

MIT, see `LICENSE`.
