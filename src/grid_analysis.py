"""
Analysis of stored landscape grids: LSC with bootstrap intervals, compression of the
feasible fraction and of the constraint violation, flattening fits, argmin tests and
pooled solution quality. No jobs are run; everything comes from the shot counts in
results/grids_<label>.npz.

LSC = 1 - span(L_condition) / span(L_ideal), where span is max - min over the grid.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from qaoa_common import Scorer, get_instance
from qaoa_common.metrics import distribution

CONDITIONS = {"ideal": "grid_ideal_sim", "noisy": "grid_noisy_sim", "hardware": "grid_hardware"}


@dataclass
class ConditionGrid:
    """Counts of one condition, one entry per grid point (row-major: gamma, then beta)."""
    shots: int
    points: list            # (bitstring indices, counts) per grid point
    energy: np.ndarray      # mean energy of all shots
    energy_se: np.ndarray   # its standard error from shot noise
    feasible: np.ndarray    # fraction of feasible shots
    violation: np.ndarray   # mean of (sum_i x_i - k)^2
    e_feas: np.ndarray      # mean energy of feasible shots
    e_infeas: np.ndarray    # mean energy of infeasible shots


@dataclass
class Grid:
    label: str
    summary: dict
    scorer: Scorer
    violation_table: np.ndarray   # (sum_i x_i - k)^2 for every bitstring
    params: np.ndarray            # (gamma, beta) per grid point
    shape: tuple
    conditions: dict

    @property
    def centre(self) -> int:
        return len(self.params) // 2


def span(values) -> float:
    return float(np.ptp(values))


def compression(condition, ideal) -> float:
    """1 - range(condition) / range(ideal); LSC when the values are mean energies."""
    return 1 - span(condition) / span(ideal)


def violation_table(n: int, k: int) -> np.ndarray:
    idx = np.arange(2 ** n)
    weight = sum(((idx >> i) & 1) for i in range(n))
    return (weight - k).astype(float) ** 2


def condition_grid(counts, scorer: Scorer, violation: np.ndarray) -> ConditionGrid:
    """Per-point statistics from a list of counts dicts."""
    points, rows, totals = [], [], set()
    for c in counts:
        idx, w, _ = distribution(c, scorer.n, shots=True)
        total, e, ok = w.sum(), scorer.energies[idx], scorer.feasible_mask[idx]
        mean, nf = w @ e / total, w[ok].sum()
        se = np.sqrt(max(w @ e ** 2 / total - mean ** 2, 0) / total)
        ef = w[ok] @ e[ok] / nf if nf else np.nan
        ei = w[~ok] @ e[~ok] / (total - nf) if nf < total else np.nan
        points.append((idx, w))
        totals.add(int(total))
        rows.append((mean, se, nf / total, w @ violation[idx] / total, ef, ei))
    if len(totals) != 1:
        raise ValueError(f"grid points have different shot counts: {sorted(totals)}")
    return ConditionGrid(totals.pop(), points, *np.array(rows).T)


def load_grid(results: Path, label: str) -> Grid:
    """Load grids_<label>.npz with its summary, and check the stored mean energies
    against the ones recomputed from the counts.

    The counts are pickled dicts, so only open files from a source you trust."""
    results = Path(results)
    summary = json.loads((results / f"summary_{label}.json").read_text())
    inst = get_instance(summary["instance"])
    scorer = Scorer.from_Q(inst.legacy_Q, summary["k"])
    table = violation_table(scorer.n, scorer.k)
    conditions = {}
    with np.load(results / f"grids_{label}.npz", allow_pickle=True) as d:
        for name, key in CONDITIONS.items():
            g = condition_grid(d[f"counts_{name}"], scorer, table)
            stored = np.asarray(d[key], float)
            if not np.allclose(g.energy, stored.ravel(), rtol=0, atol=1e-6):
                raise ValueError(f"{label}, {name}: stored energies do not match the counts")
            conditions[name] = g
        params = np.asarray(d["param_index"], float)
    return Grid(label, summary, scorer, table, params, stored.shape, conditions)


def bootstrap(grid: Grid, resamples: int = 1000, seed: int = 0) -> dict:
    """Resampled mean energies per condition, shape (grid points, resamples).

    Every point's counts are resampled from their own multinomial, in all three
    conditions, so the spread is shot noise only, not device drift."""
    rng = np.random.default_rng(seed)
    return {name: np.array([rng.multinomial(g.shots, w / g.shots, size=resamples)
                            @ grid.scorer.energies[idx] / g.shots for idx, w in g.points])
            for name, g in grid.conditions.items()}


def lsc_interval(grid: Grid, samples: dict, condition: str, level: float = 0.95) -> dict:
    """LSC with its percentile bootstrap interval."""
    dist = 1 - np.ptp(samples[condition], axis=0) / np.ptp(samples["ideal"], axis=0)
    lo, hi = np.quantile(dist, [(1 - level) / 2, (1 + level) / 2])
    value = compression(grid.conditions[condition].energy, grid.conditions["ideal"].energy)
    return {"value": value, "low": float(lo), "high": float(hi), "se": float(dist.std(ddof=1))}


def straight_line_fit(grid: Grid, condition: str = "hardware") -> dict:
    """Fit L_condition = F L_ideal + (1 - F) C over the grid (uniform flattening).

    fixed_point_offset is (C - mean energy over all bitstrings) / ideal span."""
    x, y = grid.conditions["ideal"].energy, grid.conditions[condition].energy
    slope, intercept = np.polyfit(x, y, 1)
    fixed = intercept / (1 - slope)
    uniform = grid.scorer.energies.mean()
    return {"r": float(np.corrcoef(x, y)[0, 1]), "one_minus_slope": float(1 - slope),
            "fixed_point": float(fixed), "uniform_mean": float(uniform),
            "fixed_point_offset": float((fixed - uniform) / span(x))}


def argmin_test(grids: list[Grid], cell: int, condition: str = "hardware") -> float:
    """Standard errors by which `cell` lies below the grid centre.

    Several runs are combined with inverse-variance weights."""
    diff, var = [], []
    for grid in grids:
        g, c = grid.conditions[condition], grid.centre
        diff.append(g.energy[c] - g.energy[cell])
        var.append(g.energy_se[c] ** 2 + g.energy_se[cell] ** 2)
    weight = 1 / np.array(var)
    return float(weight @ np.array(diff) / np.sqrt(weight.sum()))


def pooled_quality(grids: list[Grid], condition: str = "hardware"):
    """Scorer stats at the grid centre with the shots of all runs pooled."""
    counts = [{format(int(i), "b"): w for i, w in zip(*g.conditions[condition].points[g.centre])}
              for g in grids]
    return grids[0].scorer.stats(counts, shots=True)


def modal_outcome(scorer: Scorer, point) -> str:
    """'feasible', 'infeasible' or 'tie' for the most frequent bitstring(s) of a point."""
    idx, w = point
    ok = scorer.feasible_mask[idx[w == w.max()]]
    return "feasible" if ok.all() else "tie" if ok.any() else "infeasible"


def fit_gate_decay(gates, lsc) -> dict:
    """Least-squares fits of 1 - LSC = exp(-k N) and 1 - LSC = A exp(-k N)."""
    n, y = np.asarray(gates, float), 1 - np.asarray(lsc, float)
    models = {"no_offset": (lambda x, k: np.exp(-k * x), (0.003,), ("k",)),
              "prefactor": (lambda x, a, k: a * np.exp(-k * x), (0.8, 0.002), ("A", "k"))}
    out = {}
    for name, (f, p0, names) in models.items():
        p, cov = curve_fit(f, n, y, p0=p0)
        r2 = 1 - ((y - f(n, *p)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[name] = {"r2": float(r2)}
        for key, v, s in zip(names, p, np.sqrt(np.diag(cov))):
            out[name] |= {key: float(v), f"{key}_se": float(s)}
    return out
