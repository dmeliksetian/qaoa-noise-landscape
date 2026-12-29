#!/usr/bin/env python
"""
Rebuild the results tables and data figures of arXiv:2604.19426 v3.

Every number comes from the 14 version 3 grids (Zenodo doi:10.5281/zenodo.25733208)
and their summaries. No QPU or simulator jobs are run.

Usage, from the repo root, with the grids_*_v3_*.npz files in results/:
  python scripts/paper_v3.py                         # numbers, table rows and figures
  python scripts/paper_v3.py --results ~/zenodo_v3   # grids and summaries elsewhere
  python scripts/paper_v3.py --only tables

Takes about two minutes on 4 cores; --resamples 100 gives a quick look.

Writes <json>  (default results/paper_v3.json), <out>/paper_v3_tables.tex (rows only)
and <out>/fig_v3_*.pdf (default figures/).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # the grids already run in parallel processes

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qaoa_common import QAOASimulator, get_instance  # noqa: E402
from src import grid_analysis as ga  # noqa: E402

INSTANCES = {"6lv": "6 low-vol", "8lv": "8 low-vol", "8tsla": "8 TSLA", "12lv": "12 low-vol",
             "12hv": "12 high-vol", "16lv": "16 low-vol", "16hv": "16 high-vol"}
SHOTS = (4096, 8192)
HW, NM = "#B5442E", "#4F6D8F"
PANELS = (("ideal", "Noiseless simulation"), ("noisy", "Noise model"), ("hardware", "ibm_fez"))


def analyse_grid(g: ga.Grid, resamples: int, seed: int) -> dict:
    """All single-grid numbers. The bootstrap takes nearly all the time."""
    ex, ideal, samples = g.summary["run"]["executors"], g.conditions["ideal"], ga.bootstrap(g, resamples, seed)
    out = {"instance": g.summary["instance"], "job_ids": g.summary["run"]["hardware_job_ids"],
           "cz": {"hardware": ex["hardware"]["two_qubit_gates"], "noisy": ex["noisy"]["two_qubit_gates"]},
           "conditions": {}}
    for name, c in g.conditions.items():
        best = int(c.energy.argmin())
        centre, own = (g.scorer.stats(dict_of(c.points[i]), shots=True) for i in (g.centre, best))
        r = {"argmin": [int(v) for v in np.unravel_index(best, g.shape)],
             "centre_share_of_resampled_argmins": float((samples[name].argmin(axis=0) == g.centre).mean()),
             "argmin_below_centre_z": ga.argmin_test([g], best, name) if best != g.centre else 0.0,
             "feasible_at_argmin": float(c.feasible[best]),
             "span": ga.span(c.energy), "span_feasible_mean": ga.span(c.e_feas),
             "span_infeasible_mean": ga.span(c.e_infeas),
             "feasible_mean": float(c.feasible.mean()), "feasible_min": float(c.feasible.min()),
             "feasible_max": float(c.feasible.max()),
             "centre": {"feasible": centre.feas_frac, "energy": centre.e_all,
                        "energy_feasible": centre.e_feas, "q": centre.q, "q_se": centre.q_se,
                        "enrichment": centre.enrichment},
             "ar_all_shots": own.e_all / g.scorer.e_opt, "ar_best_feasible": own.best_feas / g.scorer.e_opt,
             "most_frequent": ga.modal_outcome(g.scorer, c.points[best])}
        if name != "ideal":
            r["lsc"] = ga.lsc_interval(g, samples, name)
            r["feasible_compression"] = ga.compression(c.feasible, ideal.feasible)
            r["violation_compression"] = ga.compression(c.violation, ideal.violation)
            r["flattening_fit"] = ga.straight_line_fit(g, name)
        out["conditions"][name] = r
    return out


def analyse_instance(grids: list[ga.Grid]) -> dict:
    """Numbers that belong to an instance or need both shot counts."""
    g, s = grids[0], grids[0].scorer
    exact = s.stats(QAOASimulator(get_instance(g.summary["instance"]).legacy_Q).probs(*g.params[g.centre]))
    band = s.energies[s.feasible_mask]
    pooled = ga.pooled_quality(grids)
    cells = {int(x.conditions["hardware"].energy.argmin()) for x in grids} - {g.centre}
    return {"n": s.n, "k": s.k, "e_opt": s.e_opt, "gamma": float(g.params[g.centre][0]),
            "beta": float(g.params[g.centre][1]), "feasible_band": float(np.ptp(band)),
            "feasible_band_relative": float(np.ptp(band) / abs(s.e_opt)),
            "first_shell_above_opt": float(s.energies[g.violation_table == 1].mean() - s.e_opt),
            "variance_explained_by_violation": float(np.corrcoef(g.violation_table, s.energies)[0, 1] ** 2),
            "exact_centre": {"feasible": exact.feas_frac, "q": exact.q, "enrichment": exact.enrichment},
            "hardware_q_pooled": {"q": pooled.q, "se": pooled.q_se, "z": pooled.q / pooled.q_se},
            "shifted_argmin_pooled_z": {str(c): ga.argmin_test(grids, c) for c in sorted(cells)}}


def dict_of(point) -> dict:
    return {format(int(i), "b"): w for i, w in zip(*point)}


def analyse(grids: dict, resamples: int, seed: int, jobs: int | None = None) -> dict:
    with ProcessPoolExecutor(jobs) as pool:
        per_grid = list(pool.map(analyse_grid, grids.values(), repeat(resamples), repeat(seed)))
    out = {"method": {"resamples": resamples, "seed": seed, "interval": "95% percentile bootstrap, shot noise only"},
           "instances": {s: analyse_instance([grids[s, n] for n in SHOTS]) for s in INSTANCES},
           "grids": {f"{s}_{n}": v for (s, n), v in zip(grids, per_grid)}}
    hw = {k: v["conditions"]["hardware"] for k, v in out["grids"].items()}
    fits = {"both": list(hw)} | {str(n): [f"{s}_{n}" for s in INSTANCES] for n in SHOTS}
    out["gate_fits"] = {name: ga.fit_gate_decay([out["grids"][k]["cz"]["hardware"] for k in keys],
                                                [hw[k]["lsc"]["value"] for k in keys])
                        for name, keys in fits.items()}
    out["lsc_correlations"] = {
        str(n): {key: float(np.corrcoef(*zip(*[(hw[k]["lsc"]["value"], hw[k][key]) for k in fits[str(n)]]))[0, 1])
                 for key in ("feasible_compression", "violation_compression")} for n in SHOTS}
    out["shot_count_difference_z"] = {
        s: float(abs(a["value"] - b["value"]) / np.hypot(a["se"], b["se"]))
        for s in INSTANCES for a, b in [[hw[f"{s}_{n}"]["lsc"] for n in SHOTS]]}
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def signed(v: float) -> str:
    return f"${v:+.3f}$".replace("0.", ".", 1)


def table_rows(r: dict) -> str:
    G, blocks = r["grids"], []

    def cond(s, n, c="hardware"):
        return G[f"{s}_{n}"]["conditions"][c]

    def block(title, rows):
        blocks.append("\n".join([f"% {title}"] + [" & ".join(x) + r" \\" for x in rows]))

    ci = "{value:.3f} [{low:.3f}, {high:.3f}]".format_map
    block("tab:lsc", [[name] + [ci(cond(s, n, c)["lsc"]) for n in SHOTS for c in ("noisy", "hardware")]
                      for s, name in INSTANCES.items()])
    rows = []
    for c, name in (("ideal", "Ideal"), ("noisy", "Noisy"), ("hardware", "Hardware")):
        p = cond("12lv", 4096, c)["centre"]
        rows.append([name, f"{100 * p['feasible']:.1f}\\%", f"${p['energy']:.2f}$", f"${p['energy_feasible']:.2f}$"])
    block("tab:split", rows)
    rows = []
    for s, name in INSTANCES.items():
        row = [name]
        for n in SHOTS:
            cell, ref = cond(s, n)["argmin"], cond(s, n, "ideal")["argmin"]
            row += [f"({cell[0]},{cell[1]})", "holds" if cell == ref else "viol."]
        rows.append(row)
    block("tab:ops", rows)
    rows = []
    for s, name in INSTANCES.items():
        cs = [cond(s, n, c) for n in SHOTS for c in ga.CONDITIONS]
        rng = [f"{min(v):.{p}f}--{max(v):.{p}f}" for key, p in (("ar_all_shots", 3), ("ar_best_feasible", 4))
               for v in [[x[key] for x in cs]]]
        modes = [x["most_frequent"] for x in cs]
        ties = modes.count("tie")
        rows.append([name, *rng, str(modes.count("infeasible")) + (f" + {ties} ties" if ties else "")])
    block("tab:ar", rows)
    rows = []
    for s, name in INSTANCES.items():
        def pair(c, key, fmt):
            return " / ".join(fmt(cond(s, n, c)["centre"][key]) for n in SHOTS)
        small = r["instances"][s]["n"] <= 8
        rows.append([name] + [pair(c, "enrichment", "{:.2f}".format) if small else "--" for c in ("ideal", "hardware")]
                    + [pair(c, "q", signed) for c in ("ideal", "hardware")])
    block("tab:sq", rows)
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_lsc_vs_cz(plt, r: dict):
    # Instances with the same gate count are spread by 6 gates, shot counts by 1.8.
    shift = {"8lv": -6, "8tsla": 6, "12lv": -6, "12hv": 6, "16lv": -6, "16hv": 6}
    fig, ax = plt.subplots(figsize=(3.3, 2.9), layout="constrained")
    handles = {}
    for n, marker, dx in ((4096, "o", -1.8), (8192, "s", 1.8)):
        for cond, colour, name in (("hardware", HW, "Hardware"), ("noisy", NM, "Noise model")):
            g = [r["grids"][f"{s}_{n}"] for s in INSTANCES]
            x = [v["cz"][cond] + shift.get(s, 0) + dx for s, v in zip(INSTANCES, g)]
            y, lo, hi = np.array([[v["conditions"][cond]["lsc"][k] for k in ("value", "low", "high")] for v in g]).T
            handles[cond, n] = ax.errorbar(
                x, y, yerr=[y - lo, hi - y], fmt=marker, ms=3.6, mfc=colour if n == 4096 else "white", mec=colour,
                ecolor=colour, elinewidth=0.8, mew=0.9, label=f"{name} ({n:,})", zorder=3)
    fit, xx = r["gate_fits"]["both"], np.linspace(0, 600, 200)
    p, q = fit["prefactor"], fit["no_offset"]
    handles["prefactor"], = ax.plot(xx, 1 - p["A"] * np.exp(-p["k"] * xx), "-", c=".35", lw=1,
                                    label=r"$1-A\,e^{-kN}$", zorder=1)
    handles["no_offset"], = ax.plot(xx, 1 - np.exp(-q["k"] * xx), ":", c=".35", lw=1.1,
                                    label=r"$1-e^{-kN}$", zorder=1)
    ax.set(xlabel="Two-qubit (CZ) gates in the transpiled circuit", ylabel="LSC", xlim=(-10, 610),
           ylim=(-.03, .85), yticks=[0, .2, .4, .6, .8])
    order = [("hardware", 4096), ("hardware", 8192), "prefactor", ("noisy", 4096), ("noisy", 8192), "no_offset"]
    fig.legend(handles=[handles[k] for k in order], loc="outside lower center", ncols=2)
    return fig


def fig_lsc_vs_violation(plt, r: dict):
    hw = [g["conditions"]["hardware"] for g in r["grids"].values()]
    y = [h["lsc"]["value"] for h in hw]
    fig, ax = plt.subplots(figsize=(3.3, 2.9), layout="constrained")
    ax.plot([.25, .83], [.25, .83], "--", c=".5", lw=.9, zorder=1, label="Equal compression")
    ax.plot([h["violation_compression"] for h in hw], y, "o", c=HW, ms=4, zorder=3,
            label="Mean squared constraint violation")
    ax.plot([h["feasible_compression"] for h in hw], y, "D", mfc="white", mec=NM, ms=3.8, mew=1, zorder=2,
            label="Feasible fraction")
    for n, (tx, ty) in {6: (.265, .325), 8: (.315, .395), 12: (.445, .535), 16: (.645, .735)}.items():
        ax.text(tx, ty, f"$n={n}$", fontsize=8, ha="center")
    ticks = [.3, .4, .5, .6, .7, .8]
    ax.set(xlabel="Compression of the grid range of the statistic", ylabel="Hardware LSC",
           xlim=(.22, .83), ylim=(.22, .83), xticks=ticks, yticks=ticks)
    fig.legend(loc="outside lower center", ncols=1)
    return fig


def fig_energy_histogram(plt, g: ga.Grid):
    fig, axs = plt.subplots(3, 1, figsize=(7, 3.3), sharex=True, sharey=True, layout="constrained")
    above = g.scorer.energies - g.scorer.e_opt
    top = max(above[g.conditions[c].points[g.centre][0]].max() for c in ga.CONDITIONS)
    for ax, (cond, name) in zip(axs, PANELS):
        idx, w = g.conditions[cond].points[g.centre]
        ok, share, bins = g.scorer.feasible_mask[idx], w / w.sum(), np.arange(0, top + 2)
        ax.hist(above[idx][ok], bins=bins, weights=share[ok], color=HW, label="Feasible shots")
        ax.hist(above[idx][~ok], bins=bins, weights=share[~ok], color=NM, label="Infeasible shots")
        modes = above[idx][w == w.max()]
        ax.plot(modes, [1.35] * len(modes), "v", c="k", ms=4, clip_on=False, zorder=5, label="Most frequent bitstring")
        ax.set(yscale="log", ylim=(1e-4, 2), yticks=[1e-4, 1e-3, 1e-2, 1e-1, 1],
               yticklabels=["0.01%", "0.1%", "1%", "10%", "100%"])
        ax.text(.995, .93, f"{name}, {100 * share[ok].sum():.0f}% feasible", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
    axs[1].set_ylabel("Share of shots (log scale)")
    axs[-1].set(xlim=(-3, top + 4), xlabel="Energy above the constrained optimum $E^*$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def fig_feasibility_grid(plt, g: ga.Grid):
    rows, cols = g.shape
    gamma, beta = g.params.reshape(rows, cols, 2)[:, 0, 0], g.params.reshape(rows, cols, 2)[0, :, 1]
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.75), layout="constrained", sharey=True)
    for ax, (cond, name) in zip(axs, PANELS):
        f = g.conditions[cond].feasible.reshape(rows, cols)
        im = ax.imshow(f, cmap="viridis", vmin=0, vmax=.65, origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(f):
            ax.text(j, i, f"{v:.2f}"[1:], ha="center", va="center", fontsize=7, color="k" if v > .36 else "w")
        for colour, lw in (("w", 1.6), ("k", .7)):
            ax.add_patch(plt.Rectangle((cols // 2 - .5, rows // 2 - .5), 1, 1, fill=False, ec=colour, lw=lw))
        ticks = [0, cols // 2, cols - 1]
        ax.set_title(name)
        ax.set_xticks(ticks, [f"{beta[j]:.2f}" for j in ticks])
        ax.set_xlabel(r"$\beta$ (rad)")
        ax.spines[:].set_visible(True)
    axs[0].set_yticks(range(rows), [f"{1e3 * v:.1f}" for v in gamma])
    axs[0].set_ylabel(r"$\gamma$ ($10^{-3}$ rad)")
    fig.colorbar(im, ax=axs, pad=.015).set_label("Feasible fraction")
    return fig


def make_figures(r: dict, grids: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42})
    for stem, fig in (("fig_v3_lsc_vs_cz_count", fig_lsc_vs_cz(plt, r)),
                      ("fig_v3_lsc_vs_violation", fig_lsc_vs_violation(plt, r)),
                      ("fig_v3_energy_histogram_12lv", fig_energy_histogram(plt, grids["12lv", 4096])),
                      ("fig_v3_feasibility_grid_16hv", fig_feasibility_grid(plt, grids["16hv", 4096]))):
        fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {out / stem}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results", help="folder with the grids and summaries")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "figures", help="folder for the figures and table rows")
    ap.add_argument("--json", type=Path, default=REPO_ROOT / "results" / "paper_v3.json")
    ap.add_argument("--only", choices=("tables", "figures"))
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, help="parallel processes (default: all cores)")
    args = ap.parse_args()

    missing = [f"grids_{s}_v3_{n}.npz" for s in INSTANCES for n in SHOTS
               if not (args.results / f"grids_{s}_v3_{n}.npz").exists()]
    if missing:
        ap.error(f"{len(missing)} grid files are not in {args.results} (first: {missing[0]}). "
                 "Download qaoa-noise-landscape-grids-v3.zip from https://doi.org/10.5281/zenodo.25733208")
    grids = {(s, n): ga.load_grid(args.results, f"{s}_v3_{n}") for s in INSTANCES for n in SHOTS}
    r = analyse(grids, args.resamples, args.seed, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only != "figures":
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(r, indent=1) + "\n")
        tables = args.out / "paper_v3_tables.tex"
        tables.write_text(table_rows(r))
        print(f"wrote {args.json}\nwrote {tables}")
    if args.only != "tables":
        make_figures(r, grids, args.out)


if __name__ == "__main__":
    main()
