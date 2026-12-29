"""
Tests of src/grid_analysis.py and scripts/paper_v3.py. From the repo root:
  python -m pytest tests

The check against the paper needs the version 3 grids (Zenodo) in results/, or in the
folder named by GRIDS_V3; it is skipped without them.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import paper_v3  # noqa: E402
from qaoa_common import Scorer  # noqa: E402
from src import grid_analysis as ga  # noqa: E402

GRIDS = Path(os.environ.get("GRIDS_V3", REPO_ROOT / "results"))
Q = np.array([[-3., 1., 2.], [1., -2., 1.], [2., 1., -1.5]])
SCORER = Scorer.from_Q(Q, k=1)
TABLE = ga.violation_table(3, 1)


def counts_from(probs, shots):
    """Counts dict with exactly shots * probs counts."""
    return {format(i, "03b"): int(round(p * shots)) for i, p in enumerate(probs) if round(p * shots)}


def make_grid(flattening=0.5, shots=8000):
    """3x3 grid whose noisy and hardware distributions are mixtures with uniform."""
    peak = np.eye(8)[SCORER.x_opt]
    uniform = np.full(8, 1 / 8)
    weights = np.array([.1, .2, .1, .3, .8, .3, .1, .2, .1])
    ideal = [w * peak + (1 - w) * uniform for w in weights]
    mixed = [(1 - flattening) * p + flattening * uniform for p in ideal]
    conditions = {name: ga.condition_grid([counts_from(p, shots) for p in ps], SCORER, TABLE)
                  for name, ps in (("ideal", ideal), ("noisy", mixed), ("hardware", mixed))}
    return ga.Grid("made_up", {}, SCORER, TABLE, np.zeros((9, 2)), (3, 3), conditions)


def test_violation_table():
    assert TABLE.tolist() == [1, 0, 0, 1, 0, 1, 1, 4]


def test_condition_grid_by_hand():
    g = ga.condition_grid([{"001": 3, "111": 1}], SCORER, TABLE)
    e1, e7 = SCORER.energies[1], SCORER.energies[7]
    assert g.shots == 4
    assert g.energy[0] == pytest.approx((3 * e1 + e7) / 4)
    assert g.energy_se[0] == pytest.approx(np.sqrt(3 / 16 * (e1 - e7) ** 2 / 4))
    assert (g.feasible[0], g.violation[0], g.e_feas[0], g.e_infeas[0]) == pytest.approx((.75, 1.0, e1, e7))


def test_condition_grid_rejects_mixed_shot_counts():
    with pytest.raises(ValueError, match="different shot counts"):
        ga.condition_grid([{"001": 3}, {"001": 4}], SCORER, TABLE)


def test_uniform_flattening_is_recovered():
    g = make_grid(flattening=0.5)
    ideal, hw = g.conditions["ideal"], g.conditions["hardware"]
    for key in ("energy", "feasible", "violation"):   # mixing with uniform compresses all three equally
        assert ga.compression(getattr(hw, key), getattr(ideal, key)) == pytest.approx(0.5, abs=1e-9)
    fit = ga.straight_line_fit(g)
    assert (fit["one_minus_slope"], fit["r"]) == pytest.approx((0.5, 1.0))
    assert fit["fixed_point"] == pytest.approx(SCORER.energies.mean())


def test_bootstrap_interval():
    g = make_grid()
    samples = ga.bootstrap(g, resamples=400, seed=1)
    assert samples["hardware"].shape == (9, 400)
    spread = samples["hardware"].std(axis=1) / g.conditions["hardware"].energy_se
    assert np.allclose(spread, 1, atol=0.15)
    ci = ga.lsc_interval(g, samples, "hardware")
    assert ci["low"] < 0.5 < ci["high"] and ci["high"] - ci["low"] < 0.1
    again = ga.lsc_interval(g, ga.bootstrap(g, resamples=400, seed=1), "hardware")
    assert again == ci


def test_argmin_test_pools_runs():
    g = make_grid()
    single = ga.argmin_test([g], 0)
    assert single < 0                       # the centre is the minimum here
    assert ga.argmin_test([g, g], 0) == pytest.approx(single * np.sqrt(2))


def test_pooled_quality_adds_shots():
    g = make_grid()
    one, two = ga.pooled_quality([g]), ga.pooled_quality([g, g])
    assert two.total == 2 * one.total
    assert two.q == pytest.approx(one.q)
    assert two.q_se == pytest.approx(one.q_se / np.sqrt(2))


@pytest.mark.parametrize("counts, expected", [
    ({"001": 5, "111": 1}, "feasible"), ({"001": 1, "111": 5}, "infeasible"), ({"001": 5, "111": 5}, "tie")])
def test_modal_outcome(counts, expected):
    assert ga.modal_outcome(SCORER, ga.condition_grid([counts], SCORER, TABLE).points[0]) == expected


def test_fit_gate_decay_recovers_parameters():
    n = np.array([50, 100, 200, 500])
    fit = ga.fit_gate_decay(n, 1 - 0.77 * np.exp(-0.002 * n))
    assert (fit["prefactor"]["A"], fit["prefactor"]["k"], fit["prefactor"]["r2"]) == pytest.approx((.77, .002, 1))
    assert fit["no_offset"]["r2"] < 1


def test_signed():
    assert [paper_v3.signed(v) for v in (-0.031, 0.0004, 1.25)] == ["$-.031$", "$+.000$", "$+1.250$"]


# Table III of arXiv:2604.19426 v3: noise model and hardware at 4,096, then at 8,192 shots.
PAPER_LSC = {"6lv": (.149, .308, .150, .291), "8lv": (.240, .373, .234, .377), "8tsla": (.238, .350, .235, .368),
             "12lv": (.362, .497, .368, .492), "12hv": (.358, .519, .362, .518), "16lv": (.478, .725, .482, .692),
             "16hv": (.480, .711, .480, .707)}


@pytest.mark.parametrize("instance", PAPER_LSC)
def test_lsc_matches_paper(instance):
    if not (GRIDS / f"grids_{instance}_v3_8192.npz").exists():
        pytest.skip("version 3 grids are not in results/ (see Data availability in the README)")
    values = []
    for shots in (4096, 8192):
        c = ga.load_grid(GRIDS, f"{instance}_v3_{shots}").conditions
        values += [ga.compression(c[x].energy, c["ideal"].energy) for x in ("noisy", "hardware")]
    assert np.round(values, 3).tolist() == pytest.approx(PAPER_LSC[instance])
