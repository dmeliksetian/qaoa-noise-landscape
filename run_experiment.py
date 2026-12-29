#!/usr/bin/env python
"""
QAOA Noise Landscape — domain-agnostic experiment runner.

Runs the QAOA noise landscape experiment on one instance, over a (gamma, beta)
grid around a reference point, in up to three conditions:

  --mode ideal   noiseless simulation only (local, no IBM account)
  --mode sim     + simulation with the calibration noise model of --backend
  --mode full    + the same grid on the --backend hardware (uses QPU time)

The instance comes from the qaoa-common store (--instance NAME; see
qaoa_common.list_instances()) or from a raw .npy/.npz QUBO file (--qubo FILE).
A stored instance with a legacy matrix runs on that matrix, so earlier runs
reproduce; --rebuild uses the QUBO rebuilt from the frozen market data instead.

Every grid point is scored with qaoa_common.Scorer: mean energy (the landscape),
feasible fraction, and the report metric q = (E_unif - E_feas)/(E_unif - E_opt)
(0 = feasible shots uniformly random, 1 = all at the optimum). The summary adds
the full solution-quality statistics at the grid centre, the ideal argmin and
each condition's own argmin. The optimum comes from the same energy table, so
n is limited to about 24.

The reference point (gamma*, beta*) at the grid centre is pinned with
--gamma_star/--beta_star, or found by qaoa_common.optimize_params: multi-start
bounded Powell on the exact expected energy (noiseless statevector, no shots),
deterministic for --opt_seed. gamma is searched in (0, --gamma_max), by default
(0, 2*pi/max|Q|), the same range as (0, 2*pi) on the normalized matrix; beta in
(0, pi), its period for the X mixer. A best point on the gamma bound is reported
(widen --gamma_max). Runs before 2026-11 used shot-sampled COBYLA; reproduce
them with their recorded gamma_star/beta_star.

Grid: n_points x n_points around (gamma*, beta*). The gamma half-width scales with
the cost, --gamma_halfwidth = 1.6/max|Q| by default (after --normalize; 1.6 on the
normalized matrix), so the grid covers about one gamma basin on every instance;
the beta half-width is --beta_halfwidth (0.4). --grid_range X sets both to X, the
fixed half-width of the archived runs (0.4): pass --grid_range 0.4 with the
recorded gamma_star/beta_star to reproduce them.

Execution: one measured template, compiled once per condition, with every grid
point bound to the compiled circuit, so all points share the same layout, routing
and gates. Ideal and noisy simulation use qaoa_common.LocalExecutor (Aer, seeded
with --sim_seed, GPU when available). Hardware uses src.executor.IBMExecutor: a
pinned layout (--layout, or the transpiler's choice pinned with --seed_transpiler),
one parameterized PUB per job, and a QPU-time estimate that must be approved with
--approve_qpu_s before anything runs. The job IDs are saved in
results/pending_<label>.json as each job is submitted; if the script stops, run
the same command again and it collects those jobs instead of submitting new ones
(the simulations rerun with the same seed). --discard_pending forgets them.

Usage:
  # Smoke test (local, no account):
  python run_experiment.py --instance 6asset_lowvol_hires \\
      --mode ideal --n_points 3 --shots 512 --label smoke

  # Ideal + noisy simulation with the ibm_fez noise model:
  python run_experiment.py --instance 12asset_lowvol_hires \\
      --mode sim --backend ibm_fez --n_points 7 --shots 4096

  # Hardware run: first print the QPU estimate, then approve it
  python run_experiment.py --instance 12asset_lowvol_hires \\
      --mode full --backend ibm_fez --n_points 7 --shots 8192 --preflight
  python run_experiment.py --instance 12asset_lowvol_hires \\
      --mode full --backend ibm_fez --n_points 7 --shots 8192 --approve_qpu_s 120
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import time
from math import comb
from pathlib import Path

import numpy as np

from src.config import DEFAULT_ACCOUNT

REPO_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Domain-agnostic QAOA noise landscape experiment runner.')

    # ── Instance ──────────────────────────────────────────────────────────────
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--instance', metavar='NAME',
                     help='Instance name in the qaoa-common store.')
    src.add_argument('--qubo', metavar='FILE',
                     help='Path to a raw instance file (.npy = Q matrix, '
                          '.npz = Q + optional metadata: k, e_opt, x_opt, '
                          'variable_names, random_baseline, label). Asset names '
                          'in pre-0.3 .npz files are in the wrong order; prefer '
                          '--instance.')
    p.add_argument('--rebuild', action='store_true',
                   help='With --instance: use the QUBO rebuilt from the frozen '
                        'market data even if the instance has a legacy matrix.')
    p.add_argument('--k', type=int, default=None,
                   help='With --qubo: cardinality constraint (number of ones in '
                        'feasible bitstrings); overrides the .npz value. 0 disables '
                        'feasibility tracking. A stored instance has its own k.')
    p.add_argument('--label', default=None,
                   help='Output label for results files. Default: the instance '
                        'name (--instance), or the .npz label or file stem (--qubo).')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace existing results/grids_<label>.npz and '
                        'summary_<label>.json. Without it the run stops before '
                        'any simulation or QPU job if either file exists.')
    p.add_argument('--normalize', action='store_true',
                   help='Divide Q by max(|Q|) before building circuits. This '
                        'rescales gamma: a reference point from an unnormalized '
                        'run does not carry over. The v2 paper runs are '
                        'unnormalized.')

    # ── QAOA / grid ───────────────────────────────────────────────────────────
    p.add_argument('--p', type=int, default=1, choices=[1],
                   help='Number of QAOA layers. The (gamma, beta) grid is p=1 only.')
    p.add_argument('--n_points', type=int, default=7,
                   help='Grid resolution per axis (n_points² circuits).')
    p.add_argument('--shots', type=int, default=2048,
                   help='Shots per circuit.')
    p.add_argument('--gamma_halfwidth', type=float, default=None,
                   help='γ half-width of the grid. Default 1.6/max|Q| (after '
                        '--normalize), about one γ basin.')
    p.add_argument('--beta_halfwidth', type=float, default=None,
                   help='β half-width of the grid. Default 0.4.')
    p.add_argument('--grid_range', type=float, default=None,
                   help='Same half-width X on both axes, as in the archived runs '
                        '(0.4). Excludes --gamma_halfwidth and --beta_halfwidth.')

    # ── Reference point ───────────────────────────────────────────────────────
    p.add_argument('--gamma_star', type=float, default=None,
                   help='Pin γ* (skip the optimizer). Requires --beta_star.')
    p.add_argument('--beta_star', type=float, default=None,
                   help='Pin β* (skip the optimizer). Requires --gamma_star.')
    p.add_argument('--opt_restarts', type=int, default=16,
                   help='Random starts of the exact optimizer (default 16).')
    p.add_argument('--opt_seed', type=int, default=0,
                   help='Seed of the optimizer starts (default 0).')
    p.add_argument('--gamma_max', type=float, default=None,
                   help='Upper end of the γ search range (0, gamma_max). '
                        'Default 2π/max|Q| (after --normalize).')

    # ── Execution ─────────────────────────────────────────────────────────────
    p.add_argument('--mode', choices=['ideal', 'sim', 'full'], default='ideal',
                   help='ideal = noiseless simulation only (no account); '
                        'sim = ideal + noise model of --backend; '
                        'full = sim + the --backend hardware (uses QPU time).')
    p.add_argument('--backend', default=None,
                   help='IBM backend (e.g. ibm_fez). Required for --mode sim and full.')
    p.add_argument('--account', default=DEFAULT_ACCOUNT,
                   help='Saved qiskit-ibm-runtime account that runs and pays for '
                        f'the jobs (default: {DEFAULT_ACCOUNT}; set QNL_IBM_ACCOUNT '
                        'to change it).')
    p.add_argument('--rep_delay', type=float, default=None,
                   help='Hardware only: seconds between shots (must be within the '
                        'backend\'s rep_delay_range). Dominates QPU time at high shot '
                        'counts far more than circuit depth does. Default: '
                        'backend default, except on ibm_miami/Nighthawk r1 '
                        '(auto-set to its 1ms device minimum instead of the '
                        '4ms backend default). ibm_fez defaults to 250us.')

    p.add_argument('--layout', type=int, nargs='+', default=None,
                   help='Hardware only: physical qubits for the circuit (one per '
                        'qubit). Default: the transpiler chooses once, then that '
                        'layout is pinned for every point.')
    p.add_argument('--seed_transpiler', type=int, default=0,
                   help='Seed of the hardware compile (default 0).')
    p.add_argument('--approve_qpu_s', type=float, default=None,
                   help='--mode full: run only if the QPU-time upper bound is at most '
                        'this many seconds. Checked before any simulation runs.')
    p.add_argument('--preflight', action='store_true',
                   help='--mode full: connect, compile for the backend and print the '
                        'QPU estimate; run nothing.')
    p.add_argument('--discard_pending', action='store_true',
                   help='Forget the hardware jobs recorded in results/pending_<label>.json '
                        '(they are not cancelled) and stop.')
    p.add_argument('--sim_seed', type=int, default=0,
                   help='Seed of the Aer simulations (default 0).')
    p.add_argument('--sim_device', choices=['auto', 'CPU', 'GPU'], default='auto',
                   help='Aer device for the simulations (default: GPU if available).')

    args = p.parse_args(argv)

    # ── Consistency checks (before anything runs) ─────────────────────────────
    if args.instance and args.k is not None:
        p.error('--k applies to --qubo only; a stored instance has its own k')
    if args.qubo and args.rebuild:
        p.error('--rebuild applies to --instance only')
    if (args.gamma_star is None) != (args.beta_star is None):
        p.error('--gamma_star and --beta_star must be given together')
    pinned = args.gamma_star is not None
    if pinned and (args.gamma_max is not None or args.opt_restarts != 16 or args.opt_seed != 0):
        p.error('--gamma_max, --opt_restarts and --opt_seed apply only without a pinned point')
    if args.opt_restarts < 1:
        p.error('--opt_restarts must be at least 1')
    if args.gamma_max is not None and args.gamma_max <= 0:
        p.error('--gamma_max must be positive')
    if args.grid_range is not None and (args.gamma_halfwidth is not None
                                        or args.beta_halfwidth is not None):
        p.error('--grid_range sets both half-widths; do not combine it with '
                '--gamma_halfwidth or --beta_halfwidth')
    for name in ('grid_range', 'gamma_halfwidth', 'beta_halfwidth'):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            p.error(f'--{name} must be positive')
    if args.mode != 'ideal' and not args.backend:
        p.error(f'--mode {args.mode} needs --backend (e.g. ibm_fez)')
    for name in ('rep_delay', 'layout', 'approve_qpu_s'):
        if getattr(args, name) is not None and args.mode != 'full':
            p.error(f'--{name} applies to --mode full only')
    if args.preflight and args.mode != 'full':
        p.error('--preflight applies to --mode full only')
    return args


# ---------------------------------------------------------------------------
# Instance loading
# ---------------------------------------------------------------------------

def load_instance(args) -> dict:
    """
    Load a QUBO instance from the qaoa-common store (args.instance) or from a
    .npy or .npz file (args.qubo).

    Returns a dict with keys:
        Q               — QUBO matrix (n × n)
        k               — cardinality constraint (0 = no feasibility tracking)
        e_opt_file      — optimum recorded with the instance, for a consistency
                          check (None if not recorded or if --k changed k)
        variable_names  — list of strings, length n
        random_baseline — C(n,k)/2^n (None if k == 0)
        label           — output label string
        qubo_source     — 'legacy' (stored legacy matrix), 'rebuilt' (from the
                          frozen market data) or 'file' (--qubo)
    """
    meta: dict = {}
    path = None
    qubo_source = 'file'

    if args.instance:
        from qaoa_common import get_instance
        src = get_instance(args.instance)
        use_legacy = src.legacy_Q is not None and not args.rebuild
        Q = src.legacy_Q if use_legacy else src.portfolio().Q
        qubo_source = 'legacy' if use_legacy else 'rebuilt'
        meta = dict(k=src.k, variable_names=list(src.tickers), label=src.name)
        print(f'  {src.name}: {"legacy Q" if use_legacy else "QUBO rebuilt from market data"}')
    elif (path := Path(args.qubo)).suffix == '.npy':
        Q = np.load(path)
    elif path.suffix == '.npz':
        data = np.load(path, allow_pickle=True)
        Q = data['Q']
        for key in ('k', 'e_opt', 'x_opt', 'variable_names',
                    'random_baseline', 'label'):
            if key in data:
                val = data[key]
                # 0-d arrays → Python scalars
                meta[key] = val.item() if (isinstance(val, np.ndarray)
                                            and val.ndim == 0) else val
    else:
        raise ValueError(f'Unsupported instance file format: {path.suffix}')

    n = Q.shape[0]

    # --k (with --qubo only) takes precedence over file metadata; a new k makes
    # the recorded optimum irrelevant.
    k = args.k if args.k is not None else int(meta.get('k', 0))
    e_opt_file = meta.get('e_opt') if k == meta.get('k') else None
    label = args.label or str(meta.get('label', path.stem if path else 'instance'))

    var_names = meta.get('variable_names')
    if var_names is None:
        var_names = [f'x{i}' for i in range(n)]
    else:
        var_names = list(var_names)

    random_baseline = comb(n, k) / 2 ** n if k > 0 else None

    if args.normalize:
        scale = np.abs(Q).max()
        if scale > 0:
            Q = Q / scale
            if e_opt_file is not None:
                e_opt_file = e_opt_file / scale
            print(f'  Q normalised by {scale:.4f}')

    return dict(Q=Q, k=k, e_opt_file=e_opt_file,
                variable_names=var_names, random_baseline=random_baseline,
                label=label, qubo_source=qubo_source)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MAX_N = 24      # the energy table has 2^n entries
GAMMA_HALFWIDTH_NORM = 1.6   # default gamma half-width on the normalized cost
BETA_HALFWIDTH = 0.4


def grid_half_widths(args, Q) -> tuple[float, float, str]:
    """(gamma, beta) half-widths of the grid and how they were set."""
    if args.grid_range is not None:
        return args.grid_range, args.grid_range, 'grid_range'
    if args.gamma_halfwidth is not None:
        hw_g, rule = args.gamma_halfwidth, 'given'
    else:
        hw_g, rule = GAMMA_HALFWIDTH_NORM / np.abs(Q).max(), f'{GAMMA_HALFWIDTH_NORM}/max|Q|'
    return hw_g, args.beta_halfwidth or BETA_HALFWIDTH, rule


def energy_table(Q: np.ndarray) -> np.ndarray:
    """x^T Q x for every bitstring index (bit i of the index = qubit i = x_i)."""
    n = Q.shape[0]
    if n > MAX_N:
        raise SystemExit(f'n={n}: the energy table needs 2^n entries; run_experiment supports n <= {MAX_N}.')
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    return np.einsum('si,ij,sj->s', X, Q, X)


def score_grid(counts_list: list[dict], n_points: int, energies: np.ndarray, scorer=None):
    """Per grid point: mean energy, and with a Scorer (k > 0) feasible fraction,
    q and the full Stats. Returns (energy, feasible, q, stats) with the last three
    None when there is no scorer. Grids are (gamma index, beta index)."""
    from qaoa_common.metrics import distribution
    n = int(np.log2(energies.size))
    shape = (n_points, n_points)
    if scorer is None:
        e = []
        for c in counts_list:
            idx, w, _ = distribution(c, n, shots=True)
            e.append(float(w @ energies[idx] / w.sum()))
        return np.array(e).reshape(shape), None, None, None
    stats = [scorer.stats(c, shots=True) for c in counts_list]
    grid = lambda f: np.array([getattr(s, f) for s in stats]).reshape(shape)
    return grid('e_all'), grid('feas_frac'), grid('q'), stats


def git_state() -> dict:
    """Commit of this repository and whether tracked files differ from it."""
    def git(*a):
        return subprocess.run(['git', *a], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return dict(commit=git('rev-parse', 'HEAD'),
                    dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, dirty=None)


def connect_backend(args, n: int, label: str):
    """Load the IBM account and backend, or stop with a clear message."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        service = QiskitRuntimeService(name=args.account)
    except Exception as exc:
        raise SystemExit(f'Cannot load IBM account "{args.account}": {exc}\n'
                         'Save it with QiskitRuntimeService.save_account(name=...) '
                         'or pass --account.')
    try:
        backend = service.backend(args.backend)
    except Exception as exc:
        raise SystemExit(f'Backend {args.backend} is not available to account '
                         f'"{args.account}": {exc}')
    if backend.num_qubits < n:
        raise SystemExit(f'{backend.name} has {backend.num_qubits} qubits; the instance needs {n}.')
    print(f'  Backend: {backend.name} (account {args.account})')

    # ibm_miami (Nighthawk r1) defaults to 4ms rep_delay but supports as low as
    # 1ms; use the device minimum on hardware unless the user overrode it.
    if args.mode == 'full' and args.rep_delay is None and backend.name == 'ibm_miami':
        args.rep_delay = 0.001
        print('  rep_delay not set — using ibm_miami device minimum '
              '(1ms) instead of its 4ms default.')

    # Calibration snapshot: it defines the noise model and documents the device state
    try:
        from datetime import date as _date
        props = backend.properties()
        if props is not None:
            props_path = Path('results') / f'backend_props_{label}_{_date.today().isoformat()}.json'
            props_path.parent.mkdir(exist_ok=True)
            props_path.write_text(json.dumps(props.to_dict(), indent=2, default=str))
            print(f'  Backend properties saved to {props_path}')
    except Exception as exc:
        print(f'  Could not save backend properties: {exc}')
    return backend


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    from qaoa_common import (QAOASimulator, Scorer, build_qaoa_circuit, grid,
                             optimize_params)
    from qaoa_common.executor import LocalExecutor
    from src.executor import IBMExecutor
    import inspect
    if 'device' not in inspect.signature(LocalExecutor).parameters:
        raise SystemExit('run_experiment.py needs qaoa-common 0.6.2 or later; update qaoa-common-dev')

    # ── Load instance ────────────────────────────────────────────────────────
    print(f'Loading instance: {args.instance or args.qubo}')
    inst = load_instance(args)
    Q             = inst['Q']
    k             = inst['k']
    var_names     = inst['variable_names']
    random_bl     = inst['random_baseline']
    label         = inst['label']
    n             = Q.shape[0]

    # Refuse to overwrite earlier results before any simulation or QPU time is spent
    results_dir = Path('results')
    out_path = results_dir / f'grids_{label}.npz'
    summary_path = results_dir / f'summary_{label}.json'
    pending_path = results_dir / f'pending_{label}.json'
    if args.discard_pending:
        if pending_path.exists():
            pending_path.unlink()
            raise SystemExit(f'Removed {pending_path}; its jobs were not cancelled.')
        raise SystemExit(f'No pending jobs for {label}.')
    pending = json.loads(pending_path.read_text()) if pending_path.exists() else None
    if pending is not None and args.mode != 'full':
        raise SystemExit(f'{pending_path} records hardware jobs for this label. Rerun the '
                         '--mode full command to collect them, or pass --discard_pending.')
    existing = [str(p) for p in (out_path, summary_path) if p.exists()]
    if existing and not args.overwrite and not args.preflight:
        raise SystemExit(f'{", ".join(existing)} already exist. Choose another '
                         '--label, or pass --overwrite to replace them.')

    print(f'  n={n}, k={k}, label={label}')
    print(f'  variable_names: {var_names}')

    # ── Backend (sim / full): connect first, so a bad account or name stops the run
    hw_backend = connect_backend(args, n, label) if args.mode != 'ideal' else None

    # ── Energy table, optimum and scorer ─────────────────────────────────────
    energies = energy_table(Q)
    scorer = Scorer(energies, k) if k > 0 else None
    if scorer is not None:
        e_opt, x_opt = scorer.e_opt, scorer.bits(scorer.x_opt)
    else:
        i_min = int(np.argmin(energies))
        e_opt, x_opt = float(energies[i_min]), (i_min >> np.arange(n)) & 1
    if inst['e_opt_file'] is not None and not np.isclose(inst['e_opt_file'], e_opt, rtol=1e-9, atol=1e-9):
        print(f'  WARNING: optimum recorded in the file ({inst["e_opt_file"]:.6f}) '
              f'differs from the computed one ({e_opt:.6f}); using the computed one.')
    opt_vars = [var_names[i] for i in range(n) if x_opt[i]]
    print(f'  Optimal: E={e_opt:.4f}  vars={opt_vars}')

    # ── Reference point ──────────────────────────────────────────────────────
    pinned = args.gamma_star is not None
    opt_record = None
    if pinned:
        gamma_star, beta_star = args.gamma_star, args.beta_star
        print(f'\nUsing pinned (γ*, β*) = ({gamma_star:.6f}, {beta_star:.6f})')
    else:
        gamma_max = args.gamma_max or 2 * np.pi / np.abs(Q).max()
        print(f'\nOptimising (γ*, β*) on the exact statevector: {args.opt_restarts} starts, '
              f'seed {args.opt_seed}, γ in (0, {gamma_max:.4f}) ...')
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # at_bound is reported below
            res = optimize_params(QAOASimulator(Q, 'x'), p=args.p, starts=args.opt_restarts,
                                  seed=args.opt_seed, gamma_range=(0.0, gamma_max),
                                  scorer=scorer)
        gamma_star, beta_star = res.gammas[0], res.betas[0]
        print(f'  γ* = {gamma_star:.4f},  β* = {beta_star:.4f},  exact E = {res.energy:.4f}'
              + (f',  q = {res.q:.4f},  feasibility = {res.feas_frac:.4f}' if scorer else ''))
        if res.at_bound:
            print(f'  WARNING: best point on a search bound ({", ".join(res.at_bound)}); '
                  'the optimum may lie outside the range: widen --gamma_max.')
        opt_record = dict(method='exact_powell', restarts=args.opt_restarts, seed=args.opt_seed,
                          gamma_range=[0.0, float(gamma_max)], beta_range=[0.0, float(np.pi)],
                          energy=res.energy, q=res.q, feas_frac=res.feas_frac,
                          at_bound=res.at_bound)

    # ── Build grid circuits ──────────────────────────────────────────────────
    hw_g, hw_b, hw_rule = grid_half_widths(args, Q)
    gammas, betas, param_index = grid(gamma_star, beta_star,
                                      half_width=(hw_g, hw_b), n_points=args.n_points)
    template = build_qaoa_circuit(Q, p=args.p)
    template.measure_all()
    points = [([g], [b]) for g, b in param_index]
    print(f'\nGrid: {args.n_points}×{args.n_points} = {len(points)} circuits, '
          f'half-widths γ {hw_g:.4g} ({hw_rule}), β {hw_b:.4g}')
    if gammas[0] < 0:
        print(f'  NOTE: {int((gammas < 0).sum())} γ row(s) are negative: mirror images of '
              'γ > 0 points ((γ, β) and (-γ, -β) give the same distribution).')

    # ── Hardware compile and QPU approval, before any simulation ─────────────
    hw_ex = qpu = None
    if args.mode == 'full':
        if pending is not None:
            same = dict(shots=args.shots, points=[list(map(float, pt)) for pt in param_index],
                        backend=hw_backend.name)
            if any(pending.get(key) != val for key, val in same.items()):
                raise SystemExit(f'{pending_path} was submitted with other settings (shots, grid '
                                 'or backend). Rerun that command, or pass --discard_pending.')
            layout = pending['meta']['layout']
            seed_tr = pending['meta']['seed_transpiler']
        else:
            layout, seed_tr = args.layout, args.seed_transpiler
        hw_ex = IBMExecutor(hw_backend, initial_layout=layout, seed_transpiler=seed_tr,
                            rep_delay=args.rep_delay, pub_mode='parameterized',
                            job_log=results_dir / f'jobs_{label}.log')
        est, upper = hw_ex.seconds(template, len(points), args.shots)
        compiled = hw_ex.compile(template)
        from qaoa_common.executor import physical_layout, two_qubit_count
        qpu = dict(estimate_s=round(est, 1), upper_bound_s=round(upper, 1))
        print(f'\nHardware compile: layout {physical_layout(compiled)}, '
              f'{two_qubit_count(compiled)} 2Q gates, depth {compiled.depth()}')
        print(f'QPU estimate: about {est:.0f} s (upper bound {upper:.0f} s)')
        if pending is not None:
            print(f'Resuming: {len(pending["job_ids"])} job(s) recorded in {pending_path} '
                  'will be collected, not submitted again.')
        if args.preflight:
            print(f'\nPreflight only: nothing run. To run: --approve_qpu_s {int(np.ceil(upper / 10) * 10)}')
            return
        if pending is None and (args.approve_qpu_s is None or args.approve_qpu_s < upper):
            raise SystemExit(f'Refusing to run: the QPU upper bound is {upper:.0f} s; pass '
                             f'--approve_qpu_s {int(np.ceil(upper / 10) * 10)} or more.')

    # ── Run the conditions ──────────────────────────────────────────────────
    grids_list, grid_labels = [], []
    all_counts: dict[str, list] = {}
    feas_grids: dict[str, np.ndarray] = {}
    q_grids: dict[str, np.ndarray] = {}
    point_stats: dict[str, list] = {}
    ar_values: dict[str, float] = {}
    exec_meta: dict[str, dict] = {}
    job_ids: list[str] = []

    def _score_condition(label_key: str, display: str, counts: list, meta: dict):
        exec_meta[label_key] = meta
        grid, feas, qg, stats = score_grid(counts, args.n_points, energies, scorer)
        best = int(np.argmin(grid))
        best_e = float(grid.flat[best])
        ar = best_e / e_opt             # legacy grid-minimum AR (offset-dependent)
        grids_list.append(grid)
        grid_labels.append(display)
        all_counts[label_key] = counts
        ar_values[display] = ar
        print(f'  Grid minimum: E={best_e:.4f}  AR={ar:.4f}  at (γ, β) = '
              f'({param_index[best][0]:.4f}, {param_index[best][1]:.4f})')
        if scorer is not None:
            feas_grids[label_key], q_grids[label_key], point_stats[label_key] = feas, qg, stats
            rb_str = f'  (random={random_bl:.4f})' if random_bl else ''
            print(f'  At the grid minimum: feasibility {feas.flat[best]:.4f}{rb_str}, '
                  f'q {qg.flat[best]:.4f}')

    def _simulate(label_key: str, display: str, backend=None):
        print(f'\nRunning {display} ...')
        res = LocalExecutor(backend=backend, seed=args.sim_seed, device=args.sim_device).run(
            template, points, args.shots)
        print(f'  {res.meta["method"]} on {res.meta["device"]}, {res.meta["seconds"]} s')
        _score_condition(label_key, display, res.counts, res.meta)

    _simulate('ideal', 'Ideal sim')
    if args.mode in ('sim', 'full'):
        _simulate('noisy', 'Noisy sim', hw_backend)
    if args.mode == 'full':
        print(f'\nHardware grid on {hw_backend.name} ...')
        record = pending or dict(backend=hw_backend.name, shots=args.shots,
                                 points=[list(map(float, pt)) for pt in param_index],
                                 job_ids=[], meta=None)
        if pending is not None:
            hw_ex.expected_hash = pending['meta']['compiled_hash']

        def on_job(jid, meta):
            record['job_ids'].append(jid)
            record['meta'] = meta
            pending_path.parent.mkdir(exist_ok=True)
            pending_path.write_text(json.dumps(record, indent=2, default=str))

        ids = hw_ex.submit(template, points, args.shots, done=list(record['job_ids']), on_job=on_job)
        res = hw_ex.collect(ids, record['meta'])
        job_ids.extend(ids)
        _score_condition('hardware', 'Hardware', res.counts, res.meta)

    # ── Save results ─────────────────────────────────────────────────────────
    results_dir.mkdir(exist_ok=True)

    # Feasibility at the ideal-sim minimum, for comparability across conditions
    ideal_min_idx = int(np.argmin(grids_list[0]))
    fg_at_best = {ck: float(fg.flat[ideal_min_idx]) for ck, fg in feas_grids.items()}

    # Solution quality at three locations per condition
    def at(cond_key, i):
        g, b = param_index[i]
        return dict(index=i, gamma=float(g), beta=float(b),
                    **{f: float(v) for f, v in dataclasses.asdict(point_stats[cond_key][i]).items()})
    centre_idx = len(param_index) // 2
    solution_quality = {
        ck: dict(centre=at(ck, centre_idx), ideal_argmin=at(ck, ideal_min_idx),
                 own_argmin=at(ck, int(np.argmin(grids_list[j]))))
        for j, ck in enumerate(all_counts) if ck in point_stats
    }

    save_dict = dict(
        gammas=gammas, betas=betas,
        param_index=np.array(param_index),
        **{f'grid_{lk.lower().replace(" ", "_")}': g
           for lk, g in zip(grid_labels, grids_list)},
        **{f'counts_{ck}': np.array(v, dtype=object)
           for ck, v in all_counts.items()},
        **{f'feasible_{ck}': g for ck, g in feas_grids.items()},
        **{f'q_{ck}': g for ck, g in q_grids.items()},
    )
    np.savez(out_path, **save_dict)

    from qaoa_common import provenance
    qc_prov = provenance()
    summary: dict = {
        'label':          label,
        'instance':       args.instance or str(args.qubo),
        'qubo_source':    inst['qubo_source'],
        'qaoa_common_version': qc_prov['version'],
        'qaoa_common':       qc_prov,
        'n':              n,
        'k':              k,
        'variable_names': var_names,
        'gamma_star':     gamma_star,
        'beta_star':      beta_star,
        'e_optimal':      e_opt,
        'random_baseline': random_bl,
        'approximation_ratios': ar_values,
    }
    if fg_at_best:
        summary['feasibility_at_best'] = fg_at_best
    if solution_quality:
        summary['solution_quality'] = solution_quality
        summary['q_reference'] = dict(e_uniform=scorer.e_unif, e_optimal=scorer.e_opt,
                                      n_feasible=scorer.n_feasible)
    # How the run was made (the account is billing detail and is not recorded)
    summary['run'] = dict(
        mode=args.mode,
        backend=hw_backend.name if hw_backend is not None else None,
        shots=args.shots, n_points=args.n_points,
        gamma_halfwidth=hw_g, beta_halfwidth=hw_b, halfwidth_rule=hw_rule,
        p=args.p, normalize=args.normalize,
        reference_point='pinned' if pinned else 'exact',
        optimizer=opt_record,
        rep_delay=args.rep_delay if args.mode == 'full' else None,
        hardware_job_ids=job_ids,
        qpu_estimate=qpu,
        sim_seed=args.sim_seed,
        executors=exec_meta,
        git=git_state(),
        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    )

    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    if pending_path.exists():
        pending_path.unlink()          # the jobs are recorded in the summary now
    print(f'\nResults saved to {out_path}')
    print(f'Summary saved to {summary_path}')


if __name__ == '__main__':
    main()
