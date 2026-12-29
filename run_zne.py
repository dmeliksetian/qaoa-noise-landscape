#!/usr/bin/env python
"""
run_zne.py — zero-noise extrapolation (ZNE) of the QAOA energy at the reference
point of hardware grids, with the IBM Runtime Estimator.

--from_grid names the summary files of hardware grids made by run_experiment.py
(results/summary_<label>.json). The store instance, the reference point (gamma*,
beta*), the physical qubits and the transpiler seed are all read from there, so ZNE
runs at the centre of the grid it is compared with; no points are kept in this file.

For each grid the circuit is the p=1 X-mixer QAOA circuit of the stored QUBO at that
point, and the observable is the exact Ising form of x^T Q x
(qaoa_common.qubo_to_ising plus its constant), checked against x^T Q x before
anything is submitted. Two Estimator jobs run per instance, back to back in one
Batch: raw (no mitigation) and ZNE (gate folding at --noise_factors). The ideal
energy at the same point comes from the exact statevector.

Version 1 of this script (the +7% / +9% / -4% pilot in results/zne_results.json)
used a wrong Ising mapping and a normalized Q with the unnormalized reference
point, so its numbers are not the grid's energy; see the README.

Usage:
    G="results/summary_6lv_v3_8192.json results/summary_8lv_v3_8192.json"
    python run_zne.py --from_grid $G --dry_run                               # no account, no QPU
    python run_zne.py --from_grid $G --backend ibm_fez --preflight           # real backend, prints the QPU estimate
    python run_zne.py --from_grid $G --backend ibm_fez --approve_qpu_s 120   # submit and wait
    python run_zne.py --collect results/zne_ibm_fez_2026-12-13.json   # finish a run whose script died
    python run_zne.py --refetch results/zne_ibm_fez_2026-12-12.json   # redo the analysis of finished jobs

Output: results/zne_<backend>_<date>.json (or --out) and the matching
figures/fig_zne_<backend>_<date>.png. The file is written with the job IDs as
soon as the jobs are submitted, so --collect can finish it later.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

from src.config import DEFAULT_ACCOUNT


JOB_OVERHEAD_S = 2.0        # per job, as in src/executor.py (fez, 2026-12-11)
ANALYSIS_VERSION = 2         # 2: own weighted linear fit and per-noise-factor energies


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='ZNE of the QAOA energy at the grid reference point')
    p.add_argument('--backend', help='IBM backend (e.g. ibm_fez); required unless --dry_run or --collect')
    p.add_argument('--from_grid', nargs='+', metavar='SUMMARY',
                   help='summary_<label>.json of one or more hardware grids: each gives the instance, '
                        '(gamma*, beta*), qubits and transpiler seed of one ZNE run')
    p.add_argument('--shots', type=int, default=8192, help='shots per Estimator job (default 8192)')
    p.add_argument('--noise_factors', nargs='+', type=float, default=[1, 3, 5],
                   help='ZNE gate-folding noise factors (default 1 3 5)')
    p.add_argument('--extrapolator', default='linear',
                   choices=['linear', 'exponential', 'double_exponential', 'polynomial_degree_2'],
                   help='ZNE extrapolator (default linear, as in version 1)')
    p.add_argument('--account', default=DEFAULT_ACCOUNT,
                   help=f'saved qiskit-ibm-runtime account (default {DEFAULT_ACCOUNT})')
    p.add_argument('--approve_qpu_s', type=float,
                   help='submit only if the QPU-time upper bound is at most this many seconds')
    p.add_argument('--out', help='output JSON (default results/zne_<backend>_<date>.json)')
    p.add_argument('--overwrite', action='store_true', help='replace an existing output file')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry_run', action='store_true',
                      help='check the observable and compile for the fake backend; no account')
    mode.add_argument('--preflight', action='store_true',
                      help='compile for the real backend and print the QPU estimate; submit nothing')
    mode.add_argument('--collect', metavar='FILE',
                      help='fetch the results of the jobs recorded in FILE and complete it')
    mode.add_argument('--refetch', metavar='FILE',
                      help='re-read every job recorded in FILE and redo the analysis (no QPU time)')
    args = p.parse_args(argv)

    if args.collect or args.refetch:
        return args
    if args.backend is None and not args.dry_run:
        p.error('--backend is required (or use --dry_run)')
    if not args.from_grid:
        p.error('--from_grid is required (the summary files of the grids to run ZNE for)')
    if args.shots < 1:
        p.error('--shots must be positive')
    if not args.noise_factors or min(args.noise_factors) < 1:
        p.error('--noise_factors must be >= 1')
    return args


# ── Problem, circuit and observable ───────────────────────────────────────────

def cost_observable(Q):
    """SparsePauliOp H with <x|H|x> = x^T Q x for every bitstring x (qubit i = x_i):
    qaoa_common.qubo_to_ising plus its constant as an identity term."""
    from qiskit.quantum_info import SparsePauliOp
    from qaoa_common import qubo_to_ising
    op, offset = qubo_to_ising(Q)
    n = Q.shape[0]
    return (op + SparsePauliOp('I' * n, coeffs=[offset])).simplify()


def check_observable(H, Q, n_samples: int = 256, seed: int = 0) -> float:
    """Largest |<x|H|x> - x^T Q x| over every bitstring (n <= 12) or n_samples random
    ones. Raises if it exceeds 1e-8 x max|Q|."""
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.arange(2 ** n) if n <= 12 else rng.integers(0, 2 ** n, n_samples)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)          # bit i of the index = qubit i
    qubo = np.einsum('si,ij,sj->s', X, Q, X)
    Z = 1 - 2 * X                                                     # Z eigenvalue of |x_i>
    diag = np.zeros(len(idx))
    for label, c in zip(H.paulis.to_labels(), H.coeffs):
        if set(label) - {'I', 'Z'}:
            raise ValueError(f'cost observable has a non-diagonal term {label}')
        zq = [i for i, ch in enumerate(reversed(label)) if ch == 'Z']   # qiskit labels: qubit 0 last
        diag += float(np.real(c)) * (np.prod(Z[:, zq], axis=1) if zq else 1.0)
    err = float(np.max(np.abs(diag - qubo)))
    if err > 1e-8 * max(1.0, float(np.abs(Q).max())):
        raise RuntimeError(f'cost observable differs from x^T Q x by up to {err:.3g}')
    return err


def read_grid(path) -> dict:
    """What a ZNE run needs from the summary of a hardware grid (run_experiment.py).
    Raises ValueError if the file does not describe one that ZNE can match."""
    s = json.loads(Path(path).read_text())
    run = s.get('run') or {}
    hw = (run.get('executors') or {}).get('hardware')
    if not hw or not hw.get('layout'):
        raise ValueError(f'{path} records no hardware grid with its qubits')
    if s.get('qubo_source') != 'legacy' or run.get('normalize') or run.get('p') != 1:
        raise ValueError(f'{path}: ZNE needs a p=1 grid on the stored matrix of a store instance '
                         '(no --qubo, --rebuild or --normalize)')
    return dict(label=s['label'], instance=s['instance'], gamma=float(s['gamma_star']),
                beta=float(s['beta_star']), e_opt=float(s['e_optimal']), layout=list(hw['layout']),
                seed_transpiler=int(hw['seed_transpiler']), backend=hw['backend'],
                two_qubit_gates=hw['two_qubit_gates'], compiled_hash=hw['compiled_hash'], source=str(path))


def prepare(grid: dict):
    """Q, k, observable, ideal energy and E* for the reference
    point of a grid (read_grid)."""
    from qiskit.quantum_info import Statevector
    from qaoa_common import bind_params, brute_force_optimal, build_qaoa_circuit, get_instance
    label, store_name, gamma, beta = (grid[key] for key in ('label', 'instance', 'gamma', 'beta'))
    inst = get_instance(store_name)
    if inst.legacy_Q is None:
        raise RuntimeError(f'{store_name} has no legacy matrix; the grids ran on it')
    Q = np.asarray(inst.legacy_Q, dtype=float)
    circuit = bind_params(build_qaoa_circuit(Q, p=1), [gamma], [beta])
    circuit.remove_final_measurements(inplace=True)
    H = cost_observable(Q)
    obs_err = check_observable(H, Q)
    e_ideal = float(np.real(Statevector(circuit).expectation_value(H)))
    e_opt = float(brute_force_optimal(Q, inst.k)[0])
    if not np.isclose(e_opt, grid['e_opt'], rtol=1e-9):
        raise RuntimeError(f"{store_name}: E* {e_opt:.6f} differs from the grid's {grid['e_opt']:.6f}; "
                           'the grid ran on another matrix')
    return dict(label=label, instance=store_name, k=inst.k, Q=Q, gamma=gamma, beta=beta,
                H=H, obs_err=obs_err, e_ideal=e_ideal, e_opt=e_opt)


def compile_for(backend, pr: dict, grid: dict):
    """The grid's own compiled circuit at its centre, without the measurements: the
    measured template is compiled by IBMExecutor exactly as run_experiment.py does (same
    layout and seed), then bound to (gamma*, beta*). The observable follows the compiled
    layout. info['matches_grid'] compares the compiled hash with the grid's; it can differ
    if the device's calibration changed since."""
    from qaoa_common import bind_params, build_qaoa_circuit
    from qaoa_common.executor import circuit_hash, physical_layout, two_qubit_count
    from src.executor import IBMExecutor
    template = build_qaoa_circuit(pr['Q'], p=1)
    template.measure_all()
    measured = IBMExecutor(backend, initial_layout=grid['layout'],
                           seed_transpiler=grid['seed_transpiler']).compile(template)
    compiled = bind_params(measured.remove_final_measurements(inplace=False), [pr['gamma']], [pr['beta']])
    try:
        duration = float(compiled.estimate_duration(backend.target, unit='s'))
    except Exception:
        duration = None
    return compiled, pr['H'].apply_layout(compiled.layout), dict(
        layout=physical_layout(compiled), two_qubit_gates=two_qubit_count(compiled),
        depth=compiled.depth(), duration_s=duration, compiled_hash=circuit_hash(measured),
        matches_grid=circuit_hash(measured) == grid['compiled_hash'])


def rep_delay_s(backend) -> float:
    cfg = backend.configuration() if hasattr(backend, 'configuration') else None
    rd = getattr(cfg, 'default_rep_delay', None)
    return float(rd) * (1e-6 if rd and rd > 1e-2 else 1.0) if rd is not None else 250e-6


def qpu_estimate(backend, info, shots, noise_factors) -> float:
    """Rough QPU seconds for one instance: the raw job runs the circuit once, the ZNE
    job once per noise factor at about factor x the duration; plus 2 s per job.
    Gate folding and the Estimator's grouping make this approximate."""
    dur = info['duration_s'] or 0.0
    per_shot = rep_delay_s(backend)
    raw = shots * (per_shot + dur)
    zne = sum(shots * (per_shot + f * dur) for f in noise_factors)
    return raw + zne + 2 * JOB_OVERHEAD_S


def estimator_options(shots, zne: bool, noise_factors, extrapolator):
    """No mitigation for raw; for ZNE only gate-folding ZNE (no twirling, no
    measurement mitigation), so the two differ by ZNE alone."""
    from qiskit_ibm_runtime.options_models import EstimatorOptions
    o = EstimatorOptions()
    o.default_shots = shots
    o.resilience_level = 0
    o.resilience.measure_mitigation = False
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    if zne:
        o.resilience.zne_mitigation = True
        o.resilience.zne.amplifier = 'gate_folding'
        o.resilience.zne.noise_factors = list(noise_factors)
        o.resilience.zne.extrapolator = extrapolator
    return o


# ── Output file ───────────────────────────────────────────────────────────────

def git_commit():
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True).stdout.strip())
        return dict(commit=sha, dirty=dirty)
    except Exception:
        return dict(commit=None, dirty=None)


def save(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def linear_zne(factors, evs, stds) -> tuple[float, float]:
    """Weighted least-squares line through (noise factor, energy), evaluated at zero
    noise: (value, standard error). stds are the standard errors of evs."""
    x, y, s = (np.asarray(a, dtype=float) for a in (factors, evs, stds))
    if len(x) < 2 or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError('linear_zne needs at least 2 points with positive, finite errors')
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(1 / s ** 2)
    cov = np.linalg.inv(X.T @ W @ X)
    coef = cov @ X.T @ W @ y
    return float(coef[0]), float(np.sqrt(cov[0, 0]))


def _data(result, name):
    v = getattr(result.data, name, None)
    return None if v is None else np.asarray(v, dtype=float).tolist()


def finish(entry: dict, raw, zne, noise_factors):
    """Fill the energies of one instance from the two PubResults.

    The ZNE value is our own linear fit of the total energy at each noise factor
    (data.evs_noise_factors), weighted by the shot-noise standard errors
    (data.ensemble_stds_noise_factors). The Runtime's own extrapolation fits each Pauli
    term separately and, without twirling, reports no finite error (± inf); it is kept
    as e_zne_runtime. If the per-factor errors are missing, the raw job's standard error
    is used for every factor (std_zne_source says which)."""
    e_raw, s_raw = float(raw.data.evs), float(raw.data.stds)
    evs_nf = _data(zne, 'evs_noise_factors')
    std_nf = _data(zne, 'ensemble_stds_noise_factors')
    source = 'ensemble_stds_noise_factors'
    if std_nf is None or not np.all(np.isfinite(std_nf)) or np.any(np.asarray(std_nf) <= 0):
        std_nf, source = [s_raw] * len(noise_factors), 'raw_std'
    if evs_nf is None:
        raise RuntimeError('the ZNE result has no evs_noise_factors; cannot fit')
    e_zne, s_zne = linear_zne(noise_factors, evs_nf, std_nf)
    gap = e_raw - entry['e_ideal']        # noise cost of the energy (negative when noise lowers E)
    diff = e_zne - e_raw
    entry.update(
        e_raw=e_raw, std_raw=s_raw, e_zne=e_zne, std_zne=s_zne, std_zne_source=source,
        zne_fit='linear, weighted least squares on the total energy',
        noise_factors=list(noise_factors), evs_noise_factors=evs_nf, stds_noise_factors=std_nf,
        e_zne_runtime=float(zne.data.evs), std_zne_runtime=float(zne.data.stds) if np.isfinite(zne.data.stds) else None,
        evs_extrapolated_runtime=_data(zne, 'evs_extrapolated'),
        zne_change=diff, zne_change_std=float(np.hypot(s_zne, s_raw)),
        zne_change_pct=diff / abs(e_raw) * 100,
        noise_gap=gap,
        gap_recovered=(e_raw - e_zne) / gap if abs(gap) > 1e-12 else None,
        # the ZNE job's own 1x point against the raw job: the same circuit in two jobs, so
        # a difference beyond the errors is device drift between the jobs
        zne_1x_minus_raw=evs_nf[0] - e_raw if noise_factors[0] == 1 else None,
        status='done')
    levels = '  '.join(f'{f:g}x {e:.4f}±{sd:.4f}' for f, e, sd in zip(noise_factors, evs_nf, std_nf))
    print(f"  {entry['label']}: ideal {entry['e_ideal']:.4f}  raw {e_raw:.4f} ± {s_raw:.4f}  "
          f"ZNE {e_zne:.4f} ± {s_zne:.4f}  (E* {entry['e_opt']:.4f})")
    print(f'    by noise level: {levels}')
    if entry['zne_1x_minus_raw'] is not None:
        d1 = entry['zne_1x_minus_raw']
        print(f'    ZNE job at 1x minus raw job: {d1:+.4f} ({d1 / np.hypot(std_nf[0], s_raw):+.1f} sigma; '
              'beyond about 2 sigma means the device drifted between the two jobs)')
    if entry['gap_recovered'] is not None:
        z = diff / entry['zne_change_std']
        print(f"    ZNE moves the energy {entry['zne_change_pct']:+.1f}% ({diff:+.3f} ± "
              f"{entry['zne_change_std']:.3f}, {z:+.1f} sigma) and recovers "
              f"{entry['gap_recovered']:.0%} of the gap to ideal")


def collect(path: Path, service=None, account=DEFAULT_ACCOUNT, refetch: bool = False):
    """Fetch the recorded jobs and complete the file. refetch=True re-reads finished
    instances too (no QPU time), e.g. to apply a newer analysis to old jobs."""
    record = json.loads(path.read_text())
    if service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(name=account)
    for entry in record['instances']:
        if entry.get('status') == 'done' and not refetch:
            continue
        if not entry.get('job_raw') or not entry.get('job_zne'):
            raise SystemExit(f"{entry['label']} has no recorded jobs in {path}")
        print(f"\n{entry['label']}: fetching jobs {entry['job_raw']} and {entry['job_zne']} ...")
        raw = service.job(entry['job_raw']).result()[0]
        zne = service.job(entry['job_zne']).result()[0]
        finish(entry, raw, zne, record['noise_factors'])
        save(path, record)
    record['status'] = 'done'
    record['analysis_version'] = ANALYSIS_VERSION
    save(path, record)
    figure(record, f'fig_{path.stem}.png')
    print(f'\nSaved {path}')


def figure(record: dict, name: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [e for e in record['instances'] if e.get('status') == 'done']
    if not rows:
        return
    x, w = np.arange(len(rows)), 0.27
    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(rows)), 4))
    # energies relative to E*, so instances of different scale share an axis
    rel = lambda e, key: (e[key] - e['e_opt']) / abs(e['e_opt'])
    ax.bar(x - w, [rel(e, 'e_ideal') for e in rows], w, label='Ideal (statevector)', color='#4C72B0')
    ax.bar(x, [rel(e, 'e_raw') for e in rows], w, yerr=[e['std_raw'] / abs(e['e_opt']) for e in rows],
           capsize=4, label='Hardware, raw', color='#D85A30')
    ax.bar(x + w, [rel(e, 'e_zne') for e in rows], w, yerr=[e['std_zne'] / abs(e['e_opt']) for e in rows],
           capsize=4, label='Hardware, ZNE', color='#534AB7')
    ax.set_xticks(x)
    ax.set_xticklabels([e['label'] for e in rows], rotation=15, ha='right')
    ax.set_ylabel('(E − E*) / |E*|')
    ax.set_title(f"ZNE at the grid reference point, {record['backend']}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    Path('figures').mkdir(exist_ok=True)
    fig.savefig(Path('figures') / name, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure saved to figures/{name}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None, service=None, backend=None):
    args = parse_args(argv)
    if args.collect or args.refetch:
        return collect(Path(args.collect or args.refetch), service=service, account=args.account,
                       refetch=bool(args.refetch))

    try:
        grids = [read_grid(path) for path in args.from_grid]
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'--from_grid: {exc!r}' if isinstance(exc, KeyError) else f'--from_grid: {exc}')
    labels = [g['label'] for g in grids]
    if len(set(labels)) != len(labels):
        raise SystemExit(f'--from_grid: the same grid is given twice ({", ".join(labels)})')

    if backend is None:
        if args.dry_run:
            from src.executor import fake_backend
            backend = fake_backend(args.backend or 'ibm_fez')
            if backend is None:
                raise SystemExit(f'No fake backend for {args.backend}; --dry_run needs one')
        else:
            from qiskit_ibm_runtime import QiskitRuntimeService
            service = service or QiskitRuntimeService(name=args.account)
            backend = service.backend(args.backend)
    print(f'Backend: {backend.name}')
    other = [f"{g['label']} ({g['backend']})" for g in grids if g['backend'] != backend.name]
    if other and not args.dry_run:
        raise SystemExit(f'Grids from another device than {backend.name}: {", ".join(other)}')

    out = Path(args.out or f'results/zne_{backend.name}_{date.today().isoformat()}.json')
    if not args.dry_run and not args.preflight and out.exists() and not args.overwrite:
        raise SystemExit(f'{out} exists; pass --overwrite to replace it, or --collect {out} to finish it')

    entries, compiled = [], {}
    total = 0.0
    for grid in grids:
        label = grid['label']
        pr = prepare(grid)
        circ, obs, info = compile_for(backend, pr, grid)
        est = qpu_estimate(backend, info, args.shots, args.noise_factors)
        total += est
        print(f"\n{label} ({pr['instance']}, n={pr['Q'].shape[0]}, k={pr['k']}): "
              f"γ*={pr['gamma']:.4f} β*={pr['beta']:.4f}, from {grid['source']}")
        print(f"  observable: {len(pr['H'])} terms, matches x^T Q x to {pr['obs_err']:.1e}")
        print(f"  ideal E {pr['e_ideal']:.4f}  E* {pr['e_opt']:.4f}")
        print(f"  compiled: layout {info['layout']}, {info['two_qubit_gates']} 2Q gates "
              f"(grid: {grid['two_qubit_gates']}), depth {info['depth']}"
              f", about {est:.0f} s QPU")
        print('  same compiled circuit as the grid' if info['matches_grid'] else
              '  NOTE: not the same compiled circuit as the grid (another device or calibration)')
        compiled[label] = (circ, obs)
        entries.append(dict(label=label, grid_summary=grid['source'], seed_transpiler=grid['seed_transpiler'],
                            instance=pr['instance'], k=pr['k'], gamma=pr['gamma'],
                            beta=pr['beta'], e_ideal=pr['e_ideal'], e_opt=pr['e_opt'],
                            observable_terms=len(pr['H']), compiled=info, status='prepared'))
    bound = 2 * total
    print(f'\nQPU estimate: about {total:.0f} s (upper bound {bound:.0f} s) for {len(entries)} instance(s), '
          f'{2 * len(entries)} jobs')

    if args.dry_run or args.preflight:
        print('\nNothing submitted.' + ('' if args.dry_run else
              f' To submit: --approve_qpu_s {int(np.ceil(bound / 10) * 10)}'))
        return entries
    if args.approve_qpu_s is None or args.approve_qpu_s < bound:
        raise SystemExit(f'Refusing to submit: the upper bound is {bound:.0f} s; pass --approve_qpu_s '
                         f'{int(np.ceil(bound / 10) * 10)} or more')

    record = dict(script='run_zne.py', version=3, backend=backend.name, shots=args.shots,
                  noise_factors=args.noise_factors, extrapolator=args.extrapolator,
                  mitigation='raw: none; zne: gate-folding ZNE only (no twirling, no measurement mitigation)',
                  qpu_estimate_s=total, run_date=date.today().isoformat(),
                  git=git_commit(), instances=entries, status='submitted')
    try:
        from qaoa_common import provenance
        record['qaoa_common'] = provenance()
    except Exception:
        pass
    try:
        props = backend.properties()
        record['calibration'] = str(props.last_update_date) if props is not None else None
    except Exception:
        record['calibration'] = None

    from qiskit_ibm_runtime import Batch
    from qiskit_ibm_runtime.executor_estimator import Estimator
    jobs = {}
    with Batch(backend=backend) as batch:
        raw_est = Estimator(mode=batch, options=estimator_options(args.shots, False, args.noise_factors,
                                                                  args.extrapolator))
        zne_est = Estimator(mode=batch, options=estimator_options(args.shots, True, args.noise_factors,
                                                                  args.extrapolator))
        for entry in entries:
            circ, obs = compiled[entry['label']]
            jr = raw_est.run([(circ, obs)])
            jz = zne_est.run([(circ, obs)])
            jobs[entry['label']] = (jr, jz)
            entry.update(job_raw=jr.job_id(), job_zne=jz.job_id(), status='submitted')
            print(f"  {entry['label']}: raw job {jr.job_id()}, ZNE job {jz.job_id()}")
            save(out, record)                        # job IDs on disk before waiting
    print(f'\nJob IDs saved in {out}. If this script stops, finish with: python run_zne.py --collect {out}')

    for entry in entries:
        jr, jz = jobs[entry['label']]
        print(f"\nWaiting for {entry['label']} ...")
        finish(entry, jr.result()[0], jz.result()[0], args.noise_factors)
        save(out, record)
    record['status'] = 'done'
    record['analysis_version'] = ANALYSIS_VERSION
    save(out, record)
    figure(record, f'fig_{out.stem}.png')
    print(f'\nSaved {out}')
    return record


if __name__ == '__main__':
    main()
