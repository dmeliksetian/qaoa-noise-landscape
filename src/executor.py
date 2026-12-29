"""
IBMExecutor: the qaoa_common Executor interface on IBM Runtime.

The template is compiled once (preset pass manager, fixed initial_layout and
seed_transpiler), and every point is bound to the compiled circuit, so all points
of a stage, and of every stage that reuses the layout, share the same physical
qubits, routing and gates. Jobs run in a Batch with the Sampler; the total is
split below the 10M-shots-per-job limit. Job IDs and the compilation details are
returned in ExecResult.meta.

submit()/collect() make it a qaoa_common ResumableExecutor: the caller saves the
job IDs and compile details as each job is submitted, and collect() can fetch the
jobs by ID from a later process (through the backend's service).
"""
from __future__ import annotations

import time

from qaoa_common.executor import (ExecResult, bind_points, check_template, circuit_hash,
                                  physical_layout, two_qubit_count)

MAX_SHOTS_PER_JOB = 9_000_000        # IBM hard limit is 10M (error 1520); keep a margin
JOB_OVERHEAD_S = 2.0                 # per-job overhead: 3 fez jobs of 8 x 1024 shots billed 4 s (2026-12-11)


def parameter_values(compiled, points):
    """(len(points), n_params) array in the order of compiled.parameters, for a
    parameterized PUB (compiled, values); gamma[k]/beta[k] matched by name as in bind_params."""
    import numpy as np
    names = [p.name for p in compiled.parameters]
    rows = []
    for g, b in points:
        vals = {f'γ[{k}]': float(x) for k, x in enumerate(np.atleast_1d(g))}
        vals |= {f'β[{k}]': float(x) for k, x in enumerate(np.atleast_1d(b))}
        if set(vals) != set(names):
            raise ValueError(f'point parameters {sorted(vals)} do not match the circuit {names}')
        rows.append([vals[n] for n in names])
    return np.array(rows)


FAKE_BACKENDS = {'ibm_fez': 'FakeFez', 'ibm_marrakesh': 'FakeMarrakesh', 'ibm_torino': 'FakeTorino',
                 'ibm_kingston': 'FakeKingston', 'ibm_aachen': 'FakeAachen'}


def fake_backend(name):
    """The Runtime's local stand-in for a device (old calibration), or None."""
    import qiskit_ibm_runtime.fake_provider as fp
    cls = FAKE_BACKENDS.get(name)
    return getattr(fp, cls)() if cls and hasattr(fp, cls) else None


class IBMExecutor:
    def __init__(self, backend, initial_layout=None, seed_transpiler: int = 0,
                 optimization_level: int = 3, rep_delay: float | None = None,
                 sampler_factory=None, job_log=None, pub_mode: str = 'bound'):
        """sampler_factory(batch) -> Sampler; the default is the Runtime Sampler.
        Tests pass a local one. job_log: optional file; each job ID is appended as soon
        as the job is submitted."""
        self.job_log = job_log
        if pub_mode not in ('bound', 'parameterized'):
            raise ValueError("pub_mode must be 'bound' or 'parameterized'")
        self.pub_mode = pub_mode        # bound: one PUB per point; parameterized: one PUB, a value array
        self.backend, self.initial_layout = backend, initial_layout
        self.seed_transpiler, self.optimization_level = seed_transpiler, optimization_level
        self.rep_delay, self.sampler_factory = rep_delay, sampler_factory
        self._compiled = {}
        self._jobs = {}                 # job objects submitted by this process
        self.layout_chosen = False      # True when the transpiler chose the layout
        self.expected_hash = None       # set when resuming: the missing jobs must match

    def _pass_manager(self, layout):
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        return generate_preset_pass_manager(backend=self.backend,
                                            optimization_level=self.optimization_level,
                                            initial_layout=layout,
                                            seed_transpiler=self.seed_transpiler)

    def compile(self, template):
        """Compile once per template (cached), always with a pinned initial layout and
        the seed. Without a given layout, the transpiler chooses one first and the
        template is then recompiled with it pinned: a pinned compile routes
        differently from a free one, so this makes the first stage identical to every
        later stage that reuses the saved layout."""
        key = id(template)
        if key not in self._compiled:
            check_template(template)
            if self.initial_layout is None:
                self.initial_layout = physical_layout(self._pass_manager(None).run(template))
                self.layout_chosen = True
            compiled = self._pass_manager(self.initial_layout).run(template)
            if physical_layout(compiled) != list(self.initial_layout):
                raise RuntimeError(f'compiled layout {physical_layout(compiled)} differs from '
                                   f'the pinned {list(self.initial_layout)}')
            self._compiled[key] = (template, compiled)
        return self._compiled[key][1]

    def rep_delay_s(self) -> float:
        if self.rep_delay is not None:
            return float(self.rep_delay)
        cfg = self.backend.configuration() if hasattr(self.backend, "configuration") else None
        rd = getattr(cfg, "default_rep_delay", None)
        return float(rd) * (1e-6 if rd and rd > 1e-2 else 1.0) if rd is not None else 250e-6

    def seconds(self, template, n_circuits: int, shots: int) -> tuple[float, float]:
        """(estimate, upper bound) of QPU seconds: shots x (rep_delay + circuit duration)
        per circuit plus a per-job overhead, calibrated on fez 2026-12-11 (three jobs of
        8 x 1024 shots each billed 4 s). The upper bound is twice the estimate."""
        compiled = self.compile(template)
        try:
            duration = float(compiled.estimate_duration(self.backend.target, unit="s"))
        except Exception:
            duration = 0.0
        jobs = -(-(n_circuits * shots) // MAX_SHOTS_PER_JOB)
        est = n_circuits * shots * (self.rep_delay_s() + duration) + jobs * JOB_OVERHEAD_S
        return est, 2 * est

    def _sampler(self, batch):
        if self.sampler_factory is not None:
            return self.sampler_factory(batch)
        from qiskit_ibm_runtime.executor_sampler import Sampler
        return Sampler(mode=batch)

    def _compile_meta(self, compiled) -> dict:
        props = None
        try:
            p = self.backend.properties()
            props = str(p.last_update_date) if p is not None else None
        except Exception:
            pass
        return dict(executor='IBMExecutor', backend=self.backend.name, layout=physical_layout(compiled),
                    layout_chosen_by_transpiler=self.layout_chosen,
                    seed_transpiler=self.seed_transpiler, optimization_level=self.optimization_level,
                    rep_delay=self.rep_delay, two_qubit_gates=two_qubit_count(compiled),
                    compiled_hash=circuit_hash(compiled), depth=compiled.depth(), calibration=props)

    def _chunks(self, points, shots):
        per_job = max(1, MAX_SHOTS_PER_JOB // shots)
        return [list(points[i:i + per_job]) for i in range(0, len(points), per_job)]

    def submit(self, template, points, shots: int, done=(), on_job=None) -> list[str]:
        """Submit the jobs of a stage in one Batch, skipping the first len(done) jobs (already
        submitted by an earlier process); on_job(job_id, meta) is called right after each
        submission (the caller saves its state there). Returns all job IDs."""
        chunks = self._chunks(points, shots)
        ids = list(done)
        if len(ids) > len(chunks):
            raise RuntimeError(f'{len(ids)} jobs already submitted for a stage of {len(chunks)} jobs')
        if len(ids) == len(chunks):
            return ids
        compiled = self.compile(template)
        meta = {**self._compile_meta(compiled), 'n_jobs': len(chunks), 'pub_mode': self.pub_mode}
        if self.expected_hash is not None and meta['compiled_hash'] != self.expected_hash:
            raise RuntimeError(f'compiled hash {meta["compiled_hash"]} differs from the pending stage\'s '
                               f'{self.expected_hash}: the missing jobs would run a different circuit')
        from qiskit_ibm_runtime import Batch
        with Batch(backend=self.backend) as batch:
            sampler = self._sampler(batch)
            if self.rep_delay is not None:
                sampler.options.execution.rep_delay = self.rep_delay
            for ci in range(len(ids), len(chunks)):
                if self.pub_mode == 'parameterized':
                    pubs = [(compiled, parameter_values(compiled, chunks[ci]))]
                else:
                    pubs = bind_points(compiled, chunks[ci])
                job = sampler.run(pubs, shots=shots)
                jid = job.job_id()
                self._jobs[jid] = job
                print(f'  job {ci + 1}/{len(chunks)} ({len(chunks[ci])} circuits): {jid}')
                ids.append(jid)
                if self.job_log is not None:
                    from pathlib import Path
                    Path(self.job_log).parent.mkdir(parents=True, exist_ok=True)
                    with open(self.job_log, 'a') as f:
                        f.write(jid + '\n')
                if on_job is not None:
                    on_job(jid, meta)
        return ids

    def _job(self, job_id):
        if job_id in self._jobs:
            return self._jobs[job_id]
        service = getattr(self.backend, 'service', None)
        if service is None:
            raise RuntimeError(f'job {job_id} is not from this process and the backend has no service '
                               '(rehearsal jobs cannot be collected later)')
        return service.job(job_id)

    def collect(self, job_ids, meta) -> ExecResult:
        """Wait for the jobs, in order, and return their counts. A failed or cancelled job
        raises (the pending stage stays in the state file)."""
        counts, t0 = [], time.time()
        for jid in job_ids:
            job = self._job(jid)
            st = job.status()
            st = getattr(st, 'name', st)
            print(f'  job {jid}: {st}' + (' (waiting)' if st in ('QUEUED', 'RUNNING', 'INITIALIZING', 'VALIDATING') else ''))
            if st in ('ERROR', 'CANCELLED', 'FAILED'):
                raise RuntimeError(f'job {jid} is {st}; nothing recorded. Discard the pending stage '
                                   '(--discard_pending) and submit it again')
            try:
                res = job.result()
            except Exception as exc:
                raise RuntimeError(f'job {jid} returned no result ({exc}); nothing recorded') from exc
            for r in res:
                bits = r.data.meas
                if bits.shape == ():
                    counts.append(bits.get_counts())
                else:                                   # parameterized PUB: one entry per value row
                    counts.extend(bits.get_counts(i) for i in range(bits.shape[0]))
        return ExecResult(counts=counts, job_ids=list(job_ids),
                          meta={**dict(meta), 'seconds': round(time.time() - t0, 1)})

    def run(self, template, points, shots: int) -> ExecResult:
        """submit() then collect() (call them separately to resume a stopped run)."""
        holder = {}
        ids = self.submit(template, points, shots, on_job=lambda j, m: holder.update(m))
        return self.collect(ids, holder)
