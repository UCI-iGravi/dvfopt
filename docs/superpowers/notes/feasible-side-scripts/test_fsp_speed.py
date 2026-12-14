"""The all-speed build must give, bit for bit, what fsp_local.py gave before it: the outputs
and the reports in benchmarks/output/feasible_side_speed (written by speed_baselines.py).
Run from the root of the main checkout, as test_fsp_cells.py. FSP_CROPS=1 adds the 15 crop
cases, FSP_BAND=1 the four band cases (about 6 GB). A missing baseline fails; it is not skipped.
Run WITHOUT the four thread variables of the linear algebra library (fl.THREAD_VARS): the
baselines were written without them, and the sums of its dense factor and solve depend on them."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl
import six_baselines as sb
import speed_baselines as spb
import test_fsp_cells as tfc

compiled_only = pytest.mark.skipif(not fl.COMPILED, reason='needs numba (the compiled path)')
crops = pytest.mark.skipif(
    os.environ.get('FSP_CROPS') != '1', reason='FSP_CROPS=1 runs the 15 crop cases'
)
band = pytest.mark.skipif(os.environ.get('FSP_BAND') != '1', reason='FSP_BAND=1 runs the band')
# the thread variables that are set, read at import: a slab run with workers sets them in this
# process later (for its workers)
SET_VARS = [v for v in fl.THREAD_VARS if v in os.environ]


def same_bits(got, want, what):
    assert got.dtype == want.dtype and got.shape == want.shape, what
    assert got.tobytes() == want.tobytes(), (
        f'{what}: largest difference {np.abs(got - want).max():.3e}'
    )


def threads_lines(lines):  # the lines of a log that name thread counts
    return [s for s in lines if s.startswith('   threads:')]


def check(name, **extra):
    assert not SET_VARS, f'unset {", ".join(SET_VARS)}: the baselines were written without them'
    want = np.load(spb.OUT / f'{name}.npy')
    want_reps = json.loads((spb.OUT / f'{name}.json').read_text())
    got, reps = spb.CASES[name](**extra)
    same_bits(got, want, f'{name} {extra}')
    assert json.loads(json.dumps(reps)) == want_reps


@compiled_only
@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('name', spb.SMALL)
def test_the_small_cases_give_their_baselines(name, threads):
    check(name, threads=threads)


@crops
@compiled_only
@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('name', spb.CROPS)
def test_the_crops_give_their_baselines(name, threads):
    check(name, threads=threads)


@crops
@compiled_only
@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('name', ['all_crop_moderate', 'all_crop_moderate_r0', 'all_crop_twist'])
def test_the_crops_without_the_pre_halving_give_their_baselines(monkeypatch, name, threads):
    # Without the pre-halving (a same-result optimization) the trial loop makes the same
    # halvings pass by pass, and the trials count 1 + halv.max() either way: its later passes
    # then run on part of the regions, and under refine=0 their stored uA is the step.
    partial, real = [], fl._region_terms

    def spy(*a):  # a[0]: sel, a[8]: store
        if a[8] and 0 < a[0].sum() < a[0].size:
            partial.append(int(a[0].sum()))
        return real(*a)

    monkeypatch.setattr(fl, '_crefused_threads', lambda *a: None)
    monkeypatch.setattr(fl, '_region_terms', spy)
    check(name, threads=threads)
    assert partial, 'no later pass ran on part of the regions'


def test_check_refuses_the_thread_variables(monkeypatch):
    monkeypatch.setitem(globals(), 'SET_VARS', ['OMP_NUM_THREADS'])
    with pytest.raises(AssertionError, match='unset OMP_NUM_THREADS'):
        check('all_one_layer')


@band
@compiled_only
@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('name', spb.BAND)
def test_the_band_cases_give_their_baselines(name, threads):
    check(name, threads=threads)


# The kernel tests below take the twin on one chunk, or one band on one thread, as their
# reference; the reference to the code before the build is the stored baselines (the assembly and
# the start run in every one of them, at 1 and 4 threads).


def record_first_assembly(monkeypatch, case):
    """The arguments of the first assemble_slots call of one Newton step, as copies."""
    phi = sb.crop('cluster') if case == 'cluster' else tfc.ALL_CASES['border'][0]()
    seen, real = [], fl.assemble_slots

    def first(*args):  # copies: the solver changes u in place after the call
        if not seen:
            seen.append([a.copy() if isinstance(a, np.ndarray) else a for a in args])
        return real(*args)

    with monkeypatch.context() as m:
        m.setattr(fl, 'assemble_slots', first)
        fl.fsp_local(phi, conditions='all', mus=(0.05,), max_newton=1, log=None)
    assert len(seen) == 1
    return seen[0]


def cut(step, n):  # the first n active conditions of the step
    mesh, u, tv, kind, gr, w1, d2, F, rF = step
    return mesh, u, tv[:n], kind[:n], gr[:n], w1[:n], d2[:n], F, rF


@compiled_only
@pytest.mark.parametrize('case', ['cluster', 'border'])
def test_the_band_assembly_gives_the_bits_of_one_band(monkeypatch, case):
    step = record_first_assembly(monkeypatch, case)
    H = step[0].shape[1]
    before = fl.numba.get_num_threads()

    def run(part, lo, threads):
        fl.numba.set_num_threads(threads)
        with monkeypatch.context() as m:
            if lo is not None:
                m.setattr(fl, '_band_bounds', lambda *a: np.array(lo, dtype=np.int64))
            return fl.assemble_slots(*part)

    try:
        parts = ((step, 'the step'), (cut(step, 3), '3 conditions'), (cut(step, 0), 'none'))
        for part, what in parts:
            want = run(part, [0, H], 1)  # one band on one thread: the serial order
            runs = [(None, 1), (None, 2), (None, 4), (list(range(H + 1)), 4)]
            runs += [([0, 0, 3, 3, H, H], 4), ([0, H // 2, H], 4), ([0, 1, H], 4)]
            for lo, threads in runs:
                got = run(part, lo, threads)
                for name, a, b in zip(('Hd', 'cols', 'g'), got, want):
                    same_bits(a, b, f'{case}, {what}, bounds {lo}, {threads} threads, {name}')
    finally:
        fl.numba.set_num_threads(before)


@compiled_only
def test_the_band_bounds(monkeypatch):
    mesh, _, tv, kind, *_ = record_first_assembly(monkeypatch, 'cluster')
    _, H, W = mesh.shape
    koff0 = mesh.koff0

    def bounds(tv, kind, nth):
        lo = fl._band_bounds(tv, kind, koff0, H, W, nth)
        assert lo.dtype == np.int64 and lo.size == nth + 1
        assert lo[0] == 0 and lo[-1] == H and (np.diff(lo) >= 0).all()
        return lo

    for nth in (1, 2, 4, 7, 64):
        bounds(tv, kind, nth)
        bounds(tv[:0], kind[:0], nth)
    assert bounds(tv, kind, 1).tolist() == [0, H]
    lo = bounds(tv, kind, 4)
    cy = ((tv[:, 0] - koff0[kind]) % (H * W)) // W
    for c in range(4):
        assert ((lo[c] <= cy) & (cy < lo[c + 1])).sum() * 2 <= tv.shape[0]


@compiled_only
def test_few_y_layers_on_four_threads(monkeypatch):
    phi = sb.noise((3, 4, 3, 5), 21)
    want = fl.fsp_local(phi, conditions='all', log=None, threads=1)
    bands, real = [], fl._band_bounds

    def spy(tv, kind, koff0, H, W, nth):
        lo = real(tv, kind, koff0, H, W, nth)
        bands.append((lo.size - 1, H))
        return lo

    monkeypatch.setattr(fl, '_band_bounds', spy)
    got = fl.fsp_local(phi, conditions='all', log=None, threads=4)
    same_bits(got, want, 'few y layers, 4 threads against 1')
    assert got.tobytes() != phi.tobytes()
    assert bands and all(n == 4 > H for n, H in bands)  # a band without a layer, every time


@compiled_only
def test_the_threaded_cell_kernels_are_the_serial_ones(monkeypatch):
    seen = {}

    def note(key, *args):  # copies: the solver changes its arrays in place after the call
        if key not in seen:
            seen[key] = [a.copy() if isinstance(a, np.ndarray) else a for a in args]

    def wrap(key, real, drop=0):  # drop: trailing arguments (the chunk count) not recorded
        def f(*args, **kw):
            note(key, *(args[: len(args) - drop]))
            return real(*args, **kw)

        return f

    cell_vols, cell_grads, cell_simp = fl.vols_into, fl.MeshCell.vols_grads, fl.MeshCell.simplices

    def vols(mesh, U, tv, kind, out, rows=None, chunk=0):
        if isinstance(mesh, fl.MeshCell):
            note('vals', mesh, U, tv, kind, rows)
        return cell_vols(mesh, U, tv, kind, out, rows)

    with monkeypatch.context() as m:
        m.setattr(fl, 'vols_into', vols)
        m.setattr(fl.MeshCell, 'vols_grads', wrap('grads', cell_grads))
        m.setattr(fl.MeshCell, 'simplices', wrap('simp', cell_simp))
        m.setattr(fl, '_crefused_threads', wrap('ref', fl._crefused_threads, drop=1))
        fl.fsp_local(sb.crop('cluster'), conditions='all', mus=(0.05,), max_newton=1, log=None)
    assert set(seen) >= {'vals', 'grads', 'simp', 'ref'}

    mesh, U, tv, kind, rows = seen['vals']
    nr = tv.shape[0]
    rows = np.arange(nr) if rows is None else rows
    nq, H, W = mesh.nq, mesh.shape[1], mesh.shape[2]
    for threads in (1, 2, 4):
        for lo, hi in ((0, rows.size), (3, rows.size - 2), (0, 2), (5, 5)):
            r = rows[lo:hi]
            want = np.zeros(nr)
            fl._cvals_rows(U, tv, kind, r, want, mesh.off, mesh.koff0, mesh.T)
            got = np.zeros(nr)
            fl._cvals_rows_threads(U, tv, kind, r, got, mesh.off, mesh.koff0, mesh.T, threads)
            same_bits(got, want, f'values by rows {lo}:{hi}, {threads} chunks')
        # ids: every id of the first 40 cells, then cuts of them
        tid = np.arange(40 * nq)
        tid = tid[(tid < mesh.n_simp)]
        for lo, hi in ((0, tid.size), (3, tid.size - 2), (0, 2), (5, 5)):
            t = tid[lo:hi]
            want = np.zeros(mesh.n_simp)
            fl._cvals_ids(U, t, want, H, W, nq, mesh.off, mesh.T)
            got = np.zeros(mesh.n_simp)
            fl._cvals_ids_threads(U, t, got, H, W, nq, mesh.off, mesh.T, threads)
            same_bits(got, want, f'values by ids {lo}:{hi}, {threads} chunks')

    mesh, U, tv, kind = seen['grads']
    for threads in (1, 2, 4):
        for lo, hi in ((0, tv.shape[0]), (3, tv.shape[0] - 2), (0, 2), (5, 5)):
            a = (U, tv[lo:hi], kind[lo:hi])
            wv, wg = np.empty(hi - lo), np.empty((hi - lo, 8, 3))
            fl._cgrads(*a, wv, wg, mesh.off, mesh.koff0, mesh.T)
            gv, gg = np.empty(hi - lo), np.empty((hi - lo, 8, 3))
            fl._cgrads_threads(*a, gv, gg, mesh.off, mesh.koff0, mesh.T, threads)
            same_bits(gv, wv, f'values of grads {lo}:{hi}, {threads} chunks')
            same_bits(gg, wg, f'gradients {lo}:{hi}, {threads} chunks')

    mesh, tid = seen['simp']
    tid = np.ascontiguousarray(tid, dtype=np.int64)
    for threads in (1, 2, 4):
        for lo, hi in ((0, tid.size), (3, tid.size - 2), (0, 2), (5, 5)):
            t = tid[lo:hi]
            wt, wk = np.empty((t.size, 8), dtype=np.int32), np.empty(t.size, dtype=np.int8)
            fl._csimplices(t, mesh.shape[1], mesh.shape[2], mesh.nq, mesh.kind_off, wt, wk)
            gt, gk = np.empty((t.size, 8), dtype=np.int32), np.empty(t.size, dtype=np.int8)
            args = (t, mesh.shape[1], mesh.shape[2], mesh.nq, mesh.kind_off, gt, gk)
            fl._csimplices_threads(*args, threads)
            same_bits(gt, wt, f'vertices {lo}:{hi}, {threads} chunks')
            same_bits(gk, wk, f'kinds {lo}:{hi}, {threads} chunks')

    u, ut, tvm, kindm, tlab, s_old, keep, kmax, halv, off, koff0, T = seen['ref']
    for threads in (1, 2, 4):
        for lo, hi in ((0, tvm.shape[0]), (3, tvm.shape[0] - 2), (0, 2), (5, 5)):
            a = (u, ut, tvm[lo:hi], kindm[lo:hi], tlab[lo:hi], s_old[lo:hi], keep, kmax)
            for start in (0, 7):  # also from an out that is not zero
                w = np.full(halv.size, start, dtype=np.int64)
                fl._crefused(*a, w, off, koff0, T)
                g = np.full(halv.size, start, dtype=np.int64)
                fl._crefused_threads(*a, g, off, koff0, T, threads)
                same_bits(g, w, f'refused lengths {lo}:{hi}, {threads} chunks, from {start}')


@compiled_only
@pytest.mark.parametrize('case', ['noise', 'rough', 'cluster', 'sliver'])
def test_the_start_gives_the_bits_of_one_chunk(monkeypatch, case):
    phi = {
        'noise': lambda: sb.noise((3, 10, 12, 11), 1),
        'rough': lambda: sb.noise((3, 9, 10, 11), 5, 2.5),
        'cluster': lambda: sb.crop('cluster'),
        'sliver': lambda: sb.crop('sliver'),
    }[case]()
    kernel, seen, calls = fl._cinflate_loop_threads, [], []

    def counted(*a):  # the twin, noting its chunk count and the inputs of the 1-thread run
        seen.append(a[-1])
        if a[-1] == 1:  # copies: the twin changes alpha and ut in place
            calls.append([x.copy() if isinstance(x, np.ndarray) else x for x in a[:-1]])
        return kernel(*a)

    with monkeypatch.context() as m:
        m.setattr(fl, '_cinflate_loop_threads', counted)
        field = {
            t: fl.fsp_local(phi, conditions='all', mus=(), log=None, threads=t) for t in (1, 2, 4)
        }
    for threads in (2, 4):
        same_bits(field[threads], field[1], f'{case}, {threads} threads')
    assert set(seen) == {1, 2, 4}  # the caller passes numba's thread count
    assert (field[1] != phi).any()  # some vertices were held back: the marking ran

    def run(args, chunks):  # alpha and ut after the twin on copies of a call's inputs
        u, d, alpha, ut, *rest = args
        alpha, ut = alpha.copy(), ut.copy()
        kernel(u, d, alpha, ut, *rest, chunks)
        return alpha, ut

    # every pass of the start, on 2, 4 and 64 chunks (the later rounds then have chunks with
    # no cell) against one chunk
    for k, args in enumerate(calls):
        want = run(args, 1)
        for chunks in (2, 4, 64):
            for name, got, ref in zip(('alpha', 'ut'), run(args, chunks), want):
                same_bits(got, ref, f'{case}, pass {k}, {chunks} chunks, {name}')


@compiled_only
def test_more_threads_than_work():
    check('all_one_layer', threads=8)


@compiled_only
def test_threads_are_checked(monkeypatch):
    phi = sb.noise((3, 4, 5, 6), 3)
    for solve in (fl.fsp_local, lambda f, **k: fl.fsp_slabs(f, 2, **k)):
        with pytest.raises(ValueError, match='threads must be 1 or more'):
            solve(phi, conditions='all', log=None, threads=0)
    one = fl.fsp_local(phi, conditions='all', log=None, threads=1)
    many = fl.fsp_local(phi, conditions='all', log=None, threads=10**6)  # capped
    same_bits(many, one, 'threads=10**6')
    monkeypatch.setattr(fl, 'COMPILED', False)  # the NumPy path: accepted and ignored
    one = fl.fsp_local(phi, conditions='all', log=None, threads=1)
    same_bits(fl.fsp_local(phi, conditions='all', log=None, threads=4), one, 'NumPy path')
    lines = []  # and the slab driver names no thread count
    fl.fsp_slabs(phi, 2, mus=(), conditions='all', log=lines.append, threads=4)
    assert lines and not threads_lines(lines)


@compiled_only
def test_the_thread_count_is_restored(monkeypatch):
    phi = sb.noise((3, 4, 5, 6), 3)
    inside, real = set(), fl.assemble_slots

    def counted(*args):
        inside.add(fl.numba.get_num_threads())
        return real(*args)

    monkeypatch.setattr(fl, 'assemble_slots', counted)
    before = fl.numba.get_num_threads()
    fl.numba.set_num_threads(3)
    try:
        fl.fsp_local(phi, conditions='all', log=None, threads=2)
        assert inside == {2} and fl.numba.get_num_threads() == 3
        with pytest.raises(ValueError, match='init= has shape'):
            fl.fsp_local(phi, conditions='all', log=None, threads=2, init=phi[:, 1:])
        assert fl.numba.get_num_threads() == 3
    finally:
        fl.numba.set_num_threads(before)


@compiled_only
def test_a_resumed_slab_run_with_other_threads_ends_bit_for_bit():
    want = np.load(spb.OUT / 'all_slabs_w1.npy')
    kw = dict(mus=(0.05, 0.01), conditions='all')
    level, log1, log3 = {}, [], []
    first = fl.fsp_slabs(
        sb.noise((3, 14, 9, 10), 7), 6, threads=1, log=log1.append, **kw,
        on_level=lambda m, f, w, s: level.update({m: (f, s)}),
    )  # fmt: skip
    same_bits(first, want, 'threads=1')
    field, stat = level[0.05]
    got = fl.fsp_slabs(
        sb.noise((3, 14, 9, 10), 7), 6, threads=3, resume=(field, 1, stat, 0.0),
        log=log3.append, **kw,
    )  # fmt: skip
    same_bits(got, want, 'resumed with threads=3')
    # the log: the start's count and the slab solves', then (no start) the slab solves' only
    assert threads_lines(log1) == ['   threads: 1 for the start, 1 for each slab solve']
    assert threads_lines(log3) == ['   threads: 3 for each slab solve']


@compiled_only
def test_the_command_line_takes_threads_and_does_not_record_it(monkeypatch, tmp_path, capsys):
    phi = sb.noise((3, 14, 9, 10), 7)
    status, rec = tfc.run_main(monkeypatch, tmp_path / 'run', phi, 'conditions=all', 'threads=2')
    assert status == 0
    out = capsys.readouterr().out.splitlines()
    assert threads_lines(out) == ['   threads: 2 for the start, 2 for each slab solve']
    got = np.load(tmp_path / 'run' / 'out' / 'run.npy')
    same_bits(got, np.load(spb.OUT / 'all_slabs_w1.npy'), 'the command line, threads=2')
    assert 'threads' not in rec['opts'] and 'threads' not in rec['settings']


@compiled_only
def test_the_compiled_low_after_is_the_numpy_one():
    rng = np.random.default_rng(5)
    tau, s_hat = fl.TAU, 0.02
    for nl in (0, 1, 1000):
        low = np.sort(rng.choice(5000, nl, replace=False)).astype(np.int64)
        for nt in (0, 1, 1000):
            inside = low[rng.permutation(low.size)[:nt]] if low.size else low
            fresh = rng.choice(5000, nt, replace=False)
            mixed = rng.choice(5000, nt, replace=False)
            for tid in (inside, np.setdiff1d(fresh, low), mixed):
                tid = np.sort(tid).astype(np.int64)
                v = rng.choice(
                    [np.nan, np.inf, -np.inf, tau + s_hat, s_hat, 0.0, 0.5, -0.5], tid.size
                ).astype(np.float64)
                v[::3] = rng.uniform(-1.0, 1.0, v[::3].size)
                for vv in (v, np.full(tid.size, -1.0), np.full(tid.size, 1.0)):
                    want = fl.low_after(low, tid, vv, s_hat)
                    got = fl._low_after_c(low, tid, vv, tau, s_hat)
                    assert got.dtype == want.dtype
                    assert np.array_equal(got, want)


@compiled_only
def test_the_compiled_unsettle_is_the_numpy_line():
    rng = np.random.default_rng(6)
    for cols in (4, 8):
        tv_m = rng.integers(0, 200, (60, cols)).astype(np.int32)
        tlab = rng.integers(0, 7, 60).astype(np.int32)
        alpha = np.array([0.0, 0.5, 0.0, 1.0, 0.2, 0.0, 1.0])
        want = rng.random(200) < 0.5
        got = want.copy()
        want[tv_m[alpha[tlab] > 0]] = False
        fl._unsettle(got, tv_m, tlab, alpha)
        assert np.array_equal(got, want) and got.dtype == want.dtype


def region_state(rng, ncomp, tau, s_hat):
    """A seeded state for _region_terms: (A, vlab, tlab, u, u_in, dA, alpha, vals, s_old, part, pos,
    edge), with the edge values of the tests placed in conditions of the regions of part."""
    edge = [np.nan, 0.0, -0.3, tau + s_hat, np.nextafter(tau + s_hat, 0), tau, np.inf, -np.inf]
    n, na, m = 300, 120, 400
    A = np.sort(rng.choice(n, na, replace=False)).astype(np.int64)
    vlab = rng.integers(0, ncomp, na).astype(np.int32)
    tlab = rng.integers(0, ncomp, m).astype(np.int32)
    u, u_in, dA = rng.normal(0, 1, (n, 3)), rng.normal(0, 1, (n, 3)), rng.normal(0, 1, (na, 3))
    alpha = rng.choice([0.0, 0.125, 0.5, 1.0], ncomp)
    vals = tau + rng.uniform(-0.1, 1.5, m) * s_hat  # most in the barrier's range
    vals[rng.choice(m, 24, replace=False)] = rng.choice(edge, 24)
    s_old = rng.uniform(0, 2 * s_hat, m)
    s_old[::5] = 0.0
    s_old[1] = np.nan
    part = rng.permutation(ncomp) < (ncomp + 1) // 2  # a random half (ncomp 1: all)
    pos = np.flatnonzero(part[tlab])[: len(edge)]  # every edge value, whatever the seed,
    vals[pos] = edge  # in a condition of a region of part (so of every selection but none)
    return A, vlab, tlab, u, u_in, dA, alpha, vals, s_old, part, pos, edge


@compiled_only
def test_the_region_terms_are_the_numpy_sums():  # Review Focus 4
    rng = np.random.default_rng(8)
    tau, keep, s_hat, kap = fl.TAU, fl.KEEP, 0.05, 0.05 / 0.05**2
    for ncomp in (1, 3, 50):
        A, vlab, tlab, u, u_in, dA, alpha, vals, s_old, part, pos, edge = region_state(
            rng, ncomp, tau, s_hat
        )
        na = A.size
        for sel in (np.ones(ncomp, bool), part, np.zeros(ncomp, bool)):
            if sel.any():  # each edge value sits in a selected condition
                assert pos.size == len(edge) and sel[tlab[pos]].all()
            # the NumPy lines of a pass on the regions with sel set
            vs, ts = sel[vlab], sel[tlab]
            x = u[A[vs]] + alpha[vlab][vs, None] * dA[vs]
            s = vals[ts] - tau
            w = 0.5 * ((x - u_in[A[vs]]) ** 2).sum(1)
            # np.bincount of nothing is int64 zeros, whatever the weights: here when nothing is
            # selected; in the solver when no condition is in the barrier's range, and there it
            # is added to the float64 data term (whose selection always has vertices)
            data = np.bincount(vlab[vs], weights=w, minlength=ncomp).astype(np.float64)
            barr = fl.barsum(s, s_hat, kap, tlab[ts], ncomp).astype(np.float64)
            obj = np.zeros(ncomp, dtype=bool)
            obj[np.unique(tlab[ts][~(s >= keep * s_old[ts])])] = True
            if ncomp == 50 and sel.all():  # the values reach both sides of every test
                assert barr.any() and obj.any() and not obj.all()
            for store in (True, False):
                uA = np.full((na, 3), 7.0)
                want_uA = uA.copy()
                if store:
                    want_uA[vs] = x
                got = np.zeros(ncomp), np.zeros(ncomp), np.zeros(ncomp, dtype=bool)
                fl._region_terms(
                    sel, A, vlab, alpha, u, u_in, dA, uA, store, tlab, vals, s_old, tau, s_hat,
                    kap, keep, *got,
                )  # fmt: skip
                what = f'ncomp {ncomp}, {int(sel.sum())} selected, store {store}'
                same_bits(got[0], data, f'{what}, data')
                same_bits(got[1], barr, f'{what}, barrier')
                assert np.array_equal(got[2], obj), what
                same_bits(uA, want_uA, f'{what}, uA')


@compiled_only
def test_the_regions_from_the_cells_are_those_from_the_conditions(monkeypatch):
    mesh = fl.MeshCell((6, 7, 8))
    six = fl.MeshCell((6, 7, 8), fl.CELL_SIX)
    assert mesh.full and not six.full
    assert (mesh.off[mesh.kind_corner] == mesh.kind_off).all()
    n = mesh.n
    calls = {'cells': 0, 'tv': 0}
    real_cells, real_tv = fl._uf_cells, fl._uf_tv

    def count_cells(*a):
        calls['cells'] += 1
        return real_cells(*a)

    def count_tv(*a):
        calls['tv'] += 1
        return real_tv(*a)

    monkeypatch.setattr(fl, '_uf_cells', count_cells)
    monkeypatch.setattr(fl, '_uf_tv', count_tv)
    rng = np.random.default_rng(5)
    sets = {
        'fifth': np.sort(rng.choice(n, n // 5, replace=False)),
        'twelve': np.sort(rng.choice(n, 12, replace=False)),
        'one': np.array([n // 2]),
        'ends': np.array([0, n - 1]),
        'all': np.arange(n),
    }
    for name, A in sets.items():
        A = A.astype(np.int64)
        tid = mesh.touching(A)
        tv_m, _ = mesh.simplices(tid)
        calls['cells'] = calls['tv'] = 0
        want = fl.regions(n, A, tv_m)
        assert calls == {'cells': 0, 'tv': 1}, name
        calls['cells'] = calls['tv'] = 0
        got = fl.regions(n, A, tv_m, (mesh, tid))
        assert calls == {'cells': 1, 'tv': 0}, name
        assert got[0] == want[0], name
        same_bits(got[1], want[1], f'{name}, vertex labels')
        same_bits(got[2], want[2], f'{name}, simplex labels')
        if name == 'twelve':
            assert got[0] > 1
        if name == 'all':
            assert got[0] == 1
    H, W = 7, 8
    A = np.array(sorted([2 * H * W + 3 * W + 4 + 1, 2 * H * W + (3 + 1) * W + 4]), dtype=np.int64)
    for m, regions_expected in ((six, 2), (mesh, 1)):
        tid = m.touching(A)
        tv_m, _ = m.simplices(tid)
        calls['cells'] = calls['tv'] = 0
        want = fl.regions(n, A, tv_m)
        got = fl.regions(n, A, tv_m, (m, tid))
        assert want[0] == got[0] == regions_expected
        same_bits(got[1], want[1], 'corners 1 and 2, vertex labels')
        same_bits(got[2], want[2], 'corners 1 and 2, simplex labels')
        assert calls == ({'cells': 1, 'tv': 1} if m.full else {'cells': 0, 'tv': 2})
    calls['cells'] = calls['tv'] = 0
    fl.fsp_local(sb.noise((3, 6, 7, 8), 3), conditions='all', mus=(0.05,), max_newton=2, log=None)
    assert calls['cells'] >= 1 and calls['tv'] == 0


@compiled_only
def test_the_merit_before_the_step_is_the_trial_sums_at_length_0():  # Review Focus 5
    rng = np.random.default_rng(9)
    tau, keep, s_hat, kap = fl.TAU, fl.KEEP, 0.05, 0.05 / 0.05**2
    for ncomp in (1, 3, 50):
        A, vlab, tlab, u, u_in, dA, _alpha, vals, _s_old, _part, _pos, _e = region_state(
            rng, ncomp, tau, s_hat
        )
        u[rng.choice(u.shape[0], 40, replace=False), rng.integers(0, 3, 40)] = -0.0
        u_in[rng.choice(u.shape[0], 40, replace=False), rng.integers(0, 3, 40)] = 0.0
        u_in[rng.choice(u.shape[0], 40, replace=False), rng.integers(0, 3, 40)] = -0.0
        dA[rng.choice(A.size, 20, replace=False), rng.integers(0, 3, 20)] = 1e6
        dA_before = dA.copy()
        rA = u[A] - u_in[A]
        v_old = vals
        s_old = v_old - tau
        want = np.bincount(vlab, weights=0.5 * (rA**2).sum(1), minlength=ncomp) + fl.barsum(
            s_old, s_hat, kap, tlab, ncomp
        )
        data, barr, obj = np.zeros(ncomp), np.zeros(ncomp), np.zeros(ncomp, dtype=bool)
        fl._region_terms(
            np.ones(ncomp, bool), A, vlab, np.zeros(ncomp), u, u_in, dA, dA, False, tlab, v_old,
            s_old, tau, s_hat, kap, keep, data, barr, obj,
        )  # fmt: skip
        same_bits(data + barr, want, f'ncomp {ncomp}, merit before the step')
        same_bits(dA, dA_before, f'ncomp {ncomp}, dA')


@compiled_only
def test_the_compiled_touching_is_the_numpy_one(monkeypatch):
    rng = np.random.default_rng(10)
    seen, real = [], fl._ctouch  # the compiled path marks the cells with _ctouch, the other not

    def spy(*a):
        seen.append(1)
        return real(*a)

    monkeypatch.setattr(fl, '_ctouch', spy)
    for shape in ((2, 3, 3), (6, 7, 8)):
        mesh = fl.MeshCell(shape)
        D, H, W = shape
        n = mesh.n
        corners = [
            z * H * W + y * W + x for z in (0, D - 1) for y in (0, H - 1) for x in (0, W - 1)
        ]
        sets = [np.array([c], dtype=np.int64) for c in corners]
        sets.append(np.array([(D // 2) * H * W + (H // 2) * W + W // 2], dtype=np.int64))
        for k in (3, 7, n // 2):
            sets.append(np.sort(rng.choice(n, min(k, n), replace=False)).astype(np.int64))
        sets += [np.arange(n, dtype=np.int64), np.empty(0, dtype=np.int64)]
        for v in sets:
            seen.clear()
            got = mesh.touching(v)
            assert seen == [1]
            assert not mesh._cflag.any()
            with monkeypatch.context() as mp:
                mp.setattr(fl, 'COMPILED', False)
                want = mesh.touching(v)
            assert seen == [1]  # the NumPy path did not call it
            assert not mesh._cflag.any()
            assert got.dtype == want.dtype and np.array_equal(got, want), (shape, v[:5])


@compiled_only
def test_the_compiled_copy_is_the_masked_assignment():
    rng = np.random.default_rng(11)
    for ncomp in (1, 3, 50):
        tlab = rng.integers(0, ncomp, 400).astype(np.int32)
        for ok in (
            np.ones(ncomp, bool),
            rng.random(ncomp) < 0.5,
            np.zeros(ncomp, bool),
        ):
            src, dst = rng.normal(0, 1, 400), rng.normal(0, 1, 400)
            want = dst.copy()
            want[ok[tlab]] = src[ok[tlab]]
            fl._take_sel(dst, src, ok, tlab)
            same_bits(dst, want, f'ncomp {ncomp}, {int(ok.sum())} regions')
