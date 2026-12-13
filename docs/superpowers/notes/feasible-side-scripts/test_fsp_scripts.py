import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import weakref
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl

from dvfopt.constraints import SimplexConstraint2DBilinear
from dvfopt.core.windowed import min_field

OUT = Path('benchmarks/output/feasible_side_2d')


def bump(n=40, amp=1.6, sig=3.0):
    """(2, n, n) [dy, dx]: a radial pull toward the centre. bump() has 32 cells below 0.01,
    all within 3.2 px of the centre."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) / 2
    g = amp * np.exp(-((y - c) ** 2 + (x - c) ** 2) / (2 * sig**2))
    return np.stack([-g * (y - c), -g * (x - c)])


def swirl(n=16, th=6.0, sig=3.0):
    """(2, n, n) [dy, dx]: a rotation by th radians at the centre that fades outward."""
    y, x = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) / 2
    yy, xx = y - c, x - c
    a = th * np.exp(-(yy**2 + xx**2) / (2 * sig**2))
    return np.stack([np.sin(a) * xx + np.cos(a) * yy - yy, np.cos(a) * xx - np.sin(a) * yy - xx])


def all_vols(out):
    mesh = (fl.Mesh2 if out.shape[0] == 2 else fl.Mesh3)(out.shape[1:])
    return mesh.vols(out.reshape(out.shape[0], -1).T, *mesh.simplices(np.arange(mesh.n_simp)))


def cell_min(phi2):
    con = SimplexConstraint2DBilinear(shape=phi2.shape[1:])
    return min_field(con, np.ascontiguousarray(phi2))[:-1, :-1]


def test_mesh2_rest_triangles_are_exactly_half():
    m = fl.Mesh2((5, 6))
    tv, kind = m.simplices(np.arange(m.n_simp))
    assert m.n_simp == 4 * 4 * 5
    np.testing.assert_array_equal(m.vols(np.zeros((m.n, 2)), tv, kind), 0.5)


def test_mesh2_equals_the_bilinear_kernel():
    phi = np.random.default_rng(0).normal(0, 0.6, (2, 6, 7))
    m = fl.Mesh2((6, 7))
    ours = m.vols(phi.reshape(2, -1).T, *m.simplices(np.arange(m.n_simp))).reshape(-1, 4)
    con = SimplexConstraint2DBilinear(shape=(6, 7))
    repo = con.values(con.flatten(phi)).reshape(4, -1)  # blocks [T1, T2, U1, U2]
    np.testing.assert_allclose(ours, repo[[1, 3, 2, 0]].T, rtol=0, atol=1e-12)


@pytest.mark.parametrize('mesh', [fl.Mesh2((4, 5)), fl.Mesh3((3, 4, 5))])
def test_volume_gradients_match_finite_differences(mesh):
    rng = np.random.default_rng(1)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    v, g = mesh.vols_grads(U, tv, kind)
    np.testing.assert_allclose(v, mesh.vols(U, tv, kind), rtol=0, atol=1e-14)
    for t in rng.integers(0, mesh.n_simp, 20):
        for a in range(mesh.nv):
            for c in range(mesh.dim):
                Up, Um = U.copy(), U.copy()
                Up[tv[t, a], c] += 1e-6
                Um[tv[t, a], c] -= 1e-6
                fd = (
                    mesh.vols(Up, tv[t : t + 1], kind[t : t + 1])
                    - mesh.vols(Um, tv[t : t + 1], kind[t : t + 1])
                )[0] / 2e-6
                assert abs(fd - g[t, a, c]) < 1e-8


def test_touching_lists_every_simplex_of_the_cells_around_a_vertex():
    m = fl.Mesh2((5, 6))
    v = 2 * 6 + 3  # an interior vertex: four cells, sixteen triangles
    tv, _ = m.simplices(np.arange(m.n_simp))
    cells = np.unique(np.flatnonzero((tv == v).any(1)) // 4)
    np.testing.assert_array_equal(
        m.touching(np.array([v])), (cells[:, None] * 4 + np.arange(4)).ravel()
    )


@pytest.mark.parametrize('mesh', [fl.Mesh2((4, 5)), fl.Mesh3((3, 3, 4))])
def test_touching_matches_brute_force_at_every_vertex(mesh):
    per_cell = mesh.n_simp // int(np.prod(np.array(mesh.shape) - 1))
    tv, _ = mesh.simplices(np.arange(mesh.n_simp))
    for v in range(mesh.n):  # corners, edges, faces and interior vertices alike
        cells = np.unique(np.flatnonzero((tv == v).any(1)) // per_cell)
        want = (cells[:, None] * per_cell + np.arange(per_cell)).ravel()
        np.testing.assert_array_equal(mesh.touching(np.array([v])), want)


def test_inplane_3d_run_with_the_curvature_term_keeps_dz_zero_and_certifies():
    plane = bump(12, sig=1.5)  # 4 folded cells per slice once extruded
    phi = np.zeros((3, 4, 12, 12))
    phi[1:] = plane[:, None]
    assert all_vols(phi).min() < fl.TAU  # folded input
    out = fl.fsp_local(phi, inplane=True, log=None)
    assert not out[0].any()  # dz untouched
    assert all_vols(out).min() > fl.TAU and np.isfinite(out).all()
    assert 0 < np.linalg.norm(out - phi) < np.linalg.norm(phi)


def test_fsp_2d_certifies_and_leaves_clean_cells_alone():
    phi = bump()
    assert (cell_min(phi) < 0.01).sum() == 32
    out = fl.fsp_local(phi, log=None)
    assert out.shape == phi.shape and cell_min(out).min() >= 0.01
    y, x = np.mgrid[0:40, 0:40]
    far = np.hypot(y - 19.5, x - 19.5) > 15
    # a vertex within 1e-13 px of its input is not moved at all (the script's cutoff), so the
    # bump's far tail (below 5e-14 px) stays at exactly 0: equal to the input to that tolerance
    np.testing.assert_allclose(out[:, far], phi[:, far], rtol=0, atol=1e-13)
    assert 0 < np.linalg.norm(out - phi) < np.linalg.norm(phi)


def test_hold_on_a_2d_field_certifies():
    out = fl.fsp_local(bump(), hold=1e9, log=None)
    assert cell_min(out).min() > fl.THR
    assert all_vols(out).min() > fl.TAU


def test_fsp_returns_a_fold_free_field_unchanged():
    phi = 0.05 * np.random.default_rng(2).normal(size=(2, 20, 20))
    np.testing.assert_array_equal(fl.fsp_local(phi, log=None), phi)


def test_inplane_is_refused_in_2d():
    with pytest.raises(ValueError):
        fl.fsp_local(bump(12, sig=1.5), inplane=True, log=None)


@pytest.mark.parametrize('mesh', [fl.Mesh2((4, 5)), fl.Mesh3((3, 4, 5))])
def test_volume_hessians_match_finite_differences(mesh):
    rng = np.random.default_rng(4)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    hess = mesh.vols_hess(U, tv, kind)
    assert hess.shape == (mesh.n_simp, mesh.nv * mesh.dim, mesh.nv * mesh.dim)
    np.testing.assert_allclose(hess, hess.transpose(0, 2, 1), rtol=0, atol=1e-14)
    for t in rng.integers(0, mesh.n_simp, 12):
        for a in range(mesh.nv):
            for c in range(mesh.dim):
                Up, Um = U.copy(), U.copy()
                Up[tv[t, a], c] += 1e-6
                Um[tv[t, a], c] -= 1e-6
                gp = mesh.vols_grads(Up, tv[t : t + 1], kind[t : t + 1])[1][0]
                gm = mesh.vols_grads(Um, tv[t : t + 1], kind[t : t + 1])[1][0]
                fd = ((gp - gm) / 2e-6).ravel()  # d grad / d U[vertex a, component c]
                np.testing.assert_allclose(hess[t][:, a * mesh.dim + c], fd, rtol=0, atol=1e-8)


def test_newton_does_not_creep_onto_the_wall():
    out = fl.fsp_local(swirl(), log=None)
    # Gauss-Newton left 4.9e-11 here: the slack collapsed step after step (the cause of the
    # "Factor is exactly singular" failures on real fields)
    assert all_vols(out).min() - fl.TAU > 1e-6


FOLD_FREE_CROP = OUT / 'debug' / 'crop12_transmorph_y31_x31.npy'


@pytest.mark.skipif(not FOLD_FREE_CROP.exists(), reason='needs the gitignored 12x12 crop')
def test_a_fold_free_crop_near_the_wall_is_solved_not_wrecked():
    phi = np.load(FOLD_FREE_CROP)  # no fold: smallest triangle 0.0204; Gauss-Newton raised on it
    out = fl.fsp_local(phi, log=None)
    assert all_vols(out).min() > fl.TAU and np.linalg.norm(out - phi) < 0.2


def _check_3d(phi, gauss_newton, baseline, monkeypatch):
    monkeypatch.setattr(fl, 'COMPILED', False)  # the arrays were made on the NumPy path
    out = fl.fsp_local(phi, tol=1e-5, refine=0, hold=0, log=None)
    assert all_vols(out).min() > fl.TAU
    # no farther from the input than the Gauss-Newton result was (to a tenth of a percent)
    assert np.linalg.norm(out - phi) <= 1.001 * np.linalg.norm(np.load(gauss_newton) - phi)
    np.testing.assert_array_equal(out, np.load(baseline))


NOISE_FILES = [OUT / 'baseline3d.npy', OUT / 'baseline3d_pn.npy']
CROP_FILES = [
    Path('data/dvfs/crops_3d/sub20.npy'),
    OUT / 'baseline_sub20.npy',
    OUT / 'baseline_sub20_pn.npy',
]


@pytest.mark.skipif(
    not all(f.exists() for f in NOISE_FILES), reason='needs the gitignored 3D baselines'
)
def test_3d_noise_volume_matches_its_baseline_and_is_no_farther_than_gauss_newton(monkeypatch):
    phi = np.random.default_rng(7).normal(0, 0.6, (3, 8, 9, 10))
    _check_3d(phi, OUT / 'baseline3d.npy', OUT / 'baseline3d_pn.npy', monkeypatch)


@pytest.mark.skipif(
    not all(f.exists() for f in CROP_FILES),
    reason='needs the gitignored sub20 crop and its two baselines',
)
def test_3d_crop_matches_its_baseline_and_is_no_farther_than_gauss_newton(monkeypatch):
    phi = np.load('data/dvfs/crops_3d/sub20.npy').astype(np.float64)
    _check_3d(phi, OUT / 'baseline_sub20.npy', OUT / 'baseline_sub20_pn.npy', monkeypatch)


def test_the_3d_default_tolerance_is_1e_3_and_costs_under_one_percent():
    assert fl.Mesh3.tol == 1e-3 and fl.Mesh2.tol == 1e-5
    phi = np.random.default_rng(7).normal(0, 0.6, (3, 8, 9, 10))

    def run(**kw):
        steps = []

        def on_level(mu, out, wall, stat):
            steps.append(stat['newton'])

        return fl.fsp_local(phi, log=None, on_level=on_level, **kw), steps[-1]

    loose, n_loose = run()
    same, n_same = run(tol=1e-3)
    tight, n_tight = run(tol=1e-5)
    np.testing.assert_array_equal(loose, same)  # the 3D default is 1e-3
    assert n_loose == n_same
    assert all_vols(loose).min() > fl.TAU
    assert np.linalg.norm(loose - phi) <= 1.01 * np.linalg.norm(tight - phi)
    assert n_loose < n_tight


def test_the_2d_default_tolerance_is_unchanged():
    phi = bump()
    np.testing.assert_array_equal(
        fl.fsp_local(phi, log=None), fl.fsp_local(phi, tol=1e-5, log=None)
    )


def test_the_3d_default_refines_the_step_twice_and_2d_does_not():
    assert fl.Mesh3.refine == 2 and fl.Mesh2.refine == 0
    phi = _folded_volume()
    default = fl.fsp_local(phi, log=None)
    assert np.array_equal(default, fl.fsp_local(phi, refine=2, log=None))
    assert not np.array_equal(default, fl.fsp_local(phi, refine=0, log=None))
    flat = bump()
    assert np.array_equal(fl.fsp_local(flat, log=None), fl.fsp_local(flat, refine=0, log=None))


def test_a_refined_step_is_the_halved_step_times_1_to_1_75():
    phi = _folded_volume()
    start = fl.fsp_local(phi, mus=(), log=None).reshape(3, -1)

    def one_step(r):
        last = []
        out = fl.fsp_local(
            phi, mus=(0.05,), max_newton=1, refine=r, log=None,
            on_level=lambda m, f, w, s: last.append(dict(s)),
        )  # fmt: skip
        return out, last[-1]

    one0, stat0 = one_step(0)
    one2, stat2 = one_step(2)
    d0, d2 = one0.reshape(3, -1) - start, one2.reshape(3, -1) - start
    factors = (1.0, 1.25, 1.5, 1.75)
    miss = np.stack([np.abs(d2 - f * d0).max(0) for f in factors])  # (4, n)
    assert miss.min(0).max() <= 1e-10  # every vertex is matched by one of the factors
    first = np.argmax(miss <= 1e-10, axis=0)  # the smallest factor that matches
    assert (
        first > 0
    ).any()  # a step was cut and refined, so the test is not empty (measured: 12, 0, 0, 1248 vertices first matched at 1, 1.25, 1.5, 1.75)
    assert stat2['trials'] - stat0['trials'] == 2 and stat2['newton'] == stat0['newton']
    assert all_vols(one0).min() > fl.TAU and all_vols(one2).min() > fl.TAU

    sh = fl.Mesh3.s_hat
    kap = 0.05 / sh**2

    def merit(f):
        s = all_vols(f) - fl.TAU
        live = (s > 0) & (s < sh)
        return 0.5 * ((f - phi) ** 2).sum() + kap * fl.bar(s[live], sh).sum()

    assert merit(one2) <= merit(one0) * (1 + 1e-9)


def test_any_number_of_refining_trials_certifies():
    phi = _folded_volume()
    out = fl.fsp_local(phi, refine=3, log=None)
    assert all_vols(out).min() > fl.TAU
    base = np.linalg.norm(fl.fsp_local(phi, refine=0, log=None) - phi)
    assert np.linalg.norm(out - phi) <= 1.01 * base  # measured ratio 0.9994
    with pytest.raises(ValueError, match='refine must be 0 or more'):
        fl.fsp_local(phi, refine=-1, log=None)


def test_the_3d_default_holds_and_2d_does_not():
    assert fl.Mesh3.hold == 0.1 and fl.Mesh2.hold == 0.0
    phi = _folded_volume()
    assert np.array_equal(fl.fsp_local(phi, log=None), fl.fsp_local(phi, hold=0.1, log=None))
    flat = bump()
    assert np.array_equal(fl.fsp_local(flat, log=None), fl.fsp_local(flat, hold=0, log=None))
    with pytest.raises(ValueError, match='hold must be 0 or more'):
        fl.fsp_local(phi, hold=-1, log=None)


def test_the_3d_default_takes_the_multigrid_where_it_exists(monkeypatch):
    assert fl.Mesh3.mg == 12 and fl.MG_MIN == 150_000
    assert fl._mg_of(None, 3, False) == (12 if fl.COMPILED else 0)
    assert fl._mg_of(None, 3, True) == 0 and fl._mg_of(None, 2, False) == 0
    assert fl._mg_of(0, 3, False) == 0
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        assert fl._mg_of(None, 3, False) == 0
    phi = _folded_volume()  # no part of it reaches MG_MIN unknowns: the bits of mg=0
    assert np.array_equal(fl.fsp_local(phi, log=None), fl.fsp_local(phi, mg=0, log=None))
    flat = bump()
    assert np.array_equal(fl.fsp_local(flat, log=None), fl.fsp_local(flat, mg=0, log=None))


def test_the_floor_on_the_slack_is_gone():
    phi = _folded_volume()
    assert not hasattr(fl.Mesh3, 's_floor') and not hasattr(fl.Mesh2, 's_floor')
    with pytest.raises(TypeError):
        fl.fsp_local(phi, s_floor=0, log=None)


def test_the_slab_driver_refuses_an_unknown_keyword_before_the_start(monkeypatch):
    phi = _folded_volume()
    real = fl.fsp_local

    @functools.wraps(real)
    def fail(*a, **k):
        pytest.fail('a solve was started')

    monkeypatch.setattr(fl, 'fsp_local', fail)
    handed = {
        'init': phi,
        'fixed': np.zeros(phi.shape[1:], dtype=bool),
        'snap_every': 1,
    }  # parameters of fsp_local that cannot be handed on
    for name in ('s_floor', 'max_newtn', 'init', 'fixed', 'snap_every'):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
            fl.fsp_slabs(phi, 6, log=None, **{name: handed.get(name, 5)})
    assert set(fl.SLAB_KW) <= set(inspect.signature(fl.fsp_local).parameters)


def test_the_start_alone_builds_no_step_state(monkeypatch):
    phi = _folded_volume()
    ref = fl.fsp_local(phi, mus=(), log=None)

    def fail(*a, **k):
        raise AssertionError('low_slack called by the start alone')

    monkeypatch.setattr(fl, 'low_slack', fail)
    assert np.array_equal(fl.fsp_local(phi, mus=(), log=None), ref)


def test_the_levels_may_be_an_array():
    phi = _folded_volume()
    got = fl.fsp_local(phi, mus=np.array([0.05, 0.01]), log=None)
    assert np.array_equal(got, fl.fsp_local(phi, mus=(0.05, 0.01), log=None))
    got = fl.fsp_local(phi, mus=np.array([]), log=None)
    assert np.array_equal(got, fl.fsp_local(phi, mus=(), log=None))


compiled_only = pytest.mark.skipif(
    not fl.COMPILED, reason='needs the compiled path (numba, FSP_COMPILED not 0)'
)


def test_the_wide_form_is_off_by_default_and_refused_where_it_does_not_exist(monkeypatch):
    assert fl.Mesh3.wide == 0.0
    assert fl._wide_of(None, 3, False) == 0.0 and fl._wide_of(None, 3, True) == 0.0
    assert fl._wide_of(None, 2, False) == 0.0 and fl._wide_of(0, 2, False) == 0.0
    phi, flat = _folded_volume(), bump(12, sig=1.5)
    assert np.array_equal(fl.fsp_local(phi, log=None), fl.fsp_local(phi, wide=0, log=None))
    assert np.array_equal(fl.fsp_local(flat, log=None), fl.fsp_local(flat, wide=0, log=None))
    with pytest.raises(ValueError, match='wide must be 0 or more'):
        fl.fsp_local(phi, wide=-1, log=None)
    with pytest.raises(ValueError, match='wide must be 0 or more'):
        fl.fsp_slabs(phi, 6, wide=-1, log=None)
    with pytest.raises(ValueError, match='wide needs the compiled 3D path'):
        fl.fsp_local(flat, wide=2, log=None)
    flat3 = phi.copy()
    flat3[0] = 0
    with pytest.raises(ValueError, match='wide needs the compiled 3D path'):
        fl.fsp_local(flat3, inplane=True, wide=2, log=None)
    with pytest.raises(ValueError, match='wide needs the compiled 3D path'):
        fl.fsp_slabs(flat3, 6, inplane=True, wide=2, log=None)
    monkeypatch.setattr(fl, 'COMPILED', False)
    assert fl._wide_of(None, 3, False) == 0.0
    with pytest.raises(ValueError, match='wide needs the compiled 3D path'):
        fl.fsp_local(phi, wide=2, log=None)


def test_the_solve_is_completed_near_the_wall_in_3d_and_refused_where_it_does_not_exist(
    monkeypatch,
):
    assert fl.Mesh3.near == 1e-6 and fl.NEAR_ROWS == 500
    assert fl._near_of(None, 3, False) == (1e-6 if fl.COMPILED else 0.0)
    assert fl._near_of(None, 3, True) == 0.0 and fl._near_of(None, 2, False) == 0.0
    assert fl._near_of(0, 2, False) == 0.0
    phi, flat = _folded_volume(), bump(12, sig=1.5)
    # no slack of this field goes below 1e-6, so the default changes nothing on it
    assert np.array_equal(fl.fsp_local(phi, log=None), fl.fsp_local(phi, near=0, log=None))
    assert np.array_equal(fl.fsp_local(flat, log=None), fl.fsp_local(flat, near=0, log=None))
    for bad in (-1, float('nan')):
        with pytest.raises(ValueError, match='near must be 0 or more'):
            fl.fsp_local(phi, near=bad, log=None)
        with pytest.raises(ValueError, match='near must be 0 or more'):
            fl.fsp_slabs(phi, 6, near=bad, log=None)
    with pytest.raises(ValueError, match='near needs the compiled 3D path'):
        fl.fsp_local(flat, near=1e-6, log=None)
    flat3 = phi.copy()
    flat3[0] = 0
    with pytest.raises(ValueError, match='near needs the compiled 3D path'):
        fl.fsp_local(flat3, inplane=True, near=1e-6, log=None)
    with pytest.raises(ValueError, match='near needs the compiled 3D path'):
        fl.fsp_slabs(flat3, 6, inplane=True, near=1e-6, log=None)
    monkeypatch.setattr(fl, 'COMPILED', False)
    assert fl._near_of(None, 3, False) == 0.0
    with pytest.raises(ValueError, match='near needs the compiled 3D path'):
        fl.fsp_local(phi, near=1e-6, log=None)


@compiled_only
def test_completing_the_solve_near_the_wall_is_a_galerkin_correction(monkeypatch, capsys):
    phi = _folded_volume()
    short = dict(mus=(0.05,), max_newton=4, log=None)
    seen, real = [], fl.complete_near_wall

    def spy(Hd, cols, b, x, F, tv, gr, sa, near):
        out = real(Hd, cols, b, x, F, tv, gr, sa, near)
        seen.append([a.copy() for a in (Hd, cols, b, x, F, tv, gr, sa, out)])
        return out

    monkeypatch.setattr(fl, 'complete_near_wall', spy)
    plain = fl.fsp_local(phi, near=0, **short)
    assert not seen  # off: never called
    out = fl.fsp_local(phi, near=0.03, **short)
    assert all_vols(out).min() > fl.TAU and not np.array_equal(out, plain)
    assert len(seen) == 4  # once a Newton step
    Hd, cols, b, x, F, tv, gr, sa, x1 = seen[0]
    r, s = np.nonzero(cols >= 0)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(r, minlength=F.size))))
    H = sp.bsr_matrix((Hd[r, s], cols[r, s], ptr), shape=(3 * F.size, 3 * F.size)).tocsr()
    # the call hands over the system of the solve: x solves H x = b as far as the solve got
    assert np.linalg.norm(b - H @ x) < 0.1 * np.linalg.norm(b)
    pos = {int(v): i for i, v in enumerate(F)}

    def gradients(K):
        Z = np.zeros((K.size, 3 * F.size))
        for i, k in enumerate(K):
            for j, v in enumerate(tv[k]):
                if int(v) in pos:
                    Z[i, 3 * pos[int(v)] : 3 * pos[int(v)] + 3] = gr[k, j]
        return Z

    def completed(Z):  # the same correction, written out densely
        return x + Z.T @ np.linalg.lstsq(Z @ (H @ Z.T), Z @ (b - H @ x), rcond=None)[0]

    K = np.flatnonzero(sa < 0.03)
    assert 100 < K.size <= fl.NEAR_ROWS  # 468 on this field
    Z = gradients(K)
    np.testing.assert_allclose(x1, completed(Z), rtol=0, atol=1e-10)
    q = lambda v: 0.5 * v @ (H @ v) - b @ v  # noqa: E731
    assert q(x1) <= q(x)  # the model's value does not rise
    # the residual of the solve has no part left along these gradients
    assert np.linalg.norm(Z @ (b - H @ x1)) < 1e-9 * np.linalg.norm(Z @ (b - H @ x))
    # at most NEAR_ROWS simplices, the smallest slacks first
    monkeypatch.setattr(fl, 'NEAR_ROWS', 5)
    few = np.sort(K[np.argsort(sa[K], kind='stable')[:5]])
    np.testing.assert_allclose(
        real(Hd, cols, b, x, F, tv, gr, sa, 0.03), completed(gradients(few)), rtol=0, atol=1e-10
    )
    # no simplex below the value: the solution itself comes back
    assert real(Hd, cols, b, x, F, tv, gr, sa, 0.0) is x

    def gives_up(*args, **kwargs):
        raise np.linalg.LinAlgError('SVD did not converge')

    # LAPACK gives up: the solution itself comes back, and stderr says so
    monkeypatch.setattr(np.linalg, 'lstsq', gives_up)
    capsys.readouterr()
    assert real(Hd, cols, b, x, F, tv, gr, sa, 0.03) is x
    assert 'near: the dense solve failed (SVD did not converge)' in capsys.readouterr().err


@compiled_only
def test_the_wide_form_puts_simplices_from_outside_the_range_into_the_system(monkeypatch):
    phi = _folded_volume()
    short = dict(mus=(0.05,), max_newton=4, log=None)
    plain = fl.fsp_local(phi, **short)
    seen, real = [], fl.assemble_slots

    def spy(mesh, u, tv, kind, gr, w1, d2, F, rF):
        seen.append((w1.copy(), d2.copy(), mesh.vols(u, tv, kind) - fl.TAU, tv.copy()))
        return real(mesh, u, tv, kind, gr, w1, d2, F, rF)

    monkeypatch.setattr(fl, 'assemble_slots', spy)
    assert np.array_equal(fl.fsp_local(phi, wide=0, **short), plain)
    w1, d2, s, tv = seen[0]
    assert (s < fl.Mesh3.s_hat).all() and (w1 != 0).all()  # the barrier's own range only
    seen.clear()
    found, real_widen = [], fl.widen

    def spy_widen(mesh, *args):
        ex, w = real_widen(mesh, *args)
        found.append((mesh.simplices(ex)[0], w.copy()))
        return ex, w

    monkeypatch.setattr(fl, 'widen', spy_widen)
    out = fl.fsp_local(phi, wide=2, **short)
    assert all_vols(out).min() > fl.TAU
    assert not np.array_equal(out, plain)
    w1, d2, s, tv = seen[0]
    n_in = int((s < fl.Mesh3.s_hat).sum())
    assert n_in > 0 and s.size - n_in > 50
    assert (s[:n_in] < fl.Mesh3.s_hat).all()  # the barrier's simplices first, then the others
    assert (w1[:n_in] != 0).all() and (w1[n_in:] == 0).all()  # no barrier force out of its range
    assert (d2 > 0).all()  # a weight in the matrix for every one of them
    tv_ex, w_ex = found[0]  # the scan's simplices and weights: the rows after n_in, in its order
    assert np.array_equal(tv[n_in:], tv_ex) and np.array_equal(d2[n_in:], w_ex)


def _counted(phi, **kw):
    last = []
    out = fl.fsp_local(phi, log=None, on_level=lambda m, f, w, s: last.append(dict(s)), **kw)
    return out, last[-1]


def test_a_held_region_is_free_again_at_the_next_level():
    phi = _folded_volume()
    one, stat1 = _counted(phi, mus=(0.05,), hold=1e9)
    two, _ = _counted(phi, mus=(0.05, 0.05), hold=1e9)
    assert stat1['newton'] <= 6  # every region is held after its first step
    assert all_vols(one).min() > fl.TAU and all_vols(two).min() > fl.TAU
    assert not np.array_equal(one, two)  # the second level moved what the first had held
    assert _counted(phi, mus=(0.05,), hold=0)[1]['newton'] > 6


def test_hold_keeps_a_callers_fixed_vertices_fixed():
    phi = _folded_volume()
    part = fl.fsp_local(phi, mus=(0.05,), max_newton=3, hold=0, log=None)
    fixed = np.ones(phi.shape[1:], dtype=bool)
    fixed[4:10] = False
    before = fixed.copy()
    out = fl.fsp_local(phi, init=part, fixed=fixed, hold=1e9, log=None)
    assert np.array_equal(out[:, fixed], part[:, fixed])
    assert all_vols(out).min() > fl.TAU
    assert np.array_equal(fixed, before)


def test_the_default_hold_costs_no_distance():
    phi = _folded_volume()
    a, sa = _counted(phi, hold=0)
    b, sb = _counted(phi)
    assert all_vols(a).min() > fl.TAU and all_vols(b).min() > fl.TAU
    assert np.linalg.norm(b - phi) <= 1.001 * np.linalg.norm(a - phi)
    assert sb['newton'] <= sa['newton']


def test_hold_reaches_the_slab_solves_and_the_command_line(monkeypatch, tmp_path):
    phi = _folded_volume()
    kw = dict(mus=(0.05, 0.01, 0.002), log=None)
    held = fl.fsp_slabs(phi, 6, hold=1e9, **kw)
    assert not np.array_equal(held, fl.fsp_slabs(phi, 6, **kw))
    field, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'hold=1e9')
    assert np.array_equal(field, held)
    assert rec['opts'] == {'mus': [0.05, 0.01, 0.002], 'slab': 6, 'hold': 1e9}
    folder = tmp_path / 'b'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    args = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', 'hold=1e9']
    monkeypatch.setattr(sys, 'argv', [*args, f'out={folder / "out"}'])
    fl.main()
    want = fl.fsp_local(phi, mus=(0.05, 0.01), hold=1e9, log=None)
    assert np.array_equal(np.load(folder / 'out' / 'run.npy'), want)


def test_the_command_line_refuses_a_name_it_does_not_know(monkeypatch, tmp_path):
    phi = _folded_volume()
    folder = tmp_path / 'in'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    n = 0
    for bad in ('s_floor=0', 'max_newtn=5'):
        for extra in (['slab=6'], []):
            n += 1
            out = tmp_path / f'out{n}'
            argv = ['fsp_local.py', str(folder / 'in.npy'), 'run', *extra, bad, f'out={out}']
            monkeypatch.setattr(sys, 'argv', argv)
            with pytest.raises(SystemExit, match=f'unknown option {bad.split("=")[0]}='):
                fl.main()
            assert not out.exists() or not [
                p for p in out.iterdir() if p.suffix in ('.json', '.npy')
            ]
    usage = fl.__doc__.split('usage', 1)[1].split('numba is optional', 1)[0]
    names = set(re.findall(r'\[(\w+)=', usage))
    assert names and names <= fl.OPTIONS and 's_floor' not in fl.OPTIONS


@compiled_only
def test_wide_reaches_the_slab_solves_the_pool_and_the_command_line(monkeypatch, tmp_path):
    phi = _folded_volume()
    kw = dict(mus=(0.05, 0.01, 0.002), log=None)
    wide = fl.fsp_slabs(phi, 6, wide=2, **kw)
    assert all_vols(wide).min() > fl.TAU
    assert not np.array_equal(wide, fl.fsp_slabs(phi, 6, **kw))
    assert np.array_equal(wide, fl.fsp_slabs(phi, 6, wide=2, workers=2, **kw))
    field, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'wide=2')
    assert np.array_equal(field, wide)
    assert rec['opts'] == {'mus': [0.05, 0.01, 0.002], 'slab': 6, 'wide': 2.0}
    assert rec['settings']['wide'] == 2.0
    folder = tmp_path / 'b'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    args = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', 'wide=2']
    monkeypatch.setattr(sys, 'argv', [*args, f'out={folder / "out"}'])
    fl.main()
    want = fl.fsp_local(phi, mus=(0.05, 0.01), wide=2, log=None)
    assert np.array_equal(np.load(folder / 'out' / 'run.npy'), want)
    monkeypatch.setattr(sys, 'argv', [*args[:4], 'slab=6', 'wide=-1', f'out={tmp_path / "c"}'])
    with pytest.raises(SystemExit, match='wide must be 0 or more'):
        fl.main()


@compiled_only
def test_near_reaches_the_slab_solves_the_pool_and_the_command_line(monkeypatch, tmp_path):
    phi = _folded_volume()
    kw = dict(mus=(0.05, 0.01, 0.002), log=None)
    near = fl.fsp_slabs(phi, 6, near=0.03, **kw)
    assert all_vols(near).min() > fl.TAU
    plain = fl.fsp_slabs(phi, 6, **kw)
    assert not np.array_equal(near, plain)
    # the dense solve is LAPACK's: a pool and this process agree bit for bit on one thread only
    two = fl.fsp_slabs(phi, 6, near=0.03, workers=2, **kw)
    assert np.array_equal(two, fl.fsp_slabs(phi, 6, near=0.03, workers=3, **kw))
    assert all_vols(two).min() > fl.TAU and not np.array_equal(two, plain)
    field, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'near=0.03')
    assert np.array_equal(field, near)
    assert rec['opts'] == {'mus': [0.05, 0.01, 0.002], 'slab': 6, 'near': 0.03}
    assert rec['settings']['near'] == 0.03
    folder = tmp_path / 'b'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    args = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', 'near=0.03']
    monkeypatch.setattr(sys, 'argv', [*args, f'out={folder / "out"}'])
    fl.main()
    want = fl.fsp_local(phi, mus=(0.05, 0.01), near=0.03, log=None)
    assert np.array_equal(np.load(folder / 'out' / 'run.npy'), want)
    monkeypatch.setattr(sys, 'argv', [*args[:4], 'slab=6', 'near=-1', f'out={tmp_path / "c"}'])
    with pytest.raises(SystemExit, match='near must be 0 or more'):
        fl.main()


def test_smooth_keeps_constants_and_shape():
    phi = np.full((3, 4, 9, 11), 2.5)
    for size in fl.SIZES:
        out = fl.smooth(phi, size)
        assert out.shape == phi.shape and out.dtype == np.float64
        np.testing.assert_allclose(out, 2.5, rtol=0, atol=1e-12)
    rough = np.random.default_rng(5).normal(size=(2, 12, 13))
    assert fl.smooth(rough, 5).std() < 0.5 * rough.std()


def _both_starts(phi):
    """For each start: the final field, and the distance to the input right after the start."""
    res = {}
    for start in ('identity', 'multiscale'):
        after = {}

        def on_level(mu, out, wall, stat, after=after):
            after.setdefault(mu, float(np.linalg.norm(out - phi)))

        out = fl.fsp_local(phi, start=start, log=None, on_level=on_level)
        res[start] = (out, after['inflate'])
    return res


def _check_multiscale(phi):
    res = _both_starts(phi)
    out, after = res['multiscale']
    assert all_vols(out).min() > fl.TAU
    assert after < 0.2 * res['identity'][1]
    assert np.linalg.norm(out - phi) < 1.05 * np.linalg.norm(res['identity'][0] - phi)


def test_multiscale_start_is_close_before_newton_on_shifted_and_sheared_folds():
    shift = np.array([30.0, -20.0])[:, None, None]
    y, x = np.mgrid[0:40, 0:40].astype(float)
    _check_multiscale(swirl() + shift)  # measured after the start: 36 against 503
    _check_multiscale(bump() + np.stack([0.4 * x, -0.3 * y]))  # 5.5 against 265


def test_multiscale_start_in_3d():
    shift = np.array([5.0, 30.0, -20.0])[:, None, None, None]
    _check_multiscale(
        np.random.default_rng(7).normal(0, 0.6, (3, 8, 9, 10)) + shift
    )  # 15.7 against 898


def test_multiscale_start_leaves_the_far_field_on_the_input():
    phi = bump()
    out = fl.fsp_local(phi, start='multiscale', log=None)
    y, x = np.mgrid[0:40, 0:40]
    far = np.hypot(y - 19.5, x - 19.5) > 15
    np.testing.assert_allclose(out[:, far], phi[:, far], rtol=0, atol=1e-13)
    assert all_vols(out).min() > fl.TAU


def test_unknown_start_is_refused():
    with pytest.raises(ValueError):
        fl.fsp_local(bump(12, sig=1.5), start='nearest', log=None)


@pytest.mark.parametrize('mesh', [fl.Mesh2((4, 5)), fl.Mesh3((3, 3, 4))])
def test_chunked_curvature_equals_one_chunk(mesh):
    rng = np.random.default_rng(6)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    k = mesh.dim
    w1 = -rng.uniform(0.1, 5.0, mesh.n_simp)  # b'(s) is negative inside the barrier's support
    cm = (k * tv[:, :, None] + np.arange(k)[None, None, :]).reshape(mesh.n_simp, -1)
    fi = np.arange(mesh.nv * mesh.dim)
    one = fl.curvature(mesh, U, tv, kind, w1, cm, fi, k * mesh.n, chunk=10**9).toarray()
    many = fl.curvature(mesh, U, tv, kind, w1, cm, fi, k * mesh.n, chunk=7).toarray()
    np.testing.assert_allclose(many, one, rtol=0, atol=1e-12)
    np.testing.assert_allclose(one, one.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(0.5 * (one + one.T)).min() > -1e-10 and np.abs(one).max() > 0


def test_census_matches_the_direct_formulas():
    import fsp_probe as fp

    rng = np.random.default_rng(8)
    a = rng.normal(0, 0.2, (3, 6, 7, 8))
    b = a.copy()
    b[:, 2:4, 3:5, 1:6] += rng.normal(0, 0.4, (3, 2, 2, 5))
    got = fp.census(a, b, z_chunk=2)
    move = b - a
    d = np.linalg.norm(move, axis=0)
    want = dict(
        l2=np.linalg.norm(move.ravel()), l1=np.abs(move).sum(), move_med=np.median(d),
        move_p95=np.percentile(d, 95), move_max=d.max(), frac_unmoved=(d == 0).mean(),
        frac_gt_1e3=(d > 1e-3).mean(), frac_gt_0p1=(d > 0.1).mean(), frac_gt_0p5=(d > 0.5).mean(),
        frac_gt_1=(d > 1.0).mean(),
    )  # fmt: skip
    for key, val in want.items():
        assert got[key] == pytest.approx(val, rel=1e-12, abs=1e-15), key
    assert got == pytest.approx(fp.census(a, b), rel=1e-12, abs=1e-15)
    assert {'folds', 'below_zero', 'floor', 'min_vol'} <= set(got)


def test_best_diagonal_minimum_is_at_least_the_fixed_minimum():
    """What the skipped floor count rests on: per cell, the best of the four main diagonals
    is at least the fixed decomposition's smallest volume (one of the four), to rounding."""
    from dvfopt.jacobian.tetrahedron_sign import best_diagonal_min_volume, six_tet_min_volume_3d

    rng = np.random.default_rng(40)
    for sigma in (0.05, 0.3, 0.8):
        phi = rng.normal(0, sigma, (3, 6, 7, 8))
        best, _ = best_diagonal_min_volume(phi)
        assert (best >= six_tet_min_volume_3d(phi) - 1e-12).all(), sigma


def test_census_skips_the_floor_count_only_above_the_guard(monkeypatch):
    import fsp_probe as fp

    calls = []
    real = fp.n_neg_best_diagonal

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(fp, 'n_neg_best_diagonal', counted)
    z, y, x = np.meshgrid(np.arange(5.0), np.arange(6.0), np.arange(7.0), indexing='ij')

    def scaled(vol):  # every coordinate times s: every tetrahedron has the volume vol
        s = (6.0 * vol) ** (1.0 / 3.0)
        return (s - 1.0) * np.stack([z, y, x])

    cases = ((1.0 / 6.0, 0), (fp.THR + 2e-6, 0), (fp.THR + 5e-7, 1), (fp.THR - 1e-4, 1))
    for vol, n_calls in cases:
        calls.clear()
        phi = scaled(vol)
        got = fp.census(phi, phi)
        assert len(calls) == n_calls, vol
        assert got['floor'] == real(phi, fp.THR), vol
        assert got['min_vol'] == pytest.approx(vol, rel=1e-9), vol
    assert fp.census(scaled(fp.THR - 1e-4), scaled(fp.THR - 1e-4))['floor'] == 4 * 5 * 6
    rng = np.random.default_rng(41)
    folded = rng.normal(0, 0.8, (3, 5, 6, 7))
    calls.clear()
    got = fp.census(folded, folded, z_chunk=2)
    assert len(calls) == 1 and got['folds'] > 0
    assert got['floor'] == real(folded, fp.THR)


@pytest.mark.parametrize('mesh', [fl.Mesh2((7, 9)), fl.Mesh3((4, 5, 6))])
def test_regions_equal_the_all_pairs_components(mesh):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(11)
    for frac in (0.1, 0.3, 0.6):
        A = np.flatnonzero(rng.random(mesh.n) < frac)
        assert A.size > 0
        tv_m, _ = mesh.simplices(mesh.touching(A))
        la = np.full(mesh.n, -1, dtype=np.int64)
        la[A] = np.arange(A.size)
        tl = la[tv_m]
        ei = np.concatenate([tl[:, i] for i, j in mesh.pairs])
        ej = np.concatenate([tl[:, j] for i, j in mesh.pairs])
        ok = (ei >= 0) & (ej >= 0)
        adj = coo_matrix(
            (np.ones(int(ok.sum()), dtype=np.int8), (ei[ok], ej[ok])), shape=(A.size, A.size)
        )
        ncomp, vlab = connected_components(adj, directed=False)
        got_n, got_v, got_t = fl.regions(mesh.n, A, tv_m)
        assert got_n == ncomp
        np.testing.assert_array_equal(got_v, vlab)
        np.testing.assert_array_equal(got_t, vlab[tl.max(1)])


def test_low_slack_scan_equals_flatnonzero():
    rng = np.random.default_rng(12)
    vol = rng.uniform(0.0, 0.2, 1001)
    want = np.flatnonzero(vol - fl.TAU < 0.05)
    for chunk in (1, 7, 1000, 1001, 10**9):
        got = fl.low_slack(vol, 0.05, chunk=chunk)
        np.testing.assert_array_equal(got, want)
        assert got.dtype == want.dtype


@pytest.mark.parametrize('mesh', [fl.Mesh2((5, 6)), fl.Mesh3((3, 4, 5))])
def test_chunked_volumes_equal_one_call(mesh):
    rng = np.random.default_rng(13)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    want = mesh.vols(U, tv, kind)
    np.testing.assert_array_equal(
        fl.vols_into(mesh, U, tv, kind, np.empty(mesh.n_simp), chunk=7), want
    )
    rows = np.flatnonzero(rng.random(mesh.n_simp) < 0.3)
    out = np.full(mesh.n_simp, -7.0)
    fl.vols_into(mesh, U, tv, kind, out, rows=rows, chunk=5)
    np.testing.assert_array_equal(out[rows], want[rows])
    untouched = np.setdiff1d(np.arange(mesh.n_simp), rows)
    np.testing.assert_array_equal(out[untouched], -7.0)


def _folded_volume(shape=(3, 14, 9, 10), seed=7):
    return np.random.default_rng(seed).normal(0, 0.6, shape)


@compiled_only
def test_compiled_volumes_are_the_numpy_volumes_bit_for_bit(monkeypatch):
    rng = np.random.default_rng(21)
    mesh = fl.Mesh3((6, 7, 8))
    U = rng.normal(0, 0.3, (mesh.n, 3))
    ids_all = np.arange(mesh.n_simp)
    tv, kind = mesh.simplices(ids_all)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = fl.vols_into(mesh, U, tv, kind, np.empty(mesh.n_simp))
    third = np.flatnonzero(rng.random(mesh.n_simp) < 0.33)
    rest = np.setdiff1d(ids_all, third)
    np.testing.assert_array_equal(fl.vols_into(mesh, U, tv, kind, np.empty(mesh.n_simp)), want)
    out = np.full(mesh.n_simp, -7.0)
    fl.vols_into(mesh, U, tv, kind, out, rows=third)
    np.testing.assert_array_equal(out[third], want[third])
    np.testing.assert_array_equal(out[rest], -7.0)
    np.testing.assert_array_equal(fl.vols_ids_into(mesh, U, ids_all, np.empty(mesh.n_simp)), want)
    out = np.full(mesh.n_simp, -7.0)
    fl.vols_ids_into(mesh, U, rng.permutation(third), out)
    np.testing.assert_array_equal(out[third], want[third])
    np.testing.assert_array_equal(out[rest], -7.0)


@compiled_only
def test_the_gradient_kernel_is_the_numpy_gradient_bit_for_bit():
    rng = np.random.default_rng(23)
    mesh = fl.Mesh3((5, 6, 7))
    U = rng.normal(0, 0.3, (mesh.n, 3))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    want = mesh.vols_grads(U, tv, kind)[1]
    g = np.empty((4, 3))
    for t in range(mesh.n_simp):
        fl._tet_grad(U, *tv[t], kind[t], fl.EDGE0, fl.SIGN, g)
        np.testing.assert_array_equal(g, want[t])


def _wide_case(held):
    """The state of the solver three Newton steps into a first level, with a fraction `held`
    of the vertices settled and as many fixed: mesh, u, u_in, the volumes by id, settled,
    fixed, the active simplices (ids, vertices, kinds) and the vertices off the input."""
    phi = _folded_volume()
    out = fl.fsp_local(phi, mus=(0.05,), max_newton=3, log=None)
    mesh = fl.Mesh3(phi.shape[1:])
    u, u_in = out.reshape(3, -1).T.copy(), phi.reshape(3, -1).T.copy()
    vol = fl.vols_ids_into(mesh, u, np.arange(mesh.n_simp), np.empty(mesh.n_simp))
    rng = np.random.default_rng(31)
    settled, fixed = rng.random(mesh.n) < held, rng.random(mesh.n) < held
    act = fl.low_slack(vol, mesh.s_hat)
    tv, kind = mesh.simplices(act)
    live = ~(settled | fixed)[tv].all(1)
    return mesh, u, u_in, vol, settled, fixed, act[live], tv[live], kind[live], (u != u_in).any(1)


@compiled_only
@pytest.mark.parametrize('held', [0.0, 0.1])
def test_the_wide_scan_is_the_plain_numpy_scan_bit_for_bit(held):
    mesh, u, u_in, vol, settled, fixed, act, tv, kind, off = _wide_case(held)
    s_hat, kap, theta = mesh.s_hat, 0.05 / mesh.s_hat**2, 2.0
    # the gradient of the merit on the vertices that move, in plain NumPy
    w1 = kap * fl.bar1(vol[act] - fl.TAU, s_hat)
    f = w1[:, None, None] * mesh.vols_grads(u, tv, kind)[1]
    want = u - u_in
    for c in range(3):
        want[:, c] += np.bincount(tv.ravel(), weights=f[:, :, c].ravel(), minlength=mesh.n)
    want[fixed | settled] = 0.0  # a settled vertex does not move: it is not an unknown
    G, cand = np.zeros((mesh.n, 3)), np.zeros(mesh.n, dtype=bool)
    fl._wide_grad(u, u_in, off, tv, kind, w1, settled, fixed, fl.EDGE0, fl.SIGN, G, cand)
    np.testing.assert_allclose(G, want, rtol=1e-12, atol=1e-12)
    assert cand.any() and not G[~cand].any()
    # the scan of every simplex outside the range, in plain NumPy on the same G
    tid = np.flatnonzero(~(vol - fl.TAU < s_hat))
    tva, ka = mesh.simplices(tid)
    ga = mesh.vols_grads(u, tva, ka)[1]
    q = sum(fl._dot3(ga[:, i], G[tva[:, i]]) for i in range(4))
    gg = sum(fl._dot3(ga[:, i], ga[:, i]) for i in range(4))
    s = vol[tid] - fl.TAU
    sel = (q > theta * s) & ~(settled | fixed)[tva].all(1)
    assert sel.sum() > 50
    ids, ws = fl._wide_scan(
        u, G, vol, cand, settled, fixed, theta, s_hat, fl.TAU, *mesh.shape, mesh.tet_off, fl.EDGE0, fl.SIGN
    )  # fmt: skip
    np.testing.assert_array_equal(ids, tid[sel])
    np.testing.assert_array_equal(ws, (q[sel] / (theta * s[sel]) - 1.0) / gg[sel])
    # what the weight means: alone in the Newton model, I + w g g^T, the simplex gives up
    # theta times its slack at the full step
    np.testing.assert_allclose(q[sel] / (1.0 + ws * gg[sel]), theta * s[sel], rtol=1e-12)
    # and the solver's own call returns the same
    ids2, ws2 = fl.widen(mesh, u, u_in, vol, off, act, tv, kind, kap, s_hat, theta, settled, fixed)
    np.testing.assert_array_equal(ids2, ids)
    np.testing.assert_array_equal(ws2, ws)


@pytest.mark.parametrize('mesh', [fl.Mesh3((3, 4, 5)), fl.Mesh2((5, 6))])
def test_volumes_by_id_without_the_compiled_kernel(monkeypatch, mesh):
    monkeypatch.setattr(fl, 'COMPILED', False)
    rng = np.random.default_rng(22)
    U = rng.normal(0, 0.3, (mesh.n, mesh.dim))
    ids = rng.permutation(np.flatnonzero(rng.random(mesh.n_simp) < 0.4))
    out = np.full(mesh.n_simp, -7.0)
    fl.vols_ids_into(mesh, U, ids, out)
    np.testing.assert_array_equal(out[ids], mesh.vols(U, *mesh.simplices(ids)))
    np.testing.assert_array_equal(np.delete(out, ids), -7.0)


@compiled_only
def test_the_start_is_the_same_with_and_without_the_compiled_kernels(monkeypatch):
    phi = _folded_volume()
    runs = (
        lambda: fl.fsp_local(phi, mus=(), log=None),
        lambda: fl.fsp_local(phi, mus=(), start='multiscale', log=None),
    )
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = [run() for run in runs]
    for run, w in zip(runs, want):
        np.testing.assert_array_equal(run(), w)


@compiled_only
@pytest.mark.parametrize(
    'phi', [_folded_volume(), np.random.default_rng(3).normal(0, 2.5, (3, 6, 7, 8))]
)
def test_the_compiled_start_loop_is_the_numpy_loop(monkeypatch, phi):
    assert hasattr(fl, '_inflate_loop')

    def start():
        mesh = fl.Mesh3(phi.shape[1:])
        u_in = phi.reshape(3, mesh.n).T.copy()
        u = np.zeros_like(u_in)
        vol = np.full(mesh.n_simp, mesh.rest)
        p1 = fl.inflate(mesh, u, 0.5 * u_in, vol, 0.5 * mesh.s_hat)
        # a second inflation from a state that is not the identity, as the multiscale start does
        p2 = fl.inflate(mesh, u, u_in, vol, 0.5 * mesh.s_hat)
        return u, vol, p1, p2, u_in

    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = start()
    got = start()
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    assert got[2:4] == want[2:4]
    assert (np.abs(got[0] - got[4]).max(1) > 0).any()  # a vertex was held back: the loop halved
    if phi.shape[1] == 14:
        assert got[3] >= 2  # rounds over all simplices and over the touched cells both ran


@compiled_only
def test_the_block_product_is_scipys_csr_product():
    A = (
        sp.random(1200, 1200, density=0.02, random_state=np.random.default_rng(1), format='csr')
        * 1e3
    )
    A = (A + A.T + 5 * sp.identity(1200)).tocsr()
    blk = np.arange(1.0, 10.0).reshape(3, 3)
    B = sp.kron(
        sp.random(400, 400, density=0.03, random_state=np.random.default_rng(2), format='csr')
        + sp.identity(400),
        blk,
    ).tocsr()
    rng = np.random.default_rng(4)
    x = rng.standard_normal(1200) * 10.0 ** rng.integers(-8, 8, 1200)
    for M in (A, B):
        M.sum_duplicates()
        M.sort_indices()
        blocks = M.tobsr(blocksize=(3, 3))
        blocks.sort_indices()
        y = np.empty(1200)
        fl._bsr3_matvec(blocks.indptr, blocks.indices, blocks.data, x, y)
        np.testing.assert_array_equal(y, M @ x)
    assert not A.tobsr(blocksize=(3, 3)).has_sorted_indices  # the blocks that need the sort


@pytest.mark.parametrize('case', 'abc')
@compiled_only
def test_the_closed_form_curvature_equals_the_eigendecomposition(case):
    assert np.abs(fl.TQ.T @ fl.TQ - np.eye(3)).max() < 1e-14
    rng = np.random.default_rng(31)
    mesh = fl.Mesh3((6, 7, 8))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    if case == 'a':
        u, w1 = rng.normal(0, 0.3, (mesh.n, 3)), rng.normal(0, 2.0, mesh.n_simp)
    else:
        u, w1 = np.zeros((mesh.n, 3)), -np.ones(mesh.n_simp)
    if case == 'c':  # a 30-fold stretch along x: very different singular values
        u[:, 2] = 29.0 * (np.arange(mesh.n) % 8)
    H = w1[:, None, None] * mesh.vols_hess(u, tv, kind)
    w, Q = np.linalg.eigh(H)
    ref = (Q * np.maximum(w, 0.0)[:, None, :]) @ Q.transpose(0, 2, 1)
    got = np.empty_like(ref)
    fl._psd_curv(u, tv, kind, w1, got, fl.EDGE0, fl.SIGN, fl.TQ)
    rel = np.abs(got - ref).max(axis=(1, 2)) / (np.abs(ref).max(axis=(1, 2)) + 1e-300)
    print(f'closed form case {case}: largest relative difference {rel.max():.3e}')
    assert (
        np.abs(got - ref).max(axis=(1, 2)) <= 1e-12 * np.abs(ref).max(axis=(1, 2)) + 1e-300
    ).all()


@compiled_only
def test_the_compiled_curvature_gives_the_same_result_within_the_solvers_accuracy(monkeypatch):
    phi = _folded_volume()
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        a = fl.fsp_local(phi, log=None)
    b = fl.fsp_local(phi, log=None)
    assert all_vols(a).min() > fl.TAU and all_vols(b).min() > fl.TAU
    da, db = np.linalg.norm(a - phi), np.linalg.norm(b - phi)
    print(f'compiled vs NumPy: max |a-b| {np.abs(a - b).max():.3e}, distances {da!r} {db!r}')
    assert np.abs(a - b).max() < 2e-4  # measured 1.8e-5, ten times that
    assert abs(da - db) <= 1e-4 * da


def _slot_case(seed=41, shape=(5, 6, 7)):
    """A system for assemble_slots: every simplex of a small grid active, random weights; fixed
    are the plane z = 2, the vertices x = 3 above it, and a random fifth of the rest, so the
    free vertices form one region of about 67 vertices (z < 2) and regions of at most 36
    (z > 2, either side of x = 3). Returns the inputs and the sparse path's matrix and
    gradient on the free unknowns."""
    rng = np.random.default_rng(seed)
    mesh = fl.Mesh3(shape)
    u = rng.normal(0, 0.05, (mesh.n, 3))
    u_in = u + rng.normal(0, 0.3, (mesh.n, 3))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    m = mesh.n_simp
    _, gr = mesh.vols_grads(u, tv, kind)
    w1, d2 = -rng.uniform(0.1, 5.0, m), rng.uniform(0.1, 50.0, m)
    z, _y, x = np.unravel_index(np.arange(mesh.n), shape)
    fixed = (rng.random(mesh.n) < 0.2) | (z == 2) | ((z > 2) & (x == 3))
    F = np.flatnonzero(~fixed)
    cm = (3 * tv[:, :, None] + np.arange(3)[None, None, :]).reshape(m, -1)
    J = sp.csr_matrix(
        (gr.ravel(), (np.repeat(np.arange(m), 12), cm.ravel())), shape=(m, 3 * mesh.n)
    )
    P = fl.curvature(mesh, u, tv, kind, w1, cm, np.arange(12), 3 * mesh.n)
    H = (sp.identity(3 * mesh.n, format='csr') + J.T @ sp.diags(d2) @ J + P).tocsr()
    fr = np.flatnonzero(np.repeat(~fixed, 3))
    g = ((u - u_in).ravel() + J.T @ w1)[fr]
    return mesh, u, u_in, tv, kind, gr, w1, d2, F, H[fr][:, fr].tocsr(), g


@pytest.mark.parametrize('chunk', [None, 97])
@compiled_only
def test_the_slot_assembly_is_the_sparse_paths_matrix_to_rounding(monkeypatch, chunk):
    if chunk is not None:  # far fewer simplices than the case has: many chunks, t0 > 0
        monkeypatch.setattr(fl, 'HESS_CHUNK', chunk)
    mesh, u, u_in, tv, kind, gr, w1, d2, F, Href, gref = _slot_case()
    Hd, cols, g = fl.assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, (u - u_in)[F])
    dense = np.zeros(Href.shape)
    for r, s in zip(*np.nonzero(cols >= 0)):
        q = cols[r, s]
        dense[3 * r : 3 * r + 3, 3 * q : 3 * q + 3] = Hd[r, s]
    ref = Href.toarray()
    rel = np.abs(dense - ref).max() / np.abs(ref).max()
    print(f'slot matrix vs sparse path: largest relative difference {rel:.3e}')
    assert np.abs(dense - ref).max() <= 1e-12 * np.abs(ref).max()
    assert np.abs(g - gref).max() <= 1e-12 * np.abs(gref).max()
    assert not Hd[cols < 0].any()
    lf = np.full(mesh.n, -1)
    lf[F] = np.arange(F.size)
    a, b = lf[tv][:, :, None], lf[tv][:, None, :]
    a, b = np.broadcast_arrays(a, b)
    ok = (a >= 0) & (b >= 0)
    want = set(zip(a[ok].tolist(), b[ok].tolist()))
    r, s = np.nonzero(cols >= 0)
    assert set(zip(r.tolist(), cols[r, s].tolist())) == want
    for row in cols:
        used = row[row >= 0]
        assert (np.diff(used) > 0).all()
    assert (cols[:, 7] == np.arange(F.size)).all()


@compiled_only
def test_the_lengths_the_cubic_refuses_are_refused_by_the_direct_kernel():
    phi = _folded_volume()
    mesh = fl.Mesh3(phi.shape[1:])
    n = mesh.n
    u = fl.fsp_local(phi, mus=(), log=None).reshape(3, n).T.copy()  # a certified field
    rng = np.random.default_rng(5)
    A = np.sort(rng.choice(n, size=n // 3, replace=False))
    dA = 3.0 * rng.standard_normal((A.size, 3))  # far too long: most lengths are refused
    tid = mesh.touching(A)
    tv, kind = mesh.simplices(tid)
    ncomp, _vlab, tlab = fl.regions(n, A, tv)
    vol = fl.vols_into(mesh, u, tv, kind, np.empty(tid.size))
    s_old = vol - fl.TAU
    ut = u.copy()
    ut[A] = u[A] + dA
    halv = np.zeros(ncomp, dtype=np.int64)
    fl._refused_lengths(u, ut, tv, kind, tlab, s_old, fl.KEEP, fl.SKIP_MAX, fl.EDGE0, fl.SIGN, halv)
    assert halv.max() >= 3  # the test is about refused lengths
    for r in np.flatnonzero(halv):
        rows = np.flatnonzero(tlab == r)
        for j in range(int(halv[r])):
            ut[A] = u[A] + 0.5**j * dA
            s_new = fl.vols_into(mesh, ut, tv, kind, vol.copy(), rows=rows)[rows] - fl.TAU
            assert not (s_new >= fl.KEEP * s_old[rows]).all()
    still = np.zeros(ncomp, dtype=np.int64)
    fl._refused_lengths(u, u, tv, kind, tlab, s_old, fl.KEEP, fl.SKIP_MAX, fl.EDGE0, fl.SIGN, still)
    assert not still.any()  # nothing moves: nothing is refused
    ut[A] = u[A] + dA  # the full step again, now with one vertex that is not a number
    ut[A[0]] = np.nan
    with_nan = np.zeros(ncomp, dtype=np.int64)
    fl._refused_lengths(
        u, ut, tv, kind, tlab, s_old, fl.KEEP, fl.SKIP_MAX, fl.EDGE0, fl.SIGN, with_nan
    )
    assert (with_nan <= halv).all()  # its tetrahedra are left to the direct kernel: no count rises


@compiled_only
def test_skipping_refused_lengths_changes_no_field_and_no_counter(monkeypatch):
    phi = _folded_volume((3, 26, 9, 10))
    small = _folded_volume()
    seen = []

    def slabs():
        seen.clear()
        out = fl.fsp_slabs(
            phi,
            6,
            mus=(0.05, 0.01),
            log=None,
            on_level=lambda m, f, w, s: seen.append((m, dict(s))),
        )
        return out, list(seen)

    real, counts = fl._refused_lengths, []

    def counting(*a):
        real(*a)
        # the largest number of lengths a region skipped at this step
        counts.append(int(a[-1].max()))

    monkeypatch.setattr(fl, '_refused_lengths', counting)
    with_filter = slabs()
    in_slabs = sum(c > 0 for c in counts)
    one = fl.fsp_local(small, mus=(0.05, 0.01), log=None)
    # the filter skipped lengths in both runs (measured: at 44 of 72 steps, then at 11 of 17)
    assert in_slabs >= 10 and sum(c > 0 for c in counts) > in_slabs
    calls = []
    monkeypatch.setattr(fl, '_refused_lengths', lambda *a: calls.append(1))  # refuses nothing
    without = slabs()
    assert calls
    assert np.array_equal(with_filter[0], without[0])
    assert with_filter[1] == without[1]  # newton, cg, mg, trials, complete of every report
    assert np.array_equal(one, fl.fsp_local(small, mus=(0.05, 0.01), log=None))


@compiled_only
def test_skipping_refused_lengths_spares_direct_evaluations(monkeypatch):
    phi = _folded_volume()
    real, count = fl.vols_into, [0]

    def counting(mesh, U, tv, kind, out, rows=None, chunk=3_000_000):
        count[0] += (
            rows is not None
        )  # the passes after the first one of a step, and the refining trials
        return real(mesh, U, tv, kind, out, rows=rows, chunk=chunk)

    monkeypatch.setattr(fl, 'vols_into', counting)
    fl.fsp_local(phi, mus=(0.05,), log=None)
    spared = count[0]
    count[0] = 0
    monkeypatch.setattr(fl, '_refused_lengths', lambda *a: None)
    fl.fsp_local(phi, mus=(0.05,), log=None)
    assert spared < count[0]


def test_a_grid_without_cells_builds():
    assert fl.Mesh3((3, 1, 5)).n_simp == 0 and fl.Mesh3((3, 5, 1)).n_simp == 0
    assert fl.Mesh3((2, 2, 2)).slot_off.size == 15


@compiled_only
def test_solve_slots_is_solve_blocks():
    mesh, u, u_in, tv, kind, gr, w1, d2, F, Href, gref = _slot_case()
    Hd, cols, _g = fl.assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, (u - u_in)[F])
    rhs = np.random.default_rng(42).standard_normal(3 * F.size)
    for small in (0, 120, 10**9):
        want, ws, wb = fl.solve_blocks(Href, rhs, small, 5000, 1e-13, dict(cg=0), 3)
        stat = dict(cg=0)
        got, gs, gb = fl.solve_slots(Hd, cols, rhs, small, 5000, 1e-13, stat)
        assert (gs, gb) == (ws, wb)
        assert gs + gb == F.size
        assert np.abs(got - want).max() <= 1e-8 * np.abs(want).max()
        assert (stat['cg'] > 0) == (gb > 0)
        if small == 120:
            assert gs > 0 and gb > 0


@compiled_only
def test_the_compiled_cg_is_scipys_cg():
    rng = np.random.default_rng(51)
    n = 600
    G = sp.random(n, n, density=0.01, random_state=rng, format='csr')
    M = (G @ G.T + sp.identity(n)).tocsr()
    M.sum_duplicates()
    M.sort_indices()
    blocks = M.tobsr(blocksize=(3, 3))
    blocks.sort_indices()
    dinv = 1.0 / M.diagonal()
    b = rng.standard_normal(n)
    args = (blocks.indptr, blocks.indices, blocks.data, dinv, b)
    for k in (1, 5, 20):
        want, _ = fl.spla.cg(M, b, rtol=1e-30, maxiter=k, M=sp.diags(dinv))
        got, its = fl._pcg(*args, 1e-30, k)
        assert its == k
        assert np.abs(got - want).max() <= 1e-12 * np.abs(want).max()
    count = [0]
    want, _ = fl.spla.cg(
        M, b, rtol=1e-8, maxiter=10_000, M=sp.diags(dinv),
        callback=lambda _xk: count.__setitem__(0, count[0] + 1),
    )  # fmt: skip
    got, its = fl._pcg(*args, 1e-8, 10_000)
    assert its == count[0]
    # both stop at |r| < 1e-8 |b|, and the smallest eigenvalue of M is at least 1, so the two
    # solutions differ by at most |r1| + |r2|; the 1, 5 and 20 iteration cases pin the algorithm
    assert np.linalg.norm(b - M @ got) <= 1.01e-8 * np.linalg.norm(b)
    assert np.linalg.norm(b - M @ want) <= 1.01e-8 * np.linalg.norm(b)
    assert np.linalg.norm(got - want) <= 2.02e-8 * np.linalg.norm(b)
    got, its = fl._pcg(blocks.indptr, blocks.indices, blocks.data, dinv, np.zeros(n), 1e-4, 50)
    assert its == 0 and not got.any()
    got, its = fl._pcg(*args, 1e-8, 0)
    assert its == 0 and not got.any()


@compiled_only
def test_a_breakdown_of_the_compiled_cg_gives_nan_and_does_not_raise():
    indptr = np.array([0, 1, 2])
    indices = np.array([0, 1])
    data = np.stack([np.eye(3), np.eye(3)])
    dinv = np.ones(6)
    b = np.arange(1.0, 7.0)
    x, its = fl._pcg(indptr, indices, data, dinv, b, 1e-4, 50)
    assert its == 1 and np.array_equal(x, b)
    x, its = fl._pcg(indptr, indices, data, dinv, b, 0.0, 50)
    assert its == 50 and np.isnan(x).any()


def test_cg_max_must_be_a_count():
    for bad in (None, -1):
        with pytest.raises(ValueError):
            fl.fsp_local(bump(12, sig=1.5), cg_max=bad, log=None)


@compiled_only
def test_the_compiled_3d_path_solves_with_the_compiled_cg(monkeypatch):
    phi = _folded_volume()
    calls = []
    real = fl.spla.cg

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(fl.spla, 'cg', spy)

    def run():
        last = []
        fl.fsp_local(
            phi, mus=(0.05,), max_newton=4, small=30, log=None,
            on_level=lambda m, f, w, s: last.append(dict(s)),
        )  # fmt: skip
        return last[-1]

    assert run()['cg'] > 0
    assert not calls
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        run()
    assert calls


@compiled_only
def test_the_compiled_3d_path_does_not_use_the_sparse_path(monkeypatch):
    phi = _folded_volume()
    calls = []

    def spy(name):
        real = getattr(fl, name)

        def wrapper(*a, **kw):
            calls.append(name)
            return real(*a, **kw)

        monkeypatch.setattr(fl, name, wrapper)

    spy('curvature')
    spy('solve_blocks')
    fl.fsp_local(phi, mus=(0.05,), max_newton=3, log=None)
    assert not calls
    phi2 = phi.copy()
    phi2[0] = 0
    fl.fsp_local(phi2, mus=(0.05,), max_newton=3, log=None, inplane=True)
    assert calls
    calls.clear()
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        fl.fsp_local(phi, mus=(0.05,), max_newton=3, log=None)
    assert calls


def _block_case():
    """The matrix of _slot_case on its free vertices in block storage, with the grid
    coordinates of its rows and its dense form."""
    mesh, u, u_in, tv, kind, gr, w1, d2, F, Href, _g = _slot_case()
    Hd, cols, _ = fl.assemble_slots(mesh, u, tv, kind, gr, w1, d2, F, (u - u_in)[F])
    rr, ss = np.nonzero(cols >= 0)
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rr, minlength=F.size))))
    indices, data = cols[rr, ss], np.ascontiguousarray(Hd[rr, ss])
    z, y, x = (c.astype(np.int64) for c in np.unravel_index(F, mesh.shape))
    return mesh, F, Hd, cols, indptr, indices, data, z, y, x, Href.toarray()


def _dense_of(lv):
    nb = lv['indptr'].size - 1
    return sp.bsr_matrix(
        (lv['data'], lv['indices'], lv['indptr']), shape=(3 * nb, 3 * nb)
    ).toarray()


@compiled_only
def test_the_box_hierarchy_is_galerkin(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    assert len(levels) >= 3
    assert [lv['agg'] is None for lv in levels] == [False] * (len(levels) - 1) + [True]
    assert np.abs(_dense_of(levels[0]) - dense).max() <= 1e-12 * np.abs(dense).max()
    for lv, nxt in zip(levels[:-1], levels[1:]):
        A, A2 = _dense_of(lv), _dense_of(nxt)
        P = np.kron(np.eye(lv['nc'])[lv['agg']], np.eye(3))
        assert P.shape == (A.shape[0], A2.shape[0])
        assert np.abs(A2 - P.T @ A @ P).max() <= 1e-12 * np.abs(A).max()


@compiled_only
def test_a_v_cycle_is_symmetric_and_positive(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    rng = np.random.default_rng(61)
    a, b = rng.standard_normal(dense.shape[0]), rng.standard_normal(dense.shape[0])

    def M(v):
        return fl._mg_cycle(levels, 0, v)

    assert abs(a @ M(b) - b @ M(a)) <= 1e-10 * abs(a @ M(b))
    assert a @ M(a) > 0


@compiled_only
def test_cg_with_the_v_cycle_reaches_the_solution(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    b = np.random.default_rng(62).standard_normal(dense.shape[0])
    want = np.linalg.solve(dense, b)

    def err(k):
        e = fl._mg_pcg(levels, b, k)[0] - want
        return e @ dense @ e

    assert err(1) > err(3) > err(10)
    x40, its = fl._mg_pcg(levels, b, 40)
    assert its <= 40
    assert np.linalg.norm(dense @ x40 - b) <= 1e-8 * np.linalg.norm(b)
    x0, its0 = fl._mg_pcg(levels, np.zeros_like(b), 5)
    assert not x0.any() and its0 == 0


@compiled_only
def test_the_multigrid_cg_ends_on_a_breakdown_without_raising(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    n = dense.shape[0]
    b = np.zeros(n)
    b[0] = 1.0
    e = np.zeros(n)
    e[3] = 1.0
    monkeypatch.setattr(fl, '_mg_cycle', lambda levels, li, r: e.copy())
    x, its = fl._mg_pcg(levels, b, 5)
    assert its == 0 and not x.any()


@compiled_only
def test_the_multigrid_cg_takes_tiny_right_hand_sides(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    b0 = np.random.default_rng(1).standard_normal(dense.shape[0])
    for e in range(150, 171):
        x, its = fl._mg_pcg(levels, b0 * 10.0**-e, 12)
        assert np.isfinite(x).all()
        assert 0 <= its <= 12


@compiled_only
def test_the_coarse_correction_earns_its_place(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    _mesh, _F, _Hd, _cols, indptr, indices, data, z, y, x, dense = _block_case()
    levels = fl._mg_build(indptr, indices, data, z, y, x)
    b = np.random.default_rng(62).standard_normal(dense.shape[0])
    want = np.linalg.solve(dense, b)

    def err(k):
        e = fl._mg_pcg(levels, b, k)[0] - want
        return e @ dense @ e

    real = err(5)
    with monkeypatch.context() as m:
        m.setattr(fl, '_prolong_add', lambda agg, xc, x: None)
        without = err(5)
    assert real * 10 <= without


@compiled_only
def test_solve_slots_with_the_multigrid(monkeypatch):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    mesh, F, Hd, cols, _ip, _ind, _dat, _z, _y, _x, dense = _block_case()
    rhs = np.random.default_rng(42).standard_normal(3 * F.size)
    want = np.linalg.solve(dense, rhs)
    coords = (F, mesh.shape)
    stat = dict(cg=0, mg=0)
    got, gs, gb = fl.solve_slots(Hd, cols, rhs, 0, 200, 1e-4, stat, 40, 0, coords)
    assert gs == 0 and stat['cg'] == 0 and 0 < stat['mg'] <= 40
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max()
    stat = dict(cg=0, mg=0)
    got, gs, gb = fl.solve_slots(Hd, cols, rhs, 120, 200, 1e-4, stat, 40, 0, coords)
    assert gs > 0 and gb > 0 and stat['mg'] > 0
    assert np.abs(got - want).max() <= 1e-6 * np.abs(want).max()
    plain = fl.solve_slots(Hd, cols, rhs, 0, 200, 1e-4, dict(cg=0))[0]
    stat = dict(cg=0, mg=0)
    got = fl.solve_slots(Hd, cols, rhs, 0, 200, 1e-4, stat, 40, 3 * F.size + 1, coords)[0]
    assert np.array_equal(got, plain) and stat['mg'] == 0 and stat['cg'] > 0


@compiled_only
def test_a_failed_multigrid_set_up_takes_the_diagonal_cg(monkeypatch, capsys):
    monkeypatch.setattr(fl, 'MG_COARSEST', 20)
    mesh, F, Hd, cols, _ip, _ind, _dat, _z, _y, _x, _dense = _block_case()
    rhs = np.random.default_rng(42).standard_normal(3 * F.size)
    plain = fl.solve_slots(Hd, cols, rhs, 0, 200, 1e-4, dict(cg=0))[0]

    def boom(*a):
        raise np.linalg.LinAlgError('boom')

    monkeypatch.setattr(fl, '_mg_build', boom)
    stat = dict(cg=0, mg=0)
    got = fl.solve_slots(Hd, cols, rhs, 0, 200, 1e-4, stat, 40, 0, (F, mesh.shape))[0]
    assert np.array_equal(got, plain) and stat['mg'] == 0 and stat['cg'] > 0
    assert (
        'multigrid set-up failed (boom): the diagonal CG for this solve' in capsys.readouterr().err
    )


@compiled_only
def test_the_hierarchy_refuses_rows_that_share_no_box():
    def rows(nb):
        z = y = np.zeros(nb, dtype=np.int64)
        return (
            np.arange(nb + 1),
            np.arange(nb),
            np.tile(np.eye(3), (nb, 1, 1)),
            z,
            y,
            2 * np.arange(nb, dtype=np.int64),
        )

    with pytest.raises(np.linalg.LinAlgError):
        fl._mg_build(*rows(4 * fl.MG_COARSEST + 1))
    levels = fl._mg_build(*rows(5))
    assert len(levels) == 1 and levels[0]['agg'] is None


def test_mg_is_refused_where_it_does_not_exist(monkeypatch):
    with pytest.raises(ValueError):
        fl.fsp_local(bump(12, sig=1.5), mg=3, log=None)
    phi = _folded_volume()
    phi2 = phi.copy()
    phi2[0] = 0
    with pytest.raises(ValueError):
        fl.fsp_local(phi2, inplane=True, mg=3, log=None)
    with pytest.raises(ValueError):
        fl.fsp_local(phi, mg=-1, log=None)
    with pytest.raises(ValueError):
        fl.fsp_local(phi, mg_min=-1, log=None)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        with pytest.raises(ValueError):
            fl.fsp_local(phi, mg=3, log=None)
    fl.fsp_local(bump(12, sig=1.5), mg=0, log=None)


@compiled_only
def test_mg_reaches_fsp_local_the_slabs_and_the_pool():
    seen = []

    def level_stats(m, f, w, s):
        if m != 'inflate':
            seen.append(dict(s))

    one_level = dict(mus=(0.05,), max_newton=6, small=0, mg_min=0, log=None, on_level=level_stats)
    out = fl.fsp_local(_folded_volume(), mg=3, **one_level)
    assert all_vols(out).min() > fl.TAU
    assert seen[-1]['mg'] > 0 and seen[-1]['cg'] == 0
    seen.clear()
    fl.fsp_local(_folded_volume(), mg=0, **one_level)
    assert seen[-1]['mg'] == 0 and seen[-1]['cg'] > 0
    seen.clear()
    plain = fl.fsp_local(_folded_volume(), **one_level)  # no mg: the default, here for every part
    assert seen[-1]['mg'] > 0 and seen[-1]['cg'] == 0
    assert np.array_equal(plain, fl.fsp_local(_folded_volume(), mg=fl.Mesh3.mg, **one_level))

    phi = _folded_volume((3, 26, 9, 10))
    kw = dict(mus=(0.05, 0.01), log=None, small=0)

    def slabs(**more):
        seen.clear()
        return fl.fsp_slabs(phi, 6, on_level=level_stats, **kw, **more), list(seen)

    one, s1 = slabs(mg=3, mg_min=0)
    assert all_vols(one).min() > fl.TAU and s1 and all(s['mg'] > 0 for s in s1)
    assert not np.array_equal(one, fl.fsp_slabs(phi, 6, **kw))
    two, s2 = slabs(mg=3, mg_min=0, workers=2)
    three, s3 = slabs(mg=3, mg_min=0, workers=3)
    assert np.array_equal(two, three) and s2 == s3
    assert all_vols(two).min() > fl.TAU and all(s['mg'] > 0 for s in s2)


@compiled_only
def test_mg_on_the_command_line_the_record_and_resume(monkeypatch, tmp_path):
    phi = _folded_volume((3, 26, 9, 10))
    on = ('mg=3', 'mg_min=0', 'small=0')
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi, *on)
    assert rec['settings'] == {
        'refine': 2,
        'hold': 0.1,
        'mg': 3,
        'mg_min': 0,
        'wide': 0.0,
        'near': 1e-6,
    }
    assert all(r['mg'] > 0 for r in rec['levels'][1:])
    want = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01, 0.002), small=0, mg=3, mg_min=0, log=None)
    assert np.array_equal(whole, want)
    _lost_run(monkeypatch, tmp_path / 'b', phi, *on)
    _refused(
        monkeypatch, tmp_path / 'b', phi, 'was made with refine=2 hold=0.1 mg=3 mg_min=0', 'small=0'
    )
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1', *on)
    assert np.array_equal(out, whole)
    # a record from before the multigrid existed was made without it: continued with mg=0
    plain, _ = _run_main(monkeypatch, tmp_path / 'c', phi)
    _lost_run(monkeypatch, tmp_path / 'd', phi)
    js = tmp_path / 'd' / 'out' / 'run.json'
    old = json.loads(js.read_text())
    for k in ('mg', 'mg_min'):
        del old['settings'][k]
    for r in old['levels']:
        del r['mg']
    js.write_text(json.dumps(old))
    _refused(
        monkeypatch,
        tmp_path / 'd',
        phi,
        'add refine=2 hold=0.1 mg=0 mg_min=0 wide=0.0 near=1e-06 to continue',
    )
    out, again = _run_main(monkeypatch, tmp_path / 'd', phi, 'resume=1', 'mg=0')
    assert np.array_equal(out, plain)
    assert again['levels'][-1]['mg'] == 0


def test_fsp_compiled_0_forces_the_numpy_path():
    pytest.importorskip('numba')
    here = Path(__file__).parent
    for flag, want in (('0', 'False'), ('1', 'True')):
        r = subprocess.run(
            [sys.executable, '-c', 'import fsp_local; print(fsp_local.COMPILED)'],
            cwd=here,
            env={**os.environ, 'FSP_COMPILED': flag},
            capture_output=True,
            text=True,
        )
        assert r.stdout.strip() == want, r.stderr


def test_the_dot_product_is_added_first_third_second():
    rng = np.random.default_rng(23)
    a, b = rng.normal(0, 1, (50, 3)), rng.normal(0, 1, (50, 3))
    np.testing.assert_array_equal(
        fl._dot3(a, b), (a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]) + a[:, 1] * b[:, 1]
    )
    mesh = fl.Mesh3((3, 4, 5))
    U = rng.normal(0, 0.3, (mesh.n, 3))
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    ab, ac, ad = mesh.edges(U, tv, kind)
    np.testing.assert_array_equal(
        mesh.vols(U, tv, kind), fl.SIGN[kind] * fl._dot3(ab, np.cross(ac, ad)) / 6.0
    )


def test_fixed_vertices_stay_put_and_the_rest_is_solved():
    phi = _folded_volume()
    part = fl.fsp_local(phi, mus=(0.05,), max_newton=3, log=None)  # certified, far from converged
    fixed = np.ones(phi.shape[1:], dtype=bool)
    fixed[4:10] = False
    out = fl.fsp_local(phi, init=part, fixed=fixed, log=None)
    assert np.array_equal(out[:, fixed], part[:, fixed])
    assert all_vols(out).min() > fl.TAU
    before = np.linalg.norm((part - phi)[:, 4:10])
    after = np.linalg.norm((out - phi)[:, 4:10])
    assert after < 0.75 * before  # measured 0.707


def test_init_alone_continues_from_a_certified_field():
    phi = _folded_volume()
    part = fl.fsp_local(phi, mus=(0.05,), max_newton=3, log=None)
    out = fl.fsp_local(phi, init=part, log=None)
    ref = fl.fsp_local(phi, log=None)
    assert all_vols(out).min() > fl.TAU
    assert np.linalg.norm(out - phi) <= 1.01 * np.linalg.norm(ref - phi)


def test_init_and_fixed_are_validated():
    phi = _folded_volume()
    with pytest.raises(ValueError, match='not certified'):
        fl.fsp_local(phi, init=phi, log=None)
    with pytest.raises(ValueError, match='needs init'):
        fl.fsp_local(phi, fixed=np.zeros(phi.shape[1:], dtype=bool), log=None)
    part = fl.fsp_local(phi, mus=(), log=None)
    with pytest.raises(ValueError, match='entries'):
        fl.fsp_local(phi, init=part, fixed=np.zeros(5, dtype=bool), log=None)
    with pytest.raises(ValueError, match='shape'):
        fl.fsp_local(phi, init=part[:, :-1], log=None)


def test_slabs_certify_and_end_as_close_as_the_whole_field():
    phi = _folded_volume()
    whole = fl.fsp_local(phi, log=None)
    seen = []
    out = fl.fsp_slabs(phi, 6, log=None, on_level=lambda m, f, w, s: seen.append((m, s['newton'])))
    assert all_vols(out).min() > fl.TAU
    assert np.linalg.norm(out - phi) <= 1.005 * np.linalg.norm(whole - phi)  # measured 1.0000
    assert [m for m, _ in seen] == ['inflate', 0.05, 0.01, 0.002, 0.0004]
    assert seen[0][1] == 0 and all(a[1] <= b[1] for a, b in zip(seen, seen[1:]))


def test_slabs_are_a_sequence_of_plain_fsp_local_calls():
    """The driver is nothing but fsp_local on blocks: redo two levels by hand. The second level
    uses the cuts moved by half a slab."""
    phi = _folded_volume()
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    u = fl.fsp_local(phi, mus=(), log=None)
    order = {0.05: [(0, 6), (12, 14), (6, 12)], 0.01: [(0, 3), (9, 14), (3, 9)]}
    for mu, slabs in order.items():  # every second slab, then the others
        for z0, z1 in slabs:
            a, b = max(z0 - 1, 0), min(z1 + 1, phi.shape[1])
            fixed = np.ones((b - a, *phi.shape[2:]), dtype=bool)
            fixed[z0 - a : z1 - a] = False
            blk = fl.fsp_local(phi[:, a:b], mus=(mu,), init=u[:, a:b], fixed=fixed, log=None)
            u[:, z0:z1] = blk[:, z0 - a : z1 - a]
    assert np.array_equal(out, u)


@pytest.mark.parametrize('depth', [5, 7])
def test_slabs_on_fields_thinner_than_or_just_over_one_slab(depth):
    phi = _folded_volume((3, depth, 9, 10))
    out = fl.fsp_slabs(phi, 6, log=None)
    whole = fl.fsp_local(phi, log=None)
    assert all_vols(out).min() > fl.TAU
    assert np.linalg.norm(out - phi) <= 1.01 * np.linalg.norm(
        whole - phi
    )  # measured 1.0007, 0.9994


SOLVERS = [
    lambda phi, **kw: fl.fsp_local(phi, **kw),
    lambda phi, **kw: fl.fsp_slabs(phi, 6, **kw),
]


@pytest.mark.parametrize('solve', SOLVERS)
def test_a_budget_with_no_time_reports_the_start_only(solve):
    phi = _folded_volume()
    seen = []
    out = solve(phi, budget=1e-9, log=None, on_level=lambda m, f, w, s: seen.append((m, dict(s))))
    assert all_vols(out).min() > fl.TAU
    assert [m for m, _ in seen] == ['inflate']
    assert seen[0][1]['complete'] is True


class _Clock:
    """time.perf_counter replaced by a counter: one second per reading."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


@pytest.mark.parametrize('solve', SOLVERS)
def test_a_budget_that_ends_inside_a_level_is_reported_as_such(solve, monkeypatch):
    phi = _folded_volume()
    full = []
    solve(phi, log=None, on_level=lambda m, f, w, s: full.append((m, dict(s))))
    assert all(s['complete'] for _, s in full) and len(full) == 5
    monkeypatch.setattr(fl.time, 'perf_counter', _Clock())
    seen = []
    out = solve(phi, budget=12.5, log=None, on_level=lambda m, f, w, s: seen.append((m, dict(s))))
    assert all_vols(out).min() > fl.TAU
    assert len(seen) >= 2 and seen[-1][1]['complete'] is False
    assert all(s['complete'] for _, s in seen[:-1])
    assert 0 < seen[-1][1]['newton'] < full[-1][1]['newton']
    assert len({m for m, _ in seen}) == len(seen)  # no level reported twice, none that did not run


def test_slabs_refuse_2d_fields_and_slabs_of_one_plane():
    with pytest.raises(ValueError, match='3D'):
        fl.fsp_slabs(np.zeros((2, 8, 8)), 4, log=None)
    with pytest.raises(ValueError, match='at least 2'):
        fl.fsp_slabs(_folded_volume(), 1, log=None)
    with pytest.raises(ValueError, match='workers'):
        fl.fsp_slabs(_folded_volume(), 6, workers=0, log=None)


def test_slabs_in_a_pool_equal_the_sequential_order():
    """26 planes in slabs of 6: five slabs per level, so each colour has two or three."""
    phi = _folded_volume((3, 26, 9, 10))
    one, two = [], []
    a = fl.fsp_slabs(
        phi, 6, mus=(0.05, 0.01), log=None, on_level=lambda m, f, w, s: one.append((m, dict(s)))
    )
    b = fl.fsp_slabs(
        phi,
        6,
        mus=(0.05, 0.01),
        log=None,
        workers=2,
        on_level=lambda m, f, w, s: two.append((m, dict(s))),
    )
    assert np.array_equal(a, b)
    assert one == two
    assert all(len(s['slabs']) == 5 for _m, s in two[1:])  # the entries of the slab solves too
    assert all_vols(b).min() > fl.TAU


def test_slabs_in_a_pool_with_no_time_report_the_start_only():
    phi = _folded_volume()
    seen = []
    out = fl.fsp_slabs(
        phi, 6, budget=1e-9, workers=2, log=None, on_level=lambda m, f, w, s: seen.append(m)
    )
    assert all_vols(out).min() > fl.TAU
    assert seen == ['inflate']


class _Refuse:
    """fl.fsp_local with a MemoryError on chosen calls (counted from 0): a refused allocation."""

    def __init__(self, calls):
        self.calls, self.n, self.raised, self.real = set(calls), 0, 0, fl.fsp_local

    def __call__(self, *a, **k):
        self.n += 1
        if self.n - 1 in self.calls:
            self.raised += 1
            raise MemoryError('refused (test)')
        return self.real(*a, **k)


def test_a_refused_allocation_is_tried_again_and_changes_nothing(monkeypatch, capsys):
    """Call 0 is the start, call 1 its second try, call 2 the first slab solve, call 3 its second try."""
    phi = _folded_volume()
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    refuse = _Refuse({0, 2})
    monkeypatch.setattr(fl, 'fsp_local', refuse)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    assert refuse.raised == 2
    assert np.array_equal(out, ref)
    assert capsys.readouterr().err.count('refused') == 2


class _Big:  # stands for the arrays of a failed try
    pass


def test_the_wait_after_a_refusal_holds_nothing_of_the_failed_try(monkeypatch):
    refs, alive = [], []

    def solve():
        if not refs:
            big = _Big()
            refs.append(weakref.ref(big))
            raise MemoryError('refused (test)')
        return 'done'

    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    monkeypatch.setattr(fl.time, 'sleep', lambda s: alive.append(refs[0]() is not None))
    assert fl._again_if_refused(solve, 'a test') == 'done'
    assert alive == [False]


@compiled_only
def test_a_refused_allocation_in_the_multigrid_set_up_changes_nothing(monkeypatch, capsys):
    phi = _folded_volume()
    kw = dict(mus=(0.05,), mg=3, mg_min=0, small=0, log=None)
    ref = fl.fsp_slabs(phi, 6, **kw)
    capsys.readouterr()
    real, calls = fl._mg_build, []

    def build(*a):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError('refused (test)')
        return real(*a)

    monkeypatch.setattr(fl, '_mg_build', build)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    out = fl.fsp_slabs(phi, 6, **kw)
    assert np.array_equal(out, ref)
    assert capsys.readouterr().err.count('an allocation was refused') == 1


def test_a_bad_mg_is_refused_before_the_start(monkeypatch, tmp_path):
    phi = _folded_volume()

    @functools.wraps(fl.fsp_local)  # the driver reads the signature to refuse unknown keywords
    def no_solve(*a, **k):
        raise AssertionError('no solve may start')

    monkeypatch.setattr(fl, 'fsp_local', no_solve)
    with pytest.raises(ValueError, match='mg_min must be 0 or more'):
        fl.fsp_slabs(phi, 6, mus=(0.05,), mg_min=-1, log=None)
    with pytest.raises(ValueError, match='mg must be 0 or more'):
        fl.fsp_slabs(phi, 6, mus=(0.05,), mg=-1, log=None)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        with pytest.raises(ValueError, match='mg needs the compiled 3D path'):
            fl.fsp_slabs(phi, 6, mus=(0.05,), mg=3, log=None)
        with pytest.raises(SystemExit, match='mg needs the compiled 3D path'):
            _run_main(monkeypatch, tmp_path / 'b', phi, 'mg=3')
    with pytest.raises(SystemExit, match='mg_min must be 0 or more'):
        _run_main(monkeypatch, tmp_path / 'a', phi, 'mg_min=-1')
    assert not list((tmp_path / 'a').rglob('*.json'))
    assert not list((tmp_path / 'b').rglob('*.json'))


def test_a_refusal_that_stays_is_raised_after_the_last_try(monkeypatch):
    phi = _folded_volume()
    refuse = _Refuse(range(1, 100))  # the start goes through, every slab solve is refused
    monkeypatch.setattr(fl, 'fsp_local', refuse)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    with pytest.raises(MemoryError):
        fl.fsp_slabs(phi, 6, mus=(0.05,), log=None)
    assert refuse.raised == fl.MEM_TRIES


def test_a_refused_report_is_made_again(monkeypatch):
    """The field after a level exists only in memory until its report is through."""
    phi = _folded_volume()
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    seen, fail = [], {'inflate', 0.01}

    def report(m, f, w, s):
        if m in fail:
            fail.discard(m)
            raise MemoryError('refused (test)')
        seen.append((m, f.copy()))

    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, on_level=report)
    assert [m for m, _ in seen] == ['inflate', 0.05, 0.01]
    assert np.array_equal(seen[-1][1], out)


def _levels(phi, **kw):
    """fsp_slabs in slabs of 6 over three levels with every report kept: (mu, field, wall, counters)."""
    seen = []
    out = fl.fsp_slabs(
        phi,
        6,
        mus=(0.05, 0.01, 0.002),
        log=None,
        on_level=lambda m, f, w, s: seen.append((m, f, w, dict(s))),
        **kw,
    )
    return seen, out


def test_a_resumed_run_ends_where_the_uninterrupted_run_ends():
    """From the state after the start, after each level, and with nothing left to do."""
    phi = _folded_volume((3, 26, 9, 10))
    seen, whole = _levels(phi)
    for k, (_m, field, wall, stat) in enumerate(seen):
        again, out = _levels(phi, resume=(field.copy(), k, stat, wall))
        assert np.array_equal(out, whole)
        assert [(m, s) for m, _f, _w, s in again] == [(m, s) for m, _f, _w, s in seen[k + 1 :]]
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(again, seen[k + 1 :]))
    _m, field, wall, stat = seen[1]
    assert np.array_equal(_levels(phi, resume=(field.copy(), 1, stat, wall), workers=2)[1], whole)


def test_resume_is_validated():
    phi = _folded_volume()
    part = fl.fsp_local(phi, mus=(), log=None)
    stat = dict(newton=0, cg=0, trials=0, complete=True)
    with pytest.raises(ValueError, match='shape'):
        fl.fsp_slabs(phi, 6, log=None, resume=(part[:, :-1], 0, stat, 0.0))
    with pytest.raises(ValueError, match='finished levels'):
        fl.fsp_slabs(phi, 6, log=None, resume=(part, 5, stat, 0.0))
    with pytest.raises(ValueError, match='cut by its budget'):
        fl.fsp_slabs(phi, 6, log=None, resume=(part, 1, dict(stat, complete=False), 0.0))
    with pytest.raises(ValueError, match='not certified'):
        fl.fsp_slabs(phi, 6, log=None, resume=(phi.copy(), 0, stat, 0.0))


def test_a_resumed_run_counts_the_seconds_already_used():
    phi = _folded_volume()
    seen, _ = _levels(phi)
    _m, field, _wall, stat = seen[1]
    again = []
    out = fl.fsp_slabs(
        phi, 6, mus=(0.05, 0.01, 0.002), budget=50.0, log=None,
        resume=(field.copy(), 1, stat, 100.0), on_level=lambda m, f, w, s: again.append(m),
    )  # fmt: skip
    assert again == [] and np.array_equal(out, field)


def _run_main(monkeypatch, folder, phi, *args):
    """fl.main() on phi, slabs of 6, three levels, in folder: the saved field and its record."""
    folder.mkdir(exist_ok=True)
    np.save(folder / 'in.npy', phi)
    argv = [
        'fsp_local.py',
        str(folder / 'in.npy'),
        'run',
        'slab=6',
        'mus=0.05,0.01,0.002',
        f'out={folder / "out"}',
    ]
    monkeypatch.setattr(sys, 'argv', [*argv, *args])
    fl.main()
    return np.load(folder / 'out' / 'run.npy'), json.loads(
        (folder / 'out' / 'run.json').read_text()
    )


class _Stop(Exception):
    pass


def _ending_after(mu_last):
    """fl.fsp_slabs that ends, as a lost run does, once the report of level mu_last is written."""
    real = fl.fsp_slabs

    def slabs(phi, slab, on_level=None, **kw):
        def report(m, f, w, s):
            on_level(m, f, w, s)
            if m == mu_last:
                raise _Stop

        return real(phi, slab, on_level=report, **kw)

    return slabs


def _lost_run(monkeypatch, folder, phi, *args, after=0.05):
    """A run in folder that ended after its first level (or after level `after`); the rest of
    the test continues it."""
    with monkeypatch.context() as m:
        m.setattr(fl, 'fsp_slabs', _ending_after(after))
        with pytest.raises(_Stop):
            _run_main(m, folder, phi, *args)


def _no_wall(record):
    return [{k: v for k, v in r.items() if k != 'wall_s'} for r in record['levels']]


def test_resume_on_the_command_line_continues_a_lost_run(monkeypatch, tmp_path):
    phi = _folded_volume((3, 26, 9, 10))
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    lost = json.loads((tmp_path / 'b' / 'out' / 'run.json').read_text())
    assert [r['mu'] for r in lost['levels']] == ['inflate', 0.05]
    out, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert _no_wall(again) == _no_wall(rec)
    assert again['opts'] == rec['opts'] == {'mus': [0.05, 0.01, 0.002], 'slab': 6}
    assert sorted(p.name for p in (tmp_path / 'b' / 'out').iterdir()) == ['run.json', 'run.npy']
    first, _ = _run_main(
        monkeypatch, tmp_path / 'c', phi, 'resume=1'
    )  # nothing saved yet: a plain run
    assert np.array_equal(first, whole)


def test_resume_of_a_finished_run_changes_nothing(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path, phi)
    monkeypatch.setattr(
        fl, '_solve_slab', lambda *a, **k: pytest.fail('a finished run solved a slab')
    )
    out, again = _run_main(monkeypatch, tmp_path, phi, 'resume=1')
    assert np.array_equal(out, whole) and again == rec


def test_resume_takes_a_record_without_options(monkeypatch, tmp_path, capsys):
    """Records written before the options were recorded hold none."""
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    js = tmp_path / 'b' / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    del rec['opts']
    js.write_text(json.dumps(rec))
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert 'holds no options' in capsys.readouterr().out


def _snapshot(out):
    return {p.name: p.read_bytes() for p in out.iterdir()}


def _refused(monkeypatch, folder, phi, match, *args):
    """_run_main(..., resume=1, *args) ends in SystemExit(match) and leaves the folder as it was."""
    before = _snapshot(folder / 'out')
    with pytest.raises(SystemExit, match=match):
        _run_main(monkeypatch, folder, phi, 'resume=1', *args)
    assert _snapshot(folder / 'out') == before


def test_resume_takes_a_head_that_differs_in_the_last_bit(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    assert rec['compiled'] is fl.COMPILED  # the record says which path made it
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    out_dir, kept = tmp_path / 'b' / 'out', tmp_path / 'kept'
    shutil.copytree(out_dir, kept)  # the lost run, to start each case from
    rec = json.loads((kept / 'run.json').read_text())

    def restart(**changes):
        shutil.rmtree(out_dir)
        shutil.copytree(kept, out_dir)
        (out_dir / 'run.json').write_text(json.dumps({**rec, **changes}))

    v = rec['min_vol_in']
    restart(min_vol_in=float(np.nextafter(v, 0.0)))
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    restart(min_vol_in=v * (1 + 1e-6))
    _refused(monkeypatch, tmp_path / 'b', phi, 'another input')
    restart(compiled=not fl.COMPILED)
    capsys.readouterr()
    _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert 'was made with compiled=' in capsys.readouterr().out
    rec.pop('compiled')  # a record from before the path was recorded was made on the NumPy path
    restart()
    capsys.readouterr()
    _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert ('was made with compiled=False' in capsys.readouterr().out) == fl.COMPILED


def test_resume_refuses_a_pair_that_is_not_this_run(monkeypatch, tmp_path):
    phi = _folded_volume()
    _lost_run(monkeypatch, tmp_path, phi)
    out = tmp_path / 'out'
    text = (out / 'run.json').read_text()
    _refused(monkeypatch, tmp_path, phi, 'other options', 'max_newton=7')
    # the later mus= wins on the command line
    _refused(monkeypatch, tmp_path, phi, 'other options', 'mus=0.02,0.01,0.002')
    rec = json.loads(text)
    del rec[
        'opts'
    ]  # a record without options: its levels are still compared with the ones asked for
    (out / 'run.json').write_text(json.dumps(rec))
    _refused(monkeypatch, tmp_path, phi, 'not the first levels', 'mus=0.02,0.01,0.002')
    (out / 'run.json').write_text(text)
    _refused(monkeypatch, tmp_path, _folded_volume(seed=8), 'another input')
    kept = (out / 'run.npy').read_bytes()
    np.save(
        out / 'run.npy', fl.fsp_local(phi, mus=(), log=None)
    )  # certified, but the field of the start
    _refused(monkeypatch, tmp_path, phi, 'not the field of the last record')
    (out / 'run.npy').unlink()
    _refused(monkeypatch, tmp_path, phi, 'must both exist')
    (out / 'run.npy').write_bytes(kept)
    rec = json.loads((out / 'run.json').read_text())
    rec['levels'][-1]['complete'] = False
    (out / 'run.json').write_text(json.dumps(rec))
    _refused(monkeypatch, tmp_path, phi, 'cut by its budget')
    monkeypatch.setattr(
        sys, 'argv', ['fsp_local.py', str(tmp_path / 'in.npy'), 'run', 'resume=1', f'out={out}']
    )
    with pytest.raises(SystemExit, match='resume needs slab'):
        fl.main()


def test_resume_ignores_what_an_interrupted_write_left(monkeypatch, tmp_path):
    """A run that ends inside a write leaves the pair of the level before, a cut saved file and a cut record."""
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    out = tmp_path / 'b' / 'out'
    (out / 'run.saved.cut.npy').write_bytes(b'half a field')
    (out / 'run.json.tmp').write_text('{"half": "a rec')
    field, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']
    out2 = tmp_path / 'c' / 'out'
    out2.mkdir(parents=True)
    (out2 / 'run.saved.cut.npy').write_bytes(b'half a field')
    (out2 / 'run.json.tmp').write_text('{"half": "a rec')
    field, _ = _run_main(
        monkeypatch, tmp_path / 'c', phi, 'resume=1'
    )  # the first report was the one cut
    assert np.array_equal(field, whole)
    assert sorted(p.name for p in out2.iterdir()) == ['run.json', 'run.npy']


def test_resume_finishes_a_report_that_ended_between_its_two_moves(monkeypatch, tmp_path):
    """Then the new field lies beside the old record, and the new record under its temporary name."""
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    out = tmp_path / 'b' / 'out'
    new = (
        out / 'run.json'
    ).read_text()  # the record of the field on disk: the start and the first level
    old = json.loads(new)
    old['levels'].pop()
    (out / 'run.json.tmp').write_text(new)
    (out / 'run.json').write_text(json.dumps(old))
    field, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole)
    assert _no_wall(again) == _no_wall(rec)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']
    (out / 'run.json').rename(
        out / 'run.json.tmp'
    )  # the same ending in the first report: no record yet
    field, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole) and _no_wall(again) == _no_wall(rec)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']


def _held(name, first=0, times=None):
    """os.replace that refuses, as Windows does for a file another program holds open, the moves
    onto a file called name: from the first-th such move on (counted from 0), times of them
    (None: every one from then on)."""
    real, seen = os.replace, [0]

    def replace(src, dst, *a, **k):
        if os.path.basename(dst) == name:
            n, seen[0] = seen[0], seen[0] + 1
            if n >= first and (times is None or n < first + times):
                raise PermissionError(13, 'held (test)')
        return real(src, dst, *a, **k)

    return replace


def _saved_files(out):
    return sorted(p.name for p in out.glob('run.saved.*.npy'))


def test_a_field_file_held_by_another_program_does_not_stop_a_run(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    capsys.readouterr()
    out = tmp_path / 'b' / 'out'
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.npy'))
        with pytest.raises(SystemExit) as stop:
            _run_main(m, tmp_path / 'b', phi)
    assert stop.value.code == 3
    err = capsys.readouterr().err
    got = json.loads((out / 'run.json').read_text())
    assert _no_wall(got) == _no_wall(rec)
    assert _saved_files(out) == [got['field']]
    assert not (out / 'run.npy').exists()
    assert np.array_equal(np.load(out / got['field']), whole)
    assert err.count('is held open by another program') == 4 and 'resume=1' in err
    field, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole) and _no_wall(again) == _no_wall(rec)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']


def test_resume_continues_from_the_field_the_record_names(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    out = tmp_path / 'b' / 'out'
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.npy', first=1))
        _lost_run(m, tmp_path / 'b', phi)
    lost = json.loads((out / 'run.json').read_text())
    assert [r['mu'] for r in lost['levels']] == ['inflate', 0.05]
    assert (out / lost['field']).exists() and (out / 'run.npy').exists()
    assert not np.array_equal(np.load(out / 'run.npy'), np.load(out / lost['field']))
    field, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole) and _no_wall(again) == _no_wall(rec)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']


def test_a_refused_move_of_the_record_is_tried_again(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    capsys.readouterr()
    monkeypatch.setattr(fl, 'FILE_WAIT', 0.0)
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.json', times=2))
        field, _ = _run_main(m, tmp_path / 'b', phi)
    assert np.array_equal(field, whole)
    assert capsys.readouterr().err.count('was refused (another program') == 2


def test_a_record_left_under_its_temporary_name_is_taken_from_there(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    monkeypatch.setattr(fl, 'FILE_WAIT', 0.0)
    out = tmp_path / 'b' / 'out'
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.json', first=1))
        with pytest.raises(PermissionError):
            _run_main(m, tmp_path / 'b', phi)
    assert [r['mu'] for r in json.loads((out / 'run.json').read_text())['levels']] == ['inflate']
    tmp = json.loads((out / 'run.json.tmp').read_text())
    assert [r['mu'] for r in tmp['levels']] == ['inflate', 0.05]
    capsys.readouterr()
    field, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole) and _no_wall(again) == _no_wall(rec)
    assert 'finishing the report of level 0.05' in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']


def test_resume_ignores_a_temporary_record_that_is_not_its_fields(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    out = tmp_path / 'b' / 'out'
    (out / 'run.json.tmp').write_text((tmp_path / 'a' / 'out' / 'run.json').read_text())
    capsys.readouterr()
    field, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']
    assert 'passed over' in capsys.readouterr().out
    # a FINISHED run with a foreign temporary record: nothing is solved, the record is removed
    _lost_run(monkeypatch, tmp_path / 'c', phi)
    done = tmp_path / 'a' / 'out'
    (done / 'run.json.tmp').write_text((tmp_path / 'c' / 'out' / 'run.json').read_text())
    monkeypatch.setattr(
        fl, '_solve_slab', lambda *a, **k: pytest.fail('a finished run solved a slab')
    )
    field, _ = _run_main(monkeypatch, tmp_path / 'a', phi, 'resume=1')
    assert np.array_equal(field, whole)
    assert sorted(p.name for p in done.iterdir()) == ['run.json', 'run.npy']


def test_a_refused_allocation_while_a_temporary_record_is_tried_changes_nothing(
    monkeypatch, tmp_path
):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    monkeypatch.setattr(fl, 'FILE_WAIT', 0.0)
    out = tmp_path / 'b' / 'out'
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.json', first=1))
        with pytest.raises(PermissionError):
            _run_main(m, tmp_path / 'b', phi)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    real = np.load

    def load(file, *a, **k):
        if os.path.basename(os.fspath(file)).startswith('run.saved.'):
            raise MemoryError('refused (test)')
        return real(file, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(np, 'load', load)
        with pytest.raises(MemoryError):
            _run_main(m, tmp_path / 'b', phi, 'resume=1')
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    field, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole)
    assert sorted(p.name for p in out.iterdir()) == ['run.json', 'run.npy']


# ---- the fix wave after the third review ----


def test_a_refused_log_line_is_made_again(monkeypatch):
    phi = _folded_volume()
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    ref = fl.fsp_slabs(phi, 6, mus=(0.05,), log=None)
    lines, fail = [], [True]

    def flaky(line):
        if 'slab z[' in line and fail:
            fail.clear()
            raise MemoryError('refused (test)')
        lines.append(line)

    out = fl.fsp_slabs(phi, 6, mus=(0.05,), log=flaky)
    assert np.array_equal(out, ref)
    slab_lines = [x for x in lines if 'slab z[' in x]
    assert len(slab_lines) == len(set(slab_lines)) == 3  # 14 planes in slabs of 6


def _made_old(folder):
    """Make the record in folder look like one from before refine and hold were recorded."""
    js = folder / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    del rec['settings']
    for k in ('refine', 'hold'):
        rec['opts'].pop(k, None)
    js.write_text(json.dumps(rec))


def test_a_record_holds_the_settings_its_levels_run_with(monkeypatch, tmp_path):
    phi = _folded_volume()
    mg = {'mg': 12, 'mg_min': 150_000} if fl.COMPILED else {'mg': 0, 'mg_min': 0}
    rest = {'wide': 0.0, 'near': 1e-6 if fl.COMPILED else 0.0}
    _, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    assert rec['settings'] == {'refine': 2, 'hold': 0.1, **mg, **rest}
    _, rec = _run_main(monkeypatch, tmp_path / 'b', phi, 'refine=0', 'hold=0')
    assert rec['settings'] == {'refine': 0, 'hold': 0.0, **mg, **rest}
    assert rec['opts']['refine'] == 0 and rec['opts']['hold'] == 0.0
    _, rec = _run_main(monkeypatch, tmp_path / 'c', phi, 'mg=0', 'hold=0.2')
    assert rec['settings'] == {
        'refine': 2,
        'hold': 0.2,
        'mg': 0,
        'mg_min': 0,
        'wide': 0.0,
        'near': rest['near'],
    }
    assert rec['opts']['hold'] == 0.2 and 's_floor' not in rec['opts']
    assert 's_floor' not in rec['settings']


def test_resume_refuses_levels_made_with_other_settings(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi, 'refine=0', 'hold=0')
    _lost_run(monkeypatch, tmp_path / 'b', phi, 'refine=0', 'hold=0')
    _made_old(tmp_path / 'b')
    _refused(monkeypatch, tmp_path / 'b', phi, 'was made with refine=0 hold=0')
    if fl.COMPILED:  # the old record was made without the multigrid too, and the default takes it
        _refused(
            monkeypatch,
            tmp_path / 'b',
            phi,
            'this run has .* mg=12 mg_min=150000',
            'refine=0',
            'hold=0',
        )
    old = ('refine=0', 'hold=0', 'mg=0')
    if fl.COMPILED:  # ... and without the solve completed near the wall
        _refused(monkeypatch, tmp_path / 'b', phi, 'this run has .* near=1e-06', *old)
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1', *old, 'near=0')
    assert np.array_equal(out, whole)


@compiled_only
def test_a_run_with_the_multigrid_is_not_continued_on_the_numpy_path(monkeypatch, tmp_path):
    phi = _folded_volume()
    _lost_run(monkeypatch, tmp_path, phi)
    monkeypatch.setattr(fl, 'COMPILED', False)
    _refused(
        monkeypatch,
        tmp_path,
        phi,
        'was made with refine=2 hold=0.1 mg=12 mg_min=150000 wide=0.0 near=1e-06, this run has refine=2 hold=0.1 mg=0 mg_min=0 wide=0.0 near=0.0',
    )


def test_resume_and_a_record_made_with_a_floor(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    js = tmp_path / 'b' / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    rec['settings']['s_floor'] = 1e-10
    js.write_text(json.dumps(rec))
    # a floor of 1e-10 is continued without it, with a notice
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert re.search(
        r'was made with a floor on the slack \(s_floor=1e-10\)', capsys.readouterr().out
    )
    assert np.array_equal(out, whole)
    # a floor of 0 is no floor: the record is continued, without a notice
    _lost_run(monkeypatch, tmp_path / 'c', phi)
    js = tmp_path / 'c' / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    rec['settings']['s_floor'] = 0
    rec['opts']['s_floor'] = 0
    js.write_text(json.dumps(rec))
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'c', phi, 'resume=1')
    assert 'floor on the slack' not in capsys.readouterr().out
    assert np.array_equal(out, whole)


@compiled_only
def test_resume_refuses_levels_made_with_another_wide(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'wide=2')
    assert rec['settings']['wide'] == 2.0
    _lost_run(monkeypatch, tmp_path / 'b', phi, 'wide=2')
    _refused(
        monkeypatch,
        tmp_path / 'b',
        phi,
        'was made with .* wide=2.0 near=.*, this run has .* wide=0.0 near=.*: add .* wide=2.0 near=.* to continue',
    )
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1', 'wide=2')
    assert np.array_equal(out, whole)
    # a record from before the wide form was recorded was made without it: continued as before
    plain, _ = _run_main(monkeypatch, tmp_path / 'c', phi)
    _lost_run(monkeypatch, tmp_path / 'd', phi)
    js = tmp_path / 'd' / 'out' / 'run.json'
    old = json.loads(js.read_text())
    del old['settings']['wide']
    js.write_text(json.dumps(old))
    out, _ = _run_main(monkeypatch, tmp_path / 'd', phi, 'resume=1')
    assert np.array_equal(out, plain)


@compiled_only
def test_resume_refuses_levels_made_with_another_near(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'near=0.03')
    assert rec['settings']['near'] == 0.03
    _lost_run(monkeypatch, tmp_path / 'b', phi, 'near=0.03')
    _refused(
        monkeypatch,
        tmp_path / 'b',
        phi,
        'was made with .* near=0.03, this run has .* near=1e-06: add .* near=0.03 to continue',
    )
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1', 'near=0.03')
    assert np.array_equal(out, whole)
    # a record from before this was recorded was made without it: continued with near=0
    plain, _ = _run_main(monkeypatch, tmp_path / 'c', phi, 'near=0')
    _lost_run(monkeypatch, tmp_path / 'd', phi, 'near=0')
    js = tmp_path / 'd' / 'out' / 'run.json'
    old = json.loads(js.read_text())
    del old['settings']['near']
    del old['opts']['near']
    js.write_text(json.dumps(old))
    _refused(
        monkeypatch,
        tmp_path / 'd',
        phi,
        'was made with .* near=0, this run has .* near=1e-06',
    )
    out, _ = _run_main(monkeypatch, tmp_path / 'd', phi, 'resume=1', 'near=0')
    assert np.array_equal(out, plain)


def test_code_is_the_hash_of_this_file_with_lf_line_ends():
    want = hashlib.sha256(Path(fl.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    assert want[:12] == fl.CODE and len(fl.CODE) == 12


def test_a_record_names_the_code_of_each_level(monkeypatch, tmp_path):
    _, rec = _run_main(monkeypatch, tmp_path, _folded_volume())
    assert rec['code'] == fl.CODE
    assert len(rec['levels']) == 4  # the start and three levels
    assert all(r['code'] == fl.CODE for r in rec['levels'])


def test_resume_reports_levels_made_by_another_version(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    js = tmp_path / 'b' / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    rec['levels'][-1]['code'] = '0' * 12
    js.write_text(json.dumps(rec))
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert (
        'was made by another version of this script (000000000000, this one is '
        in capsys.readouterr().out
    )
    # the same code: no report
    _lost_run(monkeypatch, tmp_path / 'c', phi)
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'c', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert 'another version' not in capsys.readouterr().out
    # a record from before the code was named
    _lost_run(monkeypatch, tmp_path / 'd', phi)
    js = tmp_path / 'd' / 'out' / 'run.json'
    rec = json.loads(js.read_text())
    del rec['levels'][-1]['code']
    js.write_text(json.dumps(rec))
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'd', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert '(not recorded, this one is ' in capsys.readouterr().out


def test_a_worker_refuses_a_parent_of_another_version():
    blk = fl.fsp_local(_folded_volume(), mus=(), log=None)[:, :5]
    with pytest.raises(RuntimeError) as err:
        fl._solve_slab(blk, blk, 1, 3, 0.05, None, {}, None, '0' * 12)
    assert '0' * 12 in str(err.value) and fl.CODE in str(err.value)
    a = fl._solve_slab(blk, blk, 1, 3, 0.05, None, {}, None, fl.CODE)
    b = fl._solve_slab(blk, blk, 1, 3, 0.05, None, {})
    np.testing.assert_array_equal(a[0], b[0])


def test_a_saved_start_can_be_continued_with_other_settings(monkeypatch, tmp_path, capsys):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    _lost_run(monkeypatch, tmp_path / 'b', phi, after='inflate')
    _made_old(tmp_path / 'b')
    capsys.readouterr()
    out, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert 'was made with compiled=' not in capsys.readouterr().out


def test_the_workers_take_the_parents_path(monkeypatch):
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', _FakePools(lambda n: None))
    monkeypatch.setattr(fl, 'COMPILED', False)
    monkeypatch.setenv('FSP_COMPILED', '1')
    fl.fsp_slabs(_folded_volume(), 6, mus=(0.05,), log=None, workers=2)
    assert os.environ['FSP_COMPILED'] == '0'


def test_longest_first_orders_by_the_walls_of_the_level_before():
    last = [(0, 6, 5.0), (6, 10, 9.0), (10, 14, 1.0), (14, 22, 7.0)]
    # the slab (8, 12) overlaps the solves of 9.0 and 1.0 and takes the larger
    assert fl._longest_first([(0, 4), (8, 12), (16, 20)], last, None) == [1, 2, 0]
    # a slab that no entry overlaps costs 0.0 and comes last
    assert fl._longest_first([(0, 4), (8, 12)], [(8, 12, 3.0)], None) == [1, 0]
    # equal costs keep the order of the planes
    assert fl._longest_first([(0, 4), (8, 12), (16, 20)], [(0, 20, 2.0)], None) == [0, 1, 2]


def test_longest_first_orders_by_the_vertices_off_the_input_without_walls():
    off = np.array([0, 0, 5, 5, 1, 1, 9, 0, 0, 0, 3, 3])
    order = fl._longest_first([(0, 4), (4, 8), (8, 12)], [], off)
    assert order == [1, 0, 2]  # the sums over the planes are 10, 11 and 6
    assert all(type(j) is int for j in order)
    assert fl._longest_first([(0, 4), (4, 8), (8, 12)], [], np.ones(12, dtype=int)) == [0, 1, 2]


def test_the_pool_is_handed_a_colour_in_the_order_of_longest_first(monkeypatch):
    phi = _folded_volume((3, 26, 9, 10))
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    start = fl.fsp_local(phi, mus=(), log=None)
    want_off = [np.count_nonzero((start[:, z] != phi[:, z]).any(0)) for z in range(26)]
    calls, handed = [], []
    real_solve = fl._solve_slab

    def reversed_order(colour, last, off):
        calls.append((list(colour), list(last), None if off is None else np.array(off)))
        return list(range(len(colour)))[::-1]

    def recording(phi_blk, init_blk, lo, hi, *rest):
        a = (phi_blk.__array_interface__['data'][0] - phi.__array_interface__['data'][0]) // (
            phi.strides[1]
        )  # the block is a view of phi starting at plane a
        handed.append((a + lo, a + hi))
        return real_solve(phi_blk, init_blk, lo, hi, *rest)

    monkeypatch.setattr(fl, '_longest_first', reversed_order)
    monkeypatch.setattr(fl, '_solve_slab', recording)
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', _FakePools(lambda n: None))
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, workers=2)
    assert np.array_equal(out, ref)
    assert len(calls) == 4
    for _colour, last, off in calls[:2]:
        assert last == [] and list(off) == want_off
    for _colour, last, _off in calls[2:]:
        assert sorted((a, b) for a, b, _w in last) == [
            (0, 6),
            (6, 12),
            (12, 18),
            (18, 24),
            (24, 26),
        ]
        assert all(type(w) is float and w >= 0 for _a, _b, w in last)
    assert handed[:3] == [(24, 26), (12, 18), (0, 6)]  # the first colour of the first level


class _FakePools:
    """Stands for fl.ProcessPoolExecutor: submit() runs the call here and returns a done Future.
    script(n) says what the n-th hand-over (counted from 0 over all pools) does: None, 'mem'
    (its future holds a MemoryError) or 'broke' (its future holds BrokenProcessPool and every
    later submit of that pool raises it, as a real broken pool does), 'lost' (its future holds
    BrokenProcessPool and nothing else changes: later hand-overs to the same pool succeed, as
    slabs that finished before the worker died), 'submit-mem' / 'submit-os' (submit itself raises
    MemoryError / OSError)."""

    def __init__(self, script):
        self.script, self.handovers, self.pools = script, 0, 0

    def __call__(self, *a, **k):
        self.pools += 1
        return _FakePool(self)


class _FakePool:
    def __init__(self, owner):
        self.owner, self.broken = owner, False

    def submit(self, fn, *args):
        if self.broken:
            raise BrokenProcessPool('broken (test)')
        n, self.owner.handovers = self.owner.handovers, self.owner.handovers + 1
        what, fut = self.owner.script(n), Future()
        if what == 'submit-mem':
            raise MemoryError('refused in submit (test)')
        if what == 'submit-os':
            raise OSError(1455, 'the paging file is too small (test)')
        if what == 'lost':
            fut.set_exception(BrokenProcessPool('worker died (test)'))
        elif what == 'mem':
            fut.set_exception(MemoryError('refused (test)'))
        elif what == 'broke':
            self.broken = True
            fut.set_exception(BrokenProcessPool('broken (test)'))
        else:
            fut.set_result(fn(*args))
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def test_a_refusal_between_this_process_and_a_worker_hands_the_slab_over_again(monkeypatch, capsys):
    phi = _folded_volume()
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    fake = _FakePools({1: 'mem', 4: 'mem'}.get)
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', fake)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    capsys.readouterr()
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, workers=2)
    assert np.array_equal(out, ref)
    err = capsys.readouterr().err
    assert err.count('an allocation was refused on the way to or from a worker') == 2
    assert fake.pools == 1


def test_a_broken_pool_is_replaced_and_the_colour_finished(monkeypatch, capsys):
    phi = _folded_volume()
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    fake = _FakePools({1: 'broke'}.get)
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', fake)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    capsys.readouterr()
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, workers=2)
    assert np.array_equal(out, ref)
    assert fake.pools == 2
    assert capsys.readouterr().err.count('the pool of workers broke') == 1


def test_slabs_with_a_result_keep_it_when_the_pool_breaks(monkeypatch):
    phi = _folded_volume((3, 26, 9, 10))
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)

    def run(script):
        fake = _FakePools(script)
        monkeypatch.setattr(fl, 'ProcessPoolExecutor', fake)
        return fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, workers=2), fake

    _out, plain = run({}.get)
    out, fake = run({0: 'lost'}.get)
    assert np.array_equal(out, ref)
    assert fake.pools == 2
    assert fake.handovers == plain.handovers + 1  # only the lost slab is handed over again


def _submit_failure(monkeypatch, capsys, script):
    phi = _folded_volume((3, 26, 9, 10))
    ref = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None)
    fake = _FakePools(script.get)
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', fake)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    capsys.readouterr()
    out = fl.fsp_slabs(phi, 6, mus=(0.05, 0.01), log=None, workers=2)
    assert np.array_equal(out, ref)
    return fake, capsys.readouterr().err


def test_a_hand_over_that_fails_in_submit_keeps_the_rest_of_the_colour(monkeypatch, capsys):
    # the n-th hand-over is a named slab only in the order of the planes
    monkeypatch.setattr(fl, '_longest_first', lambda colour, last, off: list(range(len(colour))))
    fake, err = _submit_failure(monkeypatch, capsys, {1: 'submit-mem'})
    assert fake.pools == 1
    msg = 'an allocation was refused on the way to or from a worker (slab z[12,18))'
    assert err.count(msg) == 1


def test_a_worker_that_cannot_be_started_is_tried_again(monkeypatch, capsys):
    fake, err = _submit_failure(monkeypatch, capsys, {1: 'submit-os'})
    assert fake.pools == 1
    assert 'OSError' in err


def test_a_failed_hand_over_after_a_new_pool_keeps_the_rest_too(monkeypatch, capsys):
    fake, _err = _submit_failure(monkeypatch, capsys, {0: 'broke', 2: 'submit-mem'})
    assert fake.pools == 2


def test_a_pool_that_keeps_breaking_is_raised_after_the_last_try(monkeypatch):
    fake = _FakePools(lambda n: 'broke')
    monkeypatch.setattr(fl, 'ProcessPoolExecutor', fake)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    with pytest.raises(BrokenProcessPool):
        fl.fsp_slabs(_folded_volume(), 6, mus=(0.05,), log=None, workers=2)
    assert fake.pools == fl.MEM_TRIES


def test_no_time_left_in_the_queue_solves_nothing(monkeypatch):
    blk = fl.fsp_local(_folded_volume(), mus=(), log=None)[:, :4]
    monkeypatch.setattr(fl, 'fsp_local', lambda *a, **k: pytest.fail('a solve ran'))
    assert fl._solve_slab(blk, blk, 1, 3, 0.05, 5.0, {}, time.time() - 60) == (None, {}, 0.0)


def test_a_report_made_twice_writes_the_level_once(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    monkeypatch.setattr(fl, 'MEM_WAIT', 0.0)
    real, fail = print, [True]

    def flaky(*a, **k):
        if fail and 'level 0.05 DONE' in str(a[0]):
            fail.clear()
            raise MemoryError('refused (test)')
        return real(*a, **k)

    monkeypatch.setattr(fl, 'print', flaky, raising=False)
    out, rec = _run_main(monkeypatch, tmp_path / 'b', phi)
    assert [r['mu'] for r in rec['levels']] == ['inflate', 0.05, 0.01, 0.002]
    assert np.array_equal(out, whole)


def test_a_temporary_record_that_cannot_be_read_now_stops_resume(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    monkeypatch.setattr(fl, 'FILE_WAIT', 0.0)
    out = tmp_path / 'b' / 'out'
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.json', first=1))
        with pytest.raises(PermissionError):
            _run_main(m, tmp_path / 'b', phi)
    before = _snapshot(out)
    real = np.load

    def load(file, *a, **k):
        if os.path.basename(os.fspath(file)).startswith('run.saved.'):
            raise PermissionError(13, 'in use (test)')
        return real(file, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(np, 'load', load)
        with pytest.raises(PermissionError):
            _run_main(m, tmp_path / 'b', phi, 'resume=1')
    assert _snapshot(out) == before
    field, _ = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(field, whole)


def test_resume_must_be_0_or_1_and_a_saved_run_is_not_overwritten(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path, phi)
    out = tmp_path / 'out'
    before = _snapshot(out)
    with pytest.raises(SystemExit) as stop:
        _run_main(monkeypatch, tmp_path, phi)
    assert 'resume=1' in str(stop.value) and 'resume=0' in str(stop.value)
    assert _snapshot(out) == before
    with pytest.raises(SystemExit, match='resume=yes'):
        _run_main(monkeypatch, tmp_path, phi, 'resume=yes')
    assert _snapshot(out) == before
    real, calls = fl._solve_slab, [0]

    def counted(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(fl, '_solve_slab', counted)
    field, _ = _run_main(monkeypatch, tmp_path, phi, 'resume=0')
    assert np.array_equal(field, whole)
    assert calls[0] > 0  # it solved afresh: resume=1 on this finished run would solve nothing


def test_refine_reaches_the_slab_solves_and_the_command_line(monkeypatch, tmp_path):
    phi = _folded_volume()
    kw = dict(mus=(0.05, 0.01, 0.002), log=None)
    halved = fl.fsp_slabs(phi, 6, refine=0, **kw)
    default = fl.fsp_slabs(phi, 6, **kw)
    assert not np.array_equal(halved, default)
    assert np.array_equal(fl.fsp_slabs(phi, 6, refine=2, **kw), default)
    field, rec = _run_main(monkeypatch, tmp_path / 'a', phi, 'refine=0')
    assert np.array_equal(field, halved)
    assert rec['opts'] == {'mus': [0.05, 0.01, 0.002], 'slab': 6, 'refine': 0}
    folder = tmp_path / 'b'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    args = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', 'refine=0']
    monkeypatch.setattr(sys, 'argv', [*args, f'out={folder / "out"}'])
    fl.main()
    want = fl.fsp_local(phi, mus=(0.05, 0.01), refine=0, log=None)
    assert np.array_equal(np.load(folder / 'out' / 'run.npy'), want)


def test_an_unreadable_field_is_refused_with_a_message(monkeypatch, tmp_path):
    phi = _folded_volume()
    _lost_run(monkeypatch, tmp_path, phi)
    out = tmp_path / 'out'
    data = (out / 'run.npy').read_bytes()
    (out / 'run.npy').write_bytes(data[:200])
    before = _snapshot(out)
    with pytest.raises(SystemExit, match='cannot be read as a field'):
        _run_main(monkeypatch, tmp_path, phi, 'resume=1')
    assert _snapshot(out) == before


def test_a_report_flushes_the_field_and_the_record(monkeypatch, tmp_path):
    events, real_sync, real_move = [], os.fsync, fl._move

    def fsync(fd):
        events.append('sync')
        return real_sync(fd)

    def move(*a, **k):
        events.append('move')
        return real_move(*a, **k)

    monkeypatch.setattr(os, 'fsync', fsync)
    monkeypatch.setattr(fl, '_move', move)
    _run_main(monkeypatch, tmp_path, _folded_volume())
    assert events == ['sync', 'sync', 'move'] * 4  # field and record flushed before each commit


def test_the_plain_path_says_where_the_result_is_when_its_file_is_held(monkeypatch, tmp_path):
    phi = _folded_volume()

    def plain(folder):
        folder.mkdir()
        np.save(folder / 'in.npy', phi)
        out = f'out={folder / "out"}'
        monkeypatch.setattr(
            sys, 'argv', ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', out]
        )
        fl.main()

    plain(tmp_path / 'a')
    whole = np.load(tmp_path / 'a' / 'out' / 'run.npy')
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', _held('run.npy'))
        with pytest.raises(SystemExit) as stop:
            plain(tmp_path / 'b')
    assert stop.value.code == 3
    out = tmp_path / 'b' / 'out'
    rec = json.loads((out / 'run.json').read_text())
    assert np.array_equal(np.load(out / rec['field']), whole)


def test_resume_of_a_finished_run_whose_file_is_still_held(monkeypatch, tmp_path):
    phi = _folded_volume()
    out = tmp_path / 'out'
    monkeypatch.setattr(os, 'replace', _held('run.npy'))
    with pytest.raises(SystemExit) as stop:
        _run_main(monkeypatch, tmp_path, phi)
    assert stop.value.code == 3
    before = _snapshot(out)
    monkeypatch.setattr(
        fl, '_solve_slab', lambda *a, **k: pytest.fail('a finished run solved a slab')
    )
    with pytest.raises(SystemExit) as stop:
        _run_main(monkeypatch, tmp_path, phi, 'resume=1')
    assert stop.value.code == 3
    assert _snapshot(out) == before


def test_a_saved_file_that_cannot_be_removed_is_left(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, _ = _run_main(monkeypatch, tmp_path / 'a', phi)
    real = os.remove

    def remove(path, *a, **k):
        if os.path.basename(os.fspath(path)).startswith('run.saved.'):
            raise PermissionError(13, 'held (test)')
        return real(path, *a, **k)

    monkeypatch.setattr(os, 'remove', remove)
    monkeypatch.setattr(os, 'replace', _held('run.npy', times=1))
    field, rec = _run_main(monkeypatch, tmp_path / 'b', phi)
    assert np.array_equal(field, whole)
    assert len(_saved_files(tmp_path / 'b' / 'out')) >= 1


def test_a_level_says_how_it_ended(monkeypatch):
    """exit, held and smin in the statistics of every level; the report of the start has none."""
    phi = _folded_volume()

    def levels(field, **kw):
        seen = []
        fl.fsp_local(field, log=None, on_level=lambda m, f, w, s: seen.append((dict(s), f)), **kw)
        return seen

    seen = levels(phi)
    assert len(seen) == 5 and not {'exit', 'held', 'smin'} & set(seen[0][0])
    for s, field in seen[1:]:
        assert s['exit'] == 'retired' and s['held'] == 0
        assert s['smin'] == pytest.approx(all_vols(field).min() - fl.TAU, abs=1e-12)
    assert levels(phi, mus=(0.05,), max_newton=2)[1][0]['exit'] == 'cap'
    still = levels(np.zeros((3, 6, 7, 8)), mus=(0.05,))[1][0]
    assert (still['exit'], still['held'], still['newton']) == ('nothing moves', 0, 1)
    stuck = levels(phi, mus=(0.05,), hold=1e9)[1][0]  # every region is held after its first step
    assert stuck['exit'] == 'nothing moves' and stuck['held'] > 0 and stuck['newton'] <= 6
    assert levels(phi, mus=(0.05,), hold=0)[1][0]['held'] == 0
    for keep in (2.0, 1.0):  # 2: every length is refused; 1: only the length 0 passes
        with monkeypatch.context() as m:
            m.setattr(fl, 'KEEP', keep)  # either way every region ends at the length 0
            assert levels(phi, mus=(0.05,))[1][0]['exit'] == 'no step'
    with monkeypatch.context() as m:
        m.setattr(fl.time, 'perf_counter', _Clock())
        cut = levels(phi, budget=12.5)[-1][0]
    assert cut['exit'] == 'budget' and cut['complete'] is False
    assert levels(bump(), mus=(0.05,))[1][0]['exit'] == 'retired'  # 2D: the same loop
    lines = []
    fl.fsp_local(phi, mus=(0.05,), max_newton=2, log=lines.append)
    assert lines[-1].startswith('   mu=5e-02 ended after 2 Newton steps: cap, smallest slack ')


def test_the_slab_driver_says_how_each_slab_solve_ended(monkeypatch):
    phi = _folded_volume()

    def run(**kw):
        seen, lines = [], []
        fl.fsp_slabs(
            phi, 6, log=lines.append, on_level=lambda m, f, w, s: seen.append((m, dict(s))), **kw
        )
        return seen, [x for x in lines if 'slab z[' in x]

    seen, lines = run(mus=(0.05, 0.01))
    assert 'slabs' not in seen[0][1]  # the start
    order = {0.05: [[0, 6], [12, 14], [6, 12]], 0.01: [[0, 3], [9, 14], [3, 9]]}  # as pasted
    before = 0
    for m, s in seen[1:]:
        assert [e['z'] for e in s['slabs']] == order[m]
        assert sum(e['newton'] for e in s['slabs']) == s['newton'] - before
        before = s['newton']
        for e in s['slabs']:
            assert set(e) == {'z', 'newton', 'exit', 'held', 'smin'}
            assert e['exit'] == 'retired' and e['held'] == 0 and e['smin'] > 0
    assert len(lines) == 6 and all(x.endswith(' ended: retired') for x in lines)
    seen, lines = run(mus=(0.05,), hold=1e9)  # every region is held after its first step
    first = seen[1][1]['slabs'][0]
    assert first['exit'] == 'nothing moves' and first['held'] > 0
    assert lines[0].endswith(f' ended: nothing moves, {first["held"]} held')
    with monkeypatch.context() as m:
        m.setattr(fl.time, 'perf_counter', _Clock())
        cut = []
        fl.fsp_slabs(phi, 6, budget=12.5, log=None, on_level=lambda m, f, w, s: cut.append(s))
    assert cut[-1]['complete'] is False and cut[-1]['slabs'][-1]['exit'] == 'budget'


def test_the_record_holds_how_each_level_ended(monkeypatch, tmp_path):
    phi = _folded_volume()
    whole, rec = _run_main(monkeypatch, tmp_path / 'a', phi)
    assert 'slabs' not in rec['levels'][0]
    for lev in rec['levels'][1:]:
        assert [e['exit'] for e in lev['slabs']] == ['retired'] * 3
        assert all(e['z'][0] < e['z'][1] and e['held'] == 0 and e['smin'] > 0 for e in lev['slabs'])
    # a record from before this was recorded is continued: nothing reads these keys
    _lost_run(monkeypatch, tmp_path / 'b', phi)
    js = tmp_path / 'b' / 'out' / 'run.json'
    old = json.loads(js.read_text())
    del old['levels'][1]['slabs']
    js.write_text(json.dumps(old))
    out, again = _run_main(monkeypatch, tmp_path / 'b', phi, 'resume=1')
    assert np.array_equal(out, whole)
    assert 'slabs' not in again['levels'][1] and len(again['levels'][2]['slabs']) == 3
    # without slab= the record of a level holds its own exit
    folder = tmp_path / 'c'
    folder.mkdir()
    np.save(folder / 'in.npy', phi)
    args = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'mus=0.05,0.01', f'out={folder / "out"}']
    monkeypatch.setattr(sys, 'argv', args)
    fl.main()
    levs = json.loads((folder / 'out' / 'run.json').read_text())['levels']
    assert [lev.get('exit') for lev in levs] == [None, 'retired', 'retired']
    assert levs[1]['held'] == 0 and levs[1]['smin'] > levs[2]['smin'] > 0


def _two_patches(gap, seed, amps=(0.35, 1.2)):
    """A field that is zero but for two folded patches of 4 x 4 x 4 vertices, `gap` vertices
    apart along x: a mild one and a severe one."""
    phi = np.zeros((3, 8, 9, 18 + gap))
    rng = np.random.default_rng(seed)
    phi[:, 2:6, 3:7, 3:7] = rng.normal(0, amps[0], (3, 4, 4, 4))
    phi[:, 2:6, 3:7, 7 + gap : 11 + gap] = rng.normal(0, amps[1], (3, 4, 4, 4))
    return phi


@compiled_only
def test_every_active_simplex_around_an_unknown_is_in_the_system(monkeypatch):
    """A settled vertex is not an unknown: the active simplices around it whose vertices are
    all settled are left out of the system, so as an unknown it would move without their
    forces while the merit counts them."""
    real, missing = fl.assemble_slots, []

    def checked(mesh, u, tv, kind, gr, w1, d2, F, rF):
        tva, ka = mesh.simplices(mesh.touching(F))
        own = np.isin(tva, F).any(1)  # touching() lists whole cells
        tva, ka = tva[own], ka[own]
        act = tva[mesh.vols(u, tva, ka) - fl.TAU < mesh.s_hat]
        have = {tuple(row) for row in tv.tolist()}
        missing.append(sum(tuple(row) not in have for row in act.tolist()))
        return real(mesh, u, tv, kind, gr, w1, d2, F, rF)

    monkeypatch.setattr(fl, 'assemble_slots', checked)
    out = fl.fsp_local(_two_patches(3, 3), log=None)
    assert len(missing) > 20 and not any(missing)
    assert all_vols(out).min() > fl.TAU
    held = []
    fl.fsp_local(
        _two_patches(3, 1), log=None, on_level=lambda m, f, w, s: held.append(s.get('held', 0))
    )
    assert not any(held)  # with settled unknowns the hold took 54 vertices out at the first level


def test_a_settled_vertex_is_not_an_unknown_on_the_sparse_path_either(monkeypatch):
    phi = _two_patches(3, 3)
    want = fl.fsp_local(phi, log=None)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        got = fl.fsp_local(phi, log=None)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)


def _spoil_right(monkeypatch, split, factor):
    """solve_slots whose direction is multiplied by `factor` on the vertices with x >= split."""
    real = fl.solve_slots

    def spoiled(Hd, cols, rhs, small, cg_max, rtol, stat, mg=0, mg_min=0, coords=None):
        x, n_small, n_big = real(Hd, cols, rhs, small, cg_max, rtol, stat, mg, mg_min, coords)
        vid, shape = coords
        x.reshape(-1, 3)[vid % shape[2] >= split] *= factor
        return x, n_small, n_big

    monkeypatch.setattr(fl, 'solve_slots', spoiled)


@compiled_only
def test_a_direction_that_is_not_finite_stops_its_own_vertices_only(monkeypatch, capsys):
    phi = _two_patches(10, 3)
    start = fl.fsp_local(phi, mus=(), log=None)
    _spoil_right(monkeypatch, 14, np.inf)
    exits = []
    out = fl.fsp_local(
        phi, mus=(0.05,), log=None, on_level=lambda m, f, w, s: exits.append(s.get('exit'))
    )
    assert 'the direction is not finite on' in capsys.readouterr().err
    assert exits[1] == 'retired'  # not 'no length': the patch on the left went on and converged
    left = np.s_[..., :14]
    assert np.linalg.norm((out - phi)[left]) < 0.8 * np.linalg.norm((start - phi)[left])
    assert np.isfinite(out).all() and all_vols(out).min() > fl.TAU


@compiled_only
def test_a_region_at_length_zero_is_not_tried_again(monkeypatch):
    """Its merit at length 0 can differ from the stored one in the last bit (a stored volume
    from before a snap onto the input): that may not end the level for every region."""
    phi = _two_patches(10, 3)
    start = fl.fsp_local(phi, mus=(), log=None)
    _spoil_right(monkeypatch, 14, 1e15)  # every length above 0 is refused on the right
    real = fl.vols_into

    def a_hair_lower(mesh, U, tv, kind, out, rows=None, chunk=3_000_000):
        real(mesh, U, tv, kind, out, rows, chunk)
        if rows is not None:  # a length tried again, the length 0 among them
            out[rows] *= 1 - 1e-9
        return out

    monkeypatch.setattr(fl, 'vols_into', a_hair_lower)
    exits = []
    out = fl.fsp_local(phi, mus=(0.05,), log=None, on_level=lambda m, f, w, s: exits.append(s))
    # the patch on the right is held, the one on the left converges
    assert exits[1]['exit'] == 'retired' and exits[1]['held'] > 0
    left = np.s_[..., :14]
    assert np.linalg.norm((out - phi)[left]) < 0.8 * np.linalg.norm((start - phi)[left])
    assert all_vols(out).min() > fl.TAU


def test_low_after_is_the_rescan():
    rng = np.random.default_rng(31)
    s_hat = 0.05
    vol = fl.TAU + rng.uniform(0.0, 2 * s_hat, 300_000)
    low = fl.low_slack(vol, s_hat)
    assert 0.2 * vol.size < low.size < 0.8 * vol.size
    for step in range(6):
        if step == 0:
            tid = np.empty(0, dtype=np.int64)
        elif step == 1:
            tid = np.arange(vol.size)
        else:
            tid = np.flatnonzero(rng.random(vol.size) < rng.choice([0.001, 0.05, 0.5]))
        v_new = fl.TAU + rng.uniform(0.0, 2 * s_hat, tid.size)
        vol[tid] = v_new
        low = fl.low_after(low, tid, v_new, s_hat)
        want = fl.low_slack(vol, s_hat)
        assert np.array_equal(low, want) and low.dtype == want.dtype


@pytest.mark.parametrize('mesh', [fl.Mesh3((5, 6, 7)), fl.Mesh2((6, 7))])
def test_touching_is_the_sorted_union_of_cells(mesh):
    per = 6 if mesh.dim == 3 else 4
    rng = np.random.default_rng(32)

    def ref(verts):
        shp = mesh.shape
        idx = np.unravel_index(np.asarray(verts), shp)
        cells = []
        for corner in np.ndindex(*(2,) * mesh.dim):
            c = [i - o for i, o in zip(idx, corner)]
            ok = np.ones(len(verts), dtype=bool)
            for ci, s in zip(c, shp):
                ok &= (ci >= 0) & (ci < s - 1)
            flat = np.ravel_multi_index([ci[ok] for ci in c], [s - 1 for s in shp])
            cells.append(flat)
        cells = np.unique(np.concatenate(cells))
        return (cells[:, None] * per + np.arange(per)[None, :]).ravel()

    sets = [
        np.empty(0, dtype=np.int64),
        np.array([0]),
        np.array([mesh.n - 1]),
        np.arange(mesh.n),
    ] + [np.flatnonzero(rng.random(mesh.n) < f) for f in (0.02, 0.2, 0.5)]
    for v in sets + sets[::-1]:
        got = mesh.touching(v)
        want = ref(v)
        assert np.array_equal(got, want) and got.dtype == want.dtype
    assert mesh.touching(np.empty(0)).size == 0  # an empty array of floats
    assert mesh.touching(np.empty(0)).dtype == ref(sets[0]).dtype


@compiled_only
@pytest.mark.parametrize('mesh', [fl.Mesh2((9, 11)), fl.Mesh3((5, 6, 7))])
def test_compiled_regions_number_as_scipy_does(mesh, monkeypatch):
    rng = np.random.default_rng(33)
    for frac in (0.02, 0.1, 0.3, 0.7):
        A = np.flatnonzero(rng.random(mesh.n) < frac)
        if A.size == 0:
            A = np.array([3])
        tv_m, _ = mesh.simplices(np.arange(mesh.n_simp))  # many have no vertex in A
        got = fl.regions(mesh.n, A, tv_m)
        with monkeypatch.context() as m:
            m.setattr(fl, 'COMPILED', False)
            want = fl.regions(mesh.n, A, tv_m)
        assert got[0] == want[0]
        assert np.array_equal(got[1], want[1]) and np.array_equal(got[2], want[2])


@pytest.mark.parametrize('what', ['2d', '3d'])
def test_the_bookkeeping_of_a_step_keeps_the_results(what, monkeypatch):
    """Replaces low_after by a rescan of a shadow of the volumes and compares the results. It
    does not check the kept off_in, loc or the flag arrays: the pinned fields of this file and
    the bit comparisons of the gates guard those."""
    phi = bump() if what == '2d' else _folded_volume()
    want = fl.fsp_local(phi, log=None)
    real_low_slack = fl.low_slack
    state = {}

    def first(vol, s_hat, **kw):
        low = real_low_slack(vol, s_hat, **kw)
        state['vol'] = vol.copy()
        return low

    def rescan(low, tid, v_new, s_hat):
        state['vol'][tid] = v_new
        return real_low_slack(state['vol'], s_hat)

    monkeypatch.setattr(fl, 'low_slack', first)
    monkeypatch.setattr(fl, 'low_after', rescan)
    got = fl.fsp_local(phi, log=None)
    assert np.array_equal(got, want)
