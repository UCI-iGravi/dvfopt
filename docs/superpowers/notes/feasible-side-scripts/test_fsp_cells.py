"""Tests of conditions='all' (the 35 conditions a cell) and of what must not change under
conditions='six'. Run from the root of the main checkout, as test_fsp_scripts.py."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fsp_local as fl
import six_baselines as sb

TRIAL = Path('benchmarks/output/feasible_side_tets_trial')
compiled_only = pytest.mark.skipif(not fl.COMPILED, reason='needs numba (the compiled path)')
crops = pytest.mark.skipif(
    os.environ.get('FSP_CROPS') != '1', reason='FSP_CROPS=1 runs the 14 crops (about 5 minutes)'
)


@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CASES))
def test_the_six_give_their_baselines_bit_for_bit(name):
    path = sb.OUT / f'cells_six_{name}.npy'
    if not path.exists():
        pytest.skip(f'no baseline {path}')
    np.testing.assert_array_equal(sb.CASES[name](), np.load(path))


@crops
@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CROP_FILES))
def test_the_six_give_the_trial_records_on_the_crops(name):
    want = TRIAL / 'runs_c' / f'{name}_a6.npy'
    if not want.exists():
        pytest.skip(f'no record {want}')
    np.testing.assert_array_equal(fl.fsp_local(sb.crop(name), log=None), np.load(want))


def test_the_counting_scripts_return_what_they_print(tmp_path, capsys):
    import other_measures as om
    import whole_cell as wc

    f = np.random.default_rng(5).normal(0, 0.45, (3, 7, 8, 9))
    tot, mins = om.measure(f)
    assert tot == dict(
        cd_nonpos=25, cd_lt001=27, kuhn_nonpos=231, kuhn_lt001=243,
        corner_cells=264, corner_dets=522, central_cells=47, ten_cells=267,
    )  # fmt: skip
    assert mins == pytest.approx(
        dict(cd=-3.2056, kuhn=-4.18653, corner=-5.0510, central=-1.3972), abs=6e-5
    )
    n, lo = wc.count(f)
    assert n == dict(pos0=52, pos_bis=17, fold_corner=264, fold_inside=3, und=0)
    assert lo == pytest.approx(-5.0510, abs=6e-5)
    np.save(tmp_path / 'f.npy', f)
    assert om.run(str(tmp_path / 'f.npy')) == (tot, mins)
    assert wc.run(str(tmp_path / 'f.npy')) == (n, lo)
    out = capsys.readouterr().out
    for line in (
        '  central-difference Jacobian: 25 voxels <= 0, 27 below 0.01, min -3.2056 (of 504 voxels)',
        '  Kuhn 6 tets (the certificate): 231 cells <= 0, 243 with a volume below 0.01 '
        '(a determinant below 0.06), min determinant -4.18653 (of 336 cells)',
        '  8 corner Jacobians: 264 cells with one <= 0 (78.57143 %), 522 determinants <= 0, min -5.0510',
        '  2 central tets: 47 cells with one <= 0, min -1.3972',
        '  any of the ten (corners + central): 267 cells (79.46429 %)',
        '  proven positive on the whole cell: 69 (52 at once, 17 after bisection)',
        '  folded (a point with Jacobian <= 0): 267 (79.46429 %): 264 at a corner, 3 only inside the cell',
        '  undecided: 0; smallest Bernstein coefficient -5.0510',
    ):
        assert line in out, line
    om.selfcheck()
    wc.selfcheck()


def test_the_six_below_the_threshold_are_counted_on_the_scale_of_the_certificate():
    """The certificate's 0.01 bounds a tetrahedron VOLUME (identity 1/6). other_measures holds
    the six as determinants (identity 1, 6 x the volume), so its count compares with 0.06."""
    import other_measures as om

    from dvfopt.jacobian.tetrahedron_sign import six_tet_min_volume_3d

    # x -> 0.03 x: every tetrahedron has determinant 0.03 and volume 0.005, so every cell is
    # below the certificate's 0.01 without being inverted (and 0.03 is not below 0.01)
    f = np.zeros((3, 4, 5, 6))
    f[2] = -0.97 * np.arange(6.0)
    tot, mins = om.measure(f)
    assert (tot['kuhn_nonpos'], tot['kuhn_lt001']) == (0, 3 * 4 * 5)
    assert mins['kuhn'] == pytest.approx(0.03)
    # on a rough field: the count of the package's own certificate kernel
    g = np.random.default_rng(5).normal(0, 0.45, (3, 7, 8, 9))
    assert om.measure(g)[0]['kuhn_lt001'] == int((six_tet_min_volume_3d(g) < 0.01).sum())


@compiled_only
@pytest.mark.parametrize('start', ['identity', 'multiscale'])
def test_the_start_alone_keeps_no_value_per_tetrahedron(monkeypatch, start):
    phi = sb.noise((3, 9, 10, 11), 5, 2.5)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = fl.fsp_local(phi, mus=(), start=start, log=None)

    def stored(*a):
        raise AssertionError('the start alone kept a value per tetrahedron')

    monkeypatch.setattr(fl, '_inflate_loop', stored)
    lines = []
    got = fl.fsp_local(phi, mus=(), start=start, log=lines.append)
    np.testing.assert_array_equal(got, want)
    assert 'min=+' in lines[0]


@compiled_only
def test_inflate_without_values_moves_the_vertices_as_with_them(monkeypatch):
    phi = sb.noise((3, 6, 7, 8), 3, 2.5)
    mesh = fl.Mesh3(phi.shape[1:])
    u_in = phi.reshape(3, mesh.n).T.copy()
    ua, ub = np.zeros_like(u_in), np.zeros_like(u_in)
    vol = np.full(mesh.n_simp, mesh.rest)
    # the second call starts from a state that is not the identity
    for target in (0.5 * u_in, u_in):
        pa = fl.inflate(mesh, ua, target, vol, 0.5 * mesh.s_hat)
        pb = fl.inflate(mesh, ub, target, None, 0.5 * mesh.s_hat)
        assert pa == pb
        np.testing.assert_array_equal(ua, ub)
    every = fl.vols_ids_into(mesh, ub, np.arange(mesh.n_simp), np.empty(mesh.n_simp))
    assert fl.min_vol(mesh, ub) == every.min() > fl.TAU
    monkeypatch.setattr(fl, 'COMPILED', False)
    assert fl.min_vol(mesh, ub) == pytest.approx(every.min(), abs=1e-14)
    with pytest.raises(ValueError, match='vol=None'):
        fl.inflate(mesh, ua, u_in, None, 0.5 * mesh.s_hat)


def _cells(shape=(4, 5, 6), seed=3, sigma=0.4, table=None):
    """A displaced grid and every condition of its cell mesh: u, U, mesh, ids, tv, kind."""
    u = sb.noise((3, *shape), seed, sigma)
    mesh = fl.MeshCell(shape, table)
    ids = np.arange(mesh.n_simp)
    return (u, u.reshape(3, -1).T.copy(), mesh, ids, *mesh.simplices(ids))


def _member_hess(U, mesh, v0, w, trio):
    """Hessian (24 x 24) of w / 6 * det(e1, e2, e3) in the displacements of the 8 corners of
    the cell with base vertex v0, written out from the definition."""
    edges = mesh.table[1]
    E = [
        fl.CORNER[b] - fl.CORNER[a] + (U[v0 + mesh.off[b]] - U[v0 + mesh.off[a]])
        for a, b in (edges[g] for g in trio)
    ]

    def skew(a):
        return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

    s1, s2, s3 = (skew(e) for e in E)
    o, c = np.zeros((3, 3)), w / 6.0
    He = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
    dm = np.zeros((8, 3))
    for e, g in enumerate(trio):
        a, b = edges[g]
        dm[a, e] -= 1.0
        dm[b, e] += 1.0
    K = np.kron(dm, np.eye(3))
    return K @ He @ K.T


def _psd_reference(U, mesh, tv, kind, w1):
    """Per simplex: the sum over its members of the positive semi-definite part of w1 times
    the member's Hessian, by eigen-decomposition (24 x 24, by corner)."""
    out = np.zeros((len(kind), 24, 24))
    for t, q in enumerate(kind):
        v0 = tv[t, 0] - mesh.koff0[q]
        for w, trio in mesh.table[0][q]:
            lam, Q = np.linalg.eigh(w1[t] * _member_hess(U, mesh, v0, w, trio))
            out[t] += (Q * np.maximum(lam, 0.0)) @ Q.T
    return out


def test_the_35_conditions_are_the_tests_of_the_independent_code(monkeypatch):
    import other_measures as om
    import whole_cell as wc

    from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions, six_tet_min_volume_3d

    monkeypatch.setattr(fl, 'COMPILED', False)
    u, U, mesh, ids, tv, kind = _cells()
    ncell = 3 * 4 * 5
    assert (mesh.nq, mesh.n_simp, mesh.slot_off.size) == (35, 35 * ncell, 27)
    assert (tv.dtype, kind.dtype) == (np.int32, np.int8)
    v = mesh.vols(U, tv, kind).reshape(ncell, 35)
    pos = _voxel_corner_positions(u[0], u[1], u[2]).reshape(8, 3, -1)
    B = wc.to_bernstein(wc.jac_values(pos)).reshape(27, ncell).T
    assert np.abs(6.0 * v[:, :27] - B).max() < 1e-12  # the 27 coefficients
    kuhn, cmin, _nbad, cen = om.cell_measures(u[0], u[1], u[2])
    corner = [9 * a + 3 * b + c for a in (0, 2) for b in (0, 2) for c in (0, 2)]
    assert np.abs(6.0 * v[:, corner].min(1) - cmin.ravel()).max() < 1e-12  # the 8 corners
    assert np.abs(6.0 * v[:, 27:33].min(1) - kuhn.ravel()).max() < 1e-12  # the six
    assert np.abs(v[:, 27:33].min(1) - six_tet_min_volume_3d(u).ravel()).max() < 1e-12
    assert np.abs(6.0 * v[:, 33:].min(1) - cen.ravel()).max() < 1e-12  # the central pair
    assert np.abs(mesh.vols(np.zeros_like(U), tv, kind) - 1 / 6).max() < 1e-15
    six = fl.MeshCell((4, 5, 6), fl.CELL_SIX)
    tv6, k6 = six.simplices(np.arange(six.n_simp))
    assert six.nq == 6 and all(len(set(r)) == 4 for r in tv6.tolist())
    assert np.abs(six.vols(U, tv6, k6) - v[:, 27:33].ravel()).max() < 1e-12


def test_the_cell_reference_has_the_derivatives_of_its_values(monkeypatch):
    monkeypatch.setattr(fl, 'COMPILED', False)
    u, U, mesh, ids, tv, kind = _cells()
    rng = np.random.default_rng(0)
    rows = np.unique(np.concatenate([rng.choice(ids.size, 40, replace=False), np.arange(35)]))
    tv, kind = tv[rows], kind[rows]
    _v, g = mesh.vols_grads(U, tv, kind)
    Hs = mesh.vols_hess(U, tv, kind)
    assert np.abs(Hs - Hs.transpose(0, 2, 1)).max() < 1e-14
    h = 1e-5
    for r in range(rows.size):
        one = slice(r, r + 1)
        for vid in np.unique(tv[r]):
            same = np.flatnonzero(tv[r] == vid)  # the slots that hold this vertex add up
            for p in range(3):
                Up, Um = U.copy(), U.copy()
                Up[vid, p] += h
                Um[vid, p] -= h
                fd = (mesh.vols(Up, tv[one], kind[one]) - mesh.vols(Um, tv[one], kind[one]))[0]
                assert abs(fd / (2 * h) - g[r, same, p].sum()) < 1e-8
                gp = mesh.vols_grads(Up, tv[one], kind[one])[1][0]
                gm = mesh.vols_grads(Um, tv[one], kind[one])[1][0]
                fdh = ((gp - gm) / (2 * h)).ravel()
                assert np.abs(fdh - Hs[r][:, 3 * same + p].sum(1)).max() < 1e-7
    w1 = np.where(np.arange(rows.size) % 2, 0.4, -0.7)
    P = mesh.psd_hess(U, tv, kind, w1)
    assert np.abs(P - _psd_reference(U, mesh, tv, kind, w1)).max() < 1e-12


def test_a_thin_grid_has_no_cell_mesh():
    for shape in ((6, 2, 8), (6, 7, 2)):
        with pytest.raises(ValueError, match=r"conditions='all'.*3 voxels"):
            fl.MeshCell(shape)
    assert fl.MeshCell((2, 3, 3)).n_simp == 35 * 4  # one layer of cells is a mesh
    with pytest.raises(ValueError, match=r'2\*\*31'):
        fl.MeshCell((2048, 1024, 1024))  # refused before anything is allocated


@compiled_only
@pytest.mark.parametrize('table', ['CELL_ALL', 'CELL_SIX'])
def test_the_compiled_cell_values_and_gradients_are_the_reference(monkeypatch, table):
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25, table=getattr(fl, table))
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        tv0, kind0 = mesh.simplices(ids)
        v0, g0 = mesh.vols_grads(U, tv0, kind0)
        low0 = fl.min_vol(mesh, U)
    assert (tv.dtype, kind.dtype) == (tv0.dtype, kind0.dtype) == (np.int32, np.int8)
    assert (tv == tv0).all() and (kind == kind0).all()
    va, gr = mesh.vols_grads(U, tv, kind)
    assert np.abs(va - v0).max() < 1e-12 and np.abs(gr - g0).max() < 1e-12
    some = np.sort(np.random.default_rng(1).choice(ids.size, ids.size // 3, replace=False))
    v1 = fl.vols_into(mesh, U, tv, kind, np.empty(ids.size))
    v2 = fl.vols_into(mesh, U, tv, kind, np.full(ids.size, np.nan), rows=some)
    v3 = fl.vols_ids_into(mesh, U, ids, np.empty(ids.size))
    v4 = fl.vols_ids_into(mesh, U, some, np.full(ids.size, np.nan))
    assert (v1 == va).all() and (v1 == v3).all() and (v1 == mesh.vols(U, tv, kind)).all()
    assert (v2[some] == v1[some]).all() and (v4[some] == v1[some]).all()
    assert np.isnan(np.delete(v2, some)).all() and np.isnan(np.delete(v4, some)).all()
    assert fl.min_vol(mesh, U) == v1.min() and abs(low0 - v1.min()) < 1e-12


@compiled_only
def test_the_regions_of_cell_conditions_are_the_generic_ones(monkeypatch):
    _u, _U, mesh, ids, tv, _kind = _cells()
    rng = np.random.default_rng(2)
    A = np.sort(rng.choice(mesh.n, mesh.n // 5, replace=False))
    sub = np.sort(rng.choice(ids.size, ids.size // 6, replace=False))
    got = fl.regions(mesh.n, A, tv[sub])
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want = fl.regions(mesh.n, A, tv[sub])
    assert got[0] == want[0] > 1
    assert (got[1] == want[1]).all() and (got[2] == want[2]).all()


def _dense(Hd, cols):
    """The matrix that block slots hold, dense."""
    H = np.zeros((3 * Hd.shape[0], 3 * Hd.shape[0]))
    for r, s in np.argwhere(cols >= 0):
        H[3 * r : 3 * r + 3, 3 * cols[r, s] : 3 * cols[r, s] + 3] += Hd[r, s]
    return H


def _dense_reference(U, mesh, tv, kind, gr, w1, d2, F, rF):
    """I + the sum over simplices of (member-wise positive part of w1 * Hess + d2 * g g^T),
    and r + the sum of w1 * g, on the free vertices F, by dense algebra."""
    lf = np.full(mesh.n, -1)
    lf[F] = np.arange(F.size)
    H, g = np.eye(3 * F.size), rF.ravel().copy()
    P = _psd_reference(U, mesh, tv, kind, w1)
    for t in range(len(kind)):
        gt = gr[t].ravel()
        El = P[t] + d2[t] * np.outer(gt, gt)
        loc = lf[tv[t, 0] - mesh.koff0[kind[t]] + mesh.off]  # by corner: no id twice
        idx = (3 * loc[:, None] + np.arange(3)).ravel()
        ok = np.repeat(loc >= 0, 3)
        H[np.ix_(idx[ok], idx[ok])] += El[np.ix_(ok, ok)]
        g[idx[ok]] += w1[t] * gt[ok]
    return H, g


def _system(mesh, U, tv, kind, seed):
    """An active set, weights and free vertices for an assembly: tv, kind, gr, w1, d2, F, rF."""
    rng = np.random.default_rng(seed)
    act = np.sort(rng.choice(len(kind), len(kind) // 4, replace=False))
    _va, gr = mesh.vols_grads(U, tv[act], kind[act])
    w1 = -rng.uniform(0.1, 1.0, act.size)
    w1[::7] = 0.0  # simplices without a first weight
    d2 = rng.uniform(0.1, 1.0, act.size)
    F = np.sort(rng.choice(mesh.n, mesh.n // 2, replace=False))
    return tv[act], kind[act], gr, w1, d2, F, rng.normal(0, 1, (F.size, 3))


@compiled_only
def test_the_cell_assembly_is_dense_algebra():
    _u, U, mesh, _ids, tv, kind = _cells(seed=11, sigma=0.25)
    tva, ka, gra, w1, d2, F, rF = _system(mesh, U, tv, kind, 5)
    Hd, cols, g = fl.assemble_slots(mesh, U, tva, ka, gra, w1, d2, F, rF)
    Hr, gref = _dense_reference(U, mesh, tva, ka, gra, w1, d2, F, rF)
    Hc = _dense(Hd, cols)
    assert Hd.shape[1:] == (27, 3, 3)
    assert np.abs(Hc - Hr).max() < 1e-13 * max(1.0, np.abs(Hr).max())
    assert np.abs(g - gref).max() < 1e-13 * max(1.0, np.abs(gref).max())
    assert np.linalg.eigvalsh(Hc).min() > 0.99  # the identity plus positive semi-definite terms
    rr, ss = np.nonzero(cols >= 0)
    assert (F[cols[rr, ss]] - F[rr] == mesh.slot_off[ss]).all()


@compiled_only
def test_the_compiled_curvature_is_the_member_wise_positive_part():
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25)
    rng = np.random.default_rng(6)
    rows = np.unique(np.concatenate([rng.choice(ids.size, 60, replace=False), np.arange(35)]))
    F, rF = np.arange(mesh.n), np.zeros((mesh.n, 3))
    for w in (-0.7, 0.4):
        for r in rows:  # one condition at a time: the matrix less the identity is its term
            one, w1 = slice(r, r + 1), np.array([w])
            Hd, cols, _g = fl.assemble_slots(
                mesh, U, tv[one], kind[one], np.zeros((1, 8, 3)), w1, np.zeros(1), F, rF
            )
            P = _dense(Hd, cols) - np.eye(3 * mesh.n)
            base = tv[r, 0] - mesh.koff0[kind[r]]
            idx = (3 * (base + mesh.off)[:, None] + np.arange(3)).ravel()
            want = _psd_reference(U, mesh, tv[one], kind[one], w1)[0]
            assert np.abs(P[np.ix_(idx, idx)] - want).max() < 1e-12
            P[np.ix_(idx, idx)] = 0.0
            assert not P.any()


@compiled_only
def test_the_six_as_cell_conditions_are_the_six_as_tetrahedra():
    shape = (4, 5, 6)
    U = sb.noise((3, *shape), 11, 0.25).reshape(3, -1).T.copy()
    m3, mc = fl.Mesh3(shape), fl.MeshCell(shape, fl.CELL_SIX)
    ids = np.arange(m3.n_simp)
    tv3, k3 = m3.simplices(ids)
    tvc, kc = mc.simplices(ids)
    assert mc.n_simp == m3.n_simp and (k3 == kc).all()
    assert all(set(a) == set(b) for a, b in zip(tv3.tolist(), tvc.tolist(), strict=True))
    v3, g3 = m3.vols_grads(U, tv3, k3)
    vc, gc = mc.vols_grads(U, tvc, kc)
    assert np.abs(v3 - vc).max() < 1e-12
    G3, Gc = np.zeros((ids.size, m3.n, 3)), np.zeros((ids.size, m3.n, 3))
    np.add.at(G3, (ids[:, None], tv3), g3)  # by vertex: the two meshes order their slots apart
    np.add.at(Gc, (ids[:, None], tvc), gc)
    assert np.abs(G3 - Gc).max() < 1e-12
    rng = np.random.default_rng(4)
    act = np.sort(rng.choice(ids.size, ids.size // 4, replace=False))
    w1 = -rng.uniform(0.1, 1.0, act.size)
    w1[::7] = 0.0
    d2 = rng.uniform(0.1, 1.0, act.size)
    F = np.sort(rng.choice(m3.n, m3.n // 2, replace=False))
    rF = rng.normal(0, 1, (F.size, 3))
    H3, c3, r3 = fl.assemble_slots(m3, U, tv3[act], k3[act], g3[act], w1, d2, F, rF)
    Hc, cc, rc = fl.assemble_slots(mc, U, tvc[act], kc[act], gc[act], w1, d2, F, rF)
    assert np.abs(_dense(H3, c3) - _dense(Hc, cc)).max() < 1e-12
    assert np.abs(r3 - rc).max() < 1e-12


def test_the_numpy_curvature_of_cell_conditions_is_the_member_wise_sum(monkeypatch):
    monkeypatch.setattr(fl, 'COMPILED', False)
    _u, U, mesh, ids, tv, kind = _cells(shape=(3, 4, 4))
    w1 = -np.random.default_rng(7).uniform(0.1, 1.0, ids.size)
    cm = (3 * tv[:, :, None] + np.arange(3)).reshape(ids.size, 24).astype(np.int64)
    P = fl.curvature(mesh, U, tv, kind, w1, cm, np.arange(24), 3 * mesh.n, chunk=50).toarray()
    R = _psd_reference(U, mesh, tv, kind, w1)
    want = np.zeros_like(P)
    for t in range(ids.size):
        idx = (3 * (tv[t, 0] - mesh.koff0[kind[t]] + mesh.off)[:, None] + np.arange(3)).ravel()
        want[np.ix_(idx, idx)] += R[t]
    assert np.abs(P - want).max() < 1e-12


@compiled_only
@pytest.mark.parametrize('sigma', [0.6, 2.5])
def test_the_compiled_cell_start_is_the_numpy_start(monkeypatch, sigma):
    phi = sb.noise((3, 6, 7, 8), 3, sigma)
    mesh = fl.MeshCell(phi.shape[1:])
    u_in = phi.reshape(3, mesh.n).T.copy()
    s_lim = 0.5 * mesh.s_hat

    def start(vol):
        u = np.zeros_like(u_in)
        return u, [fl.inflate(mesh, u, t, vol, s_lim) for t in (0.5 * u_in, u_in)]

    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want, passes = start(np.full(mesh.n_simp, mesh.rest))
    got, again = start(None)
    assert again == passes
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    assert fl.min_vol(mesh, got) - fl.TAU >= s_lim - 1e-12  # no condition ends under the limit
    assert (got != 0).any() and (got != u_in).any()  # it moved, and it was held back


@compiled_only
@pytest.mark.parametrize('scale', [0.5, 30.0])  # an ordinary step, and one of tens of voxels
def test_the_cell_step_length_filter_lies_between_the_direct_bounds(scale):
    _u, U, mesh, ids, tv, kind = _cells(seed=11, sigma=0.25)
    rng = np.random.default_rng(8)
    U1 = U + rng.normal(0, scale, U.shape) * (rng.random((U.shape[0], 1)) < 0.6)
    v = fl.vols_into(mesh, U, tv, kind, np.empty(ids.size))
    ok = np.flatnonzero(v - fl.TAU > 0)
    s_old = (v - fl.TAU)[ok]
    out = np.zeros(ok.size, dtype=np.int64)  # every condition its own region
    fl._crefused(
        U, U1, tv[ok], kind[ok], np.arange(ok.size, dtype=np.int32), s_old,
        fl.KEEP, fl.SKIP_MAX, out, mesh.off, mesh.koff0, mesh.T,
    )  # fmt: skip
    clear, at_all = np.zeros_like(out), np.zeros_like(out)
    live_c, live_a = np.ones(ok.size, dtype=bool), np.ones(ok.size, dtype=bool)
    al = 1.0
    for _ in range(fl.SKIP_MAX):
        vt = fl.vols_into(mesh, U + al * (U1 - U), tv[ok], kind[ok], np.empty(ok.size))
        live_c &= vt - fl.TAU < fl.KEEP * s_old - 1e-5  # refused with room to spare
        live_a &= ~(vt - fl.TAU >= fl.KEEP * s_old)  # refused at all
        clear += live_c
        at_all += live_a
        al *= 0.5
    assert (out <= at_all).all()  # never passes over a length the direct evaluation accepts
    assert out.max() > 0
    if scale < 1:
        assert (out >= clear).all()  # and misses no clear refusal


ZERO = (
    'cd_nonpos', 'kuhn_nonpos', 'corner_cells', 'central_cells', 'ten_cells',
    'fold_corner', 'fold_inside', 'und',
)  # fmt: skip


def counts(field):
    """The eight counts of the code that shares nothing with the solver's kernels."""
    import other_measures as om
    import whole_cell as wc

    both = {**om.measure(field)[0], **wc.count(field)[0]}
    return {k: both[k] for k in ZERO}


def smallest(field):
    """The smallest of the 35 conditions over a (3, D, H, W) field."""
    U = np.ascontiguousarray(field.reshape(3, -1).T)
    return fl.min_vol(fl.MeshCell(field.shape[1:]), U)


def run_all(phi, **kw):
    """fsp_local under conditions='all': the output and the statistics of the last report."""
    last = {}
    out = fl.fsp_local(
        phi, conditions='all', log=None, on_level=lambda m, f, w, s: last.update(s), **kw
    )
    return out, last


def _border():
    f, r = np.zeros((3, 8, 9, 10)), sb.noise((3, 8, 9, 10), 17, 1.2)
    for ax in (1, 2, 3):  # folds in the first and last plane, row and column only
        for end in (0, -1):
            sl = [slice(None)] * 4
            sl[ax] = end
            f[tuple(sl)] = r[tuple(sl)]
    return f


ALL_CASES = {
    'noise': (lambda: sb.noise((3, 10, 12, 11), 1), {}),
    'other_size': (lambda: sb.noise((3, 7, 9, 13), 12), {}),
    'rough': (lambda: sb.noise((3, 8, 9, 10), 13, 1.5), {}),
    'dz0': (sb._dz0, {}),
    'border': (_border, {}),
    'one_layer': (lambda: sb.noise((3, 2, 9, 10), 14), {}),
    'multiscale': (lambda: sb.noise((3, 10, 12, 11), 3), {'start': 'multiscale'}),
    'multigrid': (lambda: sb.noise((3, 8, 10, 9), 15), {'small': 0, 'mg_min': 0}),
    'near': (lambda: sb.noise((3, 8, 9, 10), 7), {'near': 0.03}),
}


@compiled_only
@pytest.mark.parametrize('name', sorted(ALL_CASES))
def test_under_all_an_output_passes_every_test(name):
    make, kw = ALL_CASES[name]
    phi = make()
    out, last = run_all(phi, **kw)
    assert counts(out) == dict.fromkeys(ZERO, 0)
    assert smallest(out) > fl.TAU
    assert last['complete'] and last['smin'] > 0
    assert np.linalg.norm(out - phi) < np.linalg.norm(phi)  # nearer the input than the identity
    if name == 'multigrid':  # every part went to the multigrid, as the same switches do today
        assert last['mg'] > 0 and last['cg'] == 0


class Clock:
    """time.perf_counter replaced by a counter: one second per reading (as the tests of the
    budget in test_fsp_scripts.py)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


@compiled_only
def test_a_run_cut_by_its_budget_passes_every_test(monkeypatch):
    phi = sb.noise((3, 10, 12, 11), 16)
    monkeypatch.setattr(fl.time, 'perf_counter', Clock())
    out, last = run_all(phi, budget=6.5)
    assert last['complete'] is False and last['newton'] > 0  # cut inside the first level
    assert counts(out) == dict.fromkeys(ZERO, 0) and smallest(out) > fl.TAU


@compiled_only
def test_every_accepted_iterate_keeps_every_condition_above_the_wall():
    seen = []
    fl.fsp_local(
        sb.noise((3, 6, 8, 7), 21), conditions='all', log=None, snap_every=1,
        on_level=lambda m, f, w, s: seen.append(smallest(f)),
    )  # fmt: skip
    assert len(seen) > 10 and min(seen) > fl.TAU


@compiled_only
@pytest.mark.parametrize('seed', [31, 32])
def test_the_numpy_path_under_all_agrees_with_the_compiled_path(monkeypatch, seed):
    phi = sb.noise((3, 4, 6, 6), seed)
    got, _ = run_all(phi)
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want, _ = run_all(phi)
    for out in (got, want):
        assert counts(out) == dict.fromkeys(ZERO, 0)
    l2 = np.linalg.norm(want - phi)
    assert abs(np.linalg.norm(got - phi) - l2) <= 1e-3 * l2


@compiled_only
@pytest.mark.parametrize('seed', [1, 3])
def test_the_six_as_cell_conditions_solve_as_the_six_as_tetrahedra(monkeypatch, seed):
    phi = sb.noise((3, 10, 12, 11), seed)
    six = {}
    want = fl.fsp_local(phi, log=None, on_level=lambda m, f, w, s: six.update(s))
    monkeypatch.setattr(fl, 'CELL_ALL', fl.CELL_SIX)  # the cell path, on the six only
    got, cells = run_all(phi)
    assert abs(cells['newton'] - six['newton']) <= 2
    l2 = np.linalg.norm(want - phi)
    assert abs(np.linalg.norm(got - phi) - l2) <= 1e-4 * l2


def test_what_conditions_all_refuses():
    phi = sb.noise((3, 6, 7, 8), 1)
    flat = phi.copy()
    flat[0] = 0.0
    for kw, word in (({'inplane': True}, 'inplane'), ({'wide': 2.0}, 'wide')):
        with pytest.raises(ValueError, match=rf"conditions='all'.*{word}"):
            fl.fsp_local(flat, conditions='all', log=None, **kw)
    with pytest.raises(ValueError, match=r"conditions='all'.*3D"):
        fl.fsp_local(sb.noise((2, 9, 9), 1), conditions='all', log=None)
    with pytest.raises(ValueError, match="'six' or 'all'"):
        fl.fsp_local(phi, conditions='both', log=None)
    for shape in ((3, 6, 2, 8), (3, 6, 7, 2)):  # Review Focus 1
        with pytest.raises(ValueError, match=r"conditions='all'.*3 voxels"):
            fl.fsp_local(sb.noise(shape, 1), conditions='all', log=None)


@compiled_only
def test_a_field_that_passes_the_six_only_is_no_start_under_all():  # Review Focus 2
    phi = sb.noise((3, 8, 9, 10), 41)
    six = fl.fsp_local(phi, log=None)
    found = counts(six)
    assert found['kuhn_nonpos'] == 0 and any(found.values())  # the six pass, another test fails
    with pytest.raises(ValueError, match="not certified under conditions='all'"):
        fl.fsp_local(phi, conditions='all', init=six, mus=(0.05,), log=None)


@compiled_only
def test_a_field_that_already_passes_comes_back_as_it_went_in():  # Review Focus 5
    phi = sb.noise((3, 8, 9, 10), 51, 0.01)
    assert counts(phi) == dict.fromkeys(ZERO, 0)
    np.testing.assert_array_equal(fl.fsp_local(phi, conditions='all', log=None), phi)


@crops
@compiled_only
@pytest.mark.parametrize('name', sorted(sb.CROP_FILES))
def test_the_crops_under_all_pass_every_test_at_the_trial_distance(name):
    rec = TRIAL / 'runs_cells_v2' / f'{name}_ac35.json'
    if not rec.exists():
        pytest.skip(f'no record {rec}')
    phi = sb.crop(name)
    out = fl.fsp_local(phi, conditions='all', log=None)
    assert counts(out) == dict.fromkeys(ZERO, 0)
    want = json.loads(rec.read_text())['l2']
    assert abs(np.linalg.norm(out - phi) - want) <= 1e-3 * want


def run_main(monkeypatch, folder, phi, *args):
    """fl.main() on phi in folder, slabs of 6, two levels: the exit status (0, a number, or
    the message of a refusal) and the record, if there is one."""
    folder.mkdir(exist_ok=True)
    np.save(folder / 'in.npy', phi)
    argv = ['fsp_local.py', str(folder / 'in.npy'), 'run', 'slab=6', 'mus=0.05,0.01']
    monkeypatch.setattr(sys, 'argv', [*argv, f'out={folder / "out"}', *args])
    status = 0
    try:
        fl.main()
    except SystemExit as stop:
        status = stop.code
    rec = folder / 'out' / 'run.json'
    return status, json.loads(rec.read_text()) if rec.exists() else None


class Stop(Exception):
    pass


def lost_run(monkeypatch, folder, phi, *args, after=0.05):
    """A command-line run in folder that ended, as a lost run does, once the report of level
    `after` was written."""
    real = fl.fsp_slabs

    def slabs(phi, slab, on_level=None, **kw):
        def report(m, f, w, s):
            on_level(m, f, w, s)
            if m == after:
                raise Stop

        return real(phi, slab, on_level=report, **kw)

    with monkeypatch.context() as m:
        m.setattr(fl, 'fsp_slabs', slabs)
        with pytest.raises(Stop):
            run_main(m, folder, phi, *args)


def held(name):
    """os.replace that refuses to move a file onto `name`, as the system does while another
    program holds that file open."""
    real = os.replace

    def replace(src, dst, *a, **k):
        if os.path.basename(os.fspath(dst)) == name:
            raise PermissionError(13, 'held (test)')
        return real(src, dst, *a, **k)

    return replace


@compiled_only
def test_a_slab_run_under_all_passes_every_test_whatever_the_workers():
    phi = sb.noise((3, 14, 9, 10), 7)
    two = fl.fsp_slabs(phi, 6, conditions='all', workers=2, log=None)
    assert counts(two) == dict.fromkeys(ZERO, 0) and smallest(two) > fl.TAU
    np.testing.assert_array_equal(fl.fsp_slabs(phi, 6, conditions='all', workers=3, log=None), two)
    one = fl.fsp_slabs(phi, 6, conditions='all', log=None)
    assert counts(one) == dict.fromkeys(ZERO, 0)
    with pytest.raises(ValueError, match=r"conditions='all'.*inplane"):
        fl.fsp_slabs(phi, 6, conditions='all', inplane=True, log=None)


@compiled_only
def test_the_command_line_under_all_counts_every_test(monkeypatch, tmp_path, capsys):
    phi = sb.noise((3, 14, 9, 10), 7)
    status, rec = run_main(monkeypatch, tmp_path / 'all', phi, 'conditions=all')
    assert status == 0 and fl.TESTS_ZERO == ZERO
    assert rec['opts'] == {'mus': [0.05, 0.01], 'slab': 6, 'conditions': 'all'}
    assert {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    assert rec['tests']['min_bernstein'] > 6 * fl.THR
    assert [r['mu'] for r in rec['levels']] == ['inflate', 0.05, 0.01]
    assert all(r['min_cond'] > fl.TAU for r in rec['levels'])
    out = capsys.readouterr().out
    assert 'run passes the six, the ten, the usual check and the whole-cell test' in out
    assert out.count('| all conditions min +') == 3
    assert counts(np.load(tmp_path / 'all' / 'out' / 'run.npy')) == dict.fromkeys(ZERO, 0)
    # under the six the record is today's, with or without the option
    for folder, args in (('six', ()), ('six2', ('conditions=six',))):
        status, rec = run_main(monkeypatch, tmp_path / folder, phi, *args)
        assert status == 0 and rec['opts'] == {'mus': [0.05, 0.01], 'slab': 6}
        assert 'tests' not in rec and all('min_cond' not in r for r in rec['levels'])
    assert 'all conditions' not in capsys.readouterr().out
    status, rec = run_main(monkeypatch, tmp_path / 'bad', phi, 'conditions=all', 'inplane=1')
    assert "conditions='all'" in str(status) and rec is None


@compiled_only
def test_a_saved_run_is_not_continued_under_the_other_conditions(monkeypatch, tmp_path):
    phi = sb.noise((3, 14, 9, 10), 7)  # Review Focus 3
    lost_run(monkeypatch, tmp_path / 'six', phi)
    status, _ = run_main(monkeypatch, tmp_path / 'six', phi, 'resume=1', 'conditions=all')
    assert 'other options' in str(status)
    status, rec = run_main(monkeypatch, tmp_path / 'six', phi, 'resume=1', 'conditions=six')
    assert status == 0 and 'conditions' not in rec['opts']  # a record without it is the six
    lost_run(monkeypatch, tmp_path / 'start', phi, after='inflate')  # only the start is saved
    status, _ = run_main(monkeypatch, tmp_path / 'start', phi, 'resume=1', 'conditions=all')
    assert 'other options' in str(status)
    lost_run(monkeypatch, tmp_path / 'all', phi, 'conditions=all')
    status, _ = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1')
    assert 'other options' in str(status)
    status, rec = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1', 'conditions=all')
    assert status == 0 and {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    run_main(monkeypatch, tmp_path / 'whole', phi, 'conditions=all')
    np.testing.assert_array_equal(
        np.load(tmp_path / 'all' / 'out' / 'run.npy'),
        np.load(tmp_path / 'whole' / 'out' / 'run.npy'),
    )
    again, rec2 = run_main(monkeypatch, tmp_path / 'all', phi, 'resume=1', 'conditions=all')
    assert again == 0 and rec2 == rec  # a finished run, counted again: the same record


@compiled_only
def test_a_failed_count_ends_the_run_with_status_4(monkeypatch, tmp_path, capsys):
    import other_measures as om

    phi = sb.noise((3, 14, 9, 10), 7)  # Review Focus 4
    monkeypatch.setattr(os, 'replace', held('run.npy'))
    status, rec = run_main(monkeypatch, tmp_path / 'held', phi, 'conditions=all')
    assert status == 3  # the counts pass; the result is whole in the saved file
    assert {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    assert counts(np.load(tmp_path / 'held' / 'out' / rec['field'])) == dict.fromkeys(ZERO, 0)
    real = om.measure

    def two_voxels(f, layers=12):
        tot, mins = real(f, layers)
        return {**tot, 'cd_nonpos': 2}, mins

    monkeypatch.setattr(om, 'measure', two_voxels)
    capsys.readouterr()
    status, rec = run_main(monkeypatch, tmp_path / 'bad', phi, 'conditions=all')
    assert status == 4 and rec['tests']['cd_nonpos'] == 2  # a failed count wins over "held"
    err = capsys.readouterr().err
    assert 'run does NOT pass every test' in err and 'is NOT it' in err
    assert (tmp_path / 'bad' / 'out' / rec['field']).exists()


# The case 'border' is sensitive to rounding alone (measured 2026-12-11: moving one input
# value by one unit in the last place moves its L2 by up to 6.9e-5 relative, and a correct
# reordering of the assembly's sums moved it by 1.5e-4, with the assembly equal to dense
# algebra to 1e-13 and the other seven cases within 5e-8). So if only 'border' fails after a
# change that rounds otherwise (numba, LAPACK, an order of summation), check the other seven
# cases and test_the_cell_assembly_is_dense_algebra, then pin 'border' again on purpose.
PINNED = {  # name -> (Newton steps, L2), measured before the assembly was changed
    'border': (39, 20.419546916667944),
    'dz0': (20, 8.441321397728485),
    'multigrid': (24, 11.599234669508895),
    'multiscale': (25, 16.603333106565863),
    'noise': (24, 16.316063261107182),
    'one_layer': (21, 4.88870867225199),
    'other_size': (24, 12.975298696793558),
    'rough': (46, 46.26098563429806),
}


@compiled_only
@pytest.mark.parametrize('name', sorted(PINNED))
def test_the_assembly_gives_the_pinned_results(name):
    make, kw = ALL_CASES[name]
    phi = make()
    out, last = run_all(phi, **kw)
    newton, l2 = PINNED[name]
    assert abs(last['newton'] - newton) <= 2
    assert abs(np.linalg.norm(out - phi) - l2) <= 1e-4 * l2


@compiled_only
def test_completing_the_solve_near_the_wall_runs_under_all(monkeypatch):
    seen, real = [], fl.complete_near_wall

    def spy(Hd, cols, b, x, F, tv, gr, sa, near):
        seen.append(tv.shape[1])
        return real(Hd, cols, b, x, F, tv, gr, sa, near)

    monkeypatch.setattr(fl, 'complete_near_wall', spy)
    make, kw = ALL_CASES['near']
    out, _ = run_all(make(), **kw)
    assert seen and set(seen) == {8}
    assert counts(out) == dict.fromkeys(ZERO, 0)


@compiled_only
def test_the_compiled_cell_start_with_values_is_the_numpy_start(monkeypatch):
    phi = sb.noise((3, 6, 7, 8), 3, 0.6)
    mesh = fl.MeshCell(phi.shape[1:])
    u_in = phi.reshape(3, mesh.n).T.copy()
    s_lim = 0.5 * mesh.s_hat

    def start():
        u = np.zeros_like(u_in)
        vol = np.full(mesh.n_simp, mesh.rest)
        return u, [fl.inflate(mesh, u, t, vol, s_lim) for t in (0.5 * u_in, u_in)]

    got, passes = start()
    with monkeypatch.context() as m:
        m.setattr(fl, 'COMPILED', False)
        want, again = start()
    assert again == passes
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    assert (got != 0).any()


def test_wide_under_all_nan_is_refused_and_none_is_not():
    with pytest.raises(ValueError, match='wide form'):
        fl._conditions_of('all', 4, False, float('nan'))
    assert fl._conditions_of('all', 4, False, None) is True


@compiled_only
def test_the_command_line_without_slabs_under_all(monkeypatch, tmp_path, capsys):
    np.save(tmp_path / 'in.npy', sb.noise((3, 8, 9, 10), 7))
    argv = ['fsp_local.py', str(tmp_path / 'in.npy'), 'run', 'mus=0.05,0.01', 'conditions=all']
    monkeypatch.setattr(sys, 'argv', [*argv, f'out={tmp_path / "out"}'])
    fl.main()
    rec = json.loads((tmp_path / 'out' / 'run.json').read_text())
    assert {k: rec['tests'][k] for k in ZERO} == dict.fromkeys(ZERO, 0)
    assert all(r['min_cond'] > fl.TAU for r in rec['levels'])
    assert [r['mu'] for r in rec['levels']] == ['inflate', 0.05, 0.01]
    assert 'run passes the six, the ten, the usual check and the whole-cell test' in (
        capsys.readouterr().out
    )


@compiled_only
def test_a_record_without_options_is_not_continued_under_all(monkeypatch, tmp_path):
    phi = sb.noise((3, 14, 9, 10), 7)
    lost_run(monkeypatch, tmp_path / 'old', phi)
    rec_path = tmp_path / 'old' / 'out' / 'run.json'
    rec = json.loads(rec_path.read_text())
    del rec['opts']
    rec_path.write_text(json.dumps(rec))
    status, _ = run_main(monkeypatch, tmp_path / 'old', phi, 'resume=1', 'conditions=all')
    assert 'made under the six' in str(status)
    status, _ = run_main(monkeypatch, tmp_path / 'old', phi, 'resume=1')
    assert status == 0


@compiled_only
def test_the_cell_element_never_takes_the_wide_form(monkeypatch):
    monkeypatch.setattr(fl.Mesh3, 'wide', 0.5)
    phi = sb.noise((3, 8, 9, 10), 7)
    out = fl.fsp_local(phi, conditions='all', mus=(0.05,), max_newton=3, log=None)
    assert counts(out) == dict.fromkeys(ZERO, 0)
    with pytest.raises(ValueError):
        fl.fsp_local(phi, conditions='all', wide=-1.0, mus=(0.05,), max_newton=3, log=None)
