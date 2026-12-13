# Trial of 2026-12-10 (throwaway): one more arm, the two central tetrahedra of the two 5-tet
# splits of a cell (with the 8 corner tetrahedra: the ten conditions of Liu et al.).
#   python central_trial.py ARM path tag [out_dir]
#   ARM = 6 | 14 | 16  compiled path, fsp_tets_b.py under that table (6 and 14: a check that
#                      the copy gives the stored outputs of fsp_tets.py); records in runs_b/
#         c35          NumPy path: the cell elements of c33 (the 27 coefficients + the six) +
#                      the two central tetrahedra; records in runs_numpy_b/
#   python central_trial.py selfcheck
# Counts as tets_trial.py, plus the central tetrahedra and the ten (other_measures.py).
# A central tetrahedron has rest volume 1/3 and enters with the factor 1/2: rest value 1/6.
import json
import os
import sys
import time

ARM = sys.argv[1]
CELL = ARM.startswith('c') or ARM == 'selfcheck'
if CELL:
    os.environ['FSP_COMPILED'] = '0'
os.environ['FSP_TETS'] = '6' if CELL else ARM
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tets_trial as T  # noqa: E402  (sets the thread variables and the paths; its ARM is not used)

import numpy as np  # noqa: E402
from other_measures import cell_measures  # noqa: E402

CENTRAL = [(1, 2, 4, 7), (0, 3, 5, 6)]


def central_kinds(C):
    """The two central tetrahedra as kinds of cell_mesh.py. A member there is three edges by
    index into the module's edge lists, so a tetrahedron's three edges from its first vertex
    are appended to those lists; the element arithmetic is generic in the corner pairs."""
    kinds = []
    for a, b, c, d in CENTRAL:
        det0 = np.linalg.det(C.CORNER[[b, c, d]] - C.CORNER[a])  # +-2
        C.ZE.append((a, b))
        C.YE.append((a, c))
        C.XE.append((a, d))
        kinds.append([(1.0 / det0, (len(C.ZE) - 1, len(C.YE) - 1, len(C.XE) - 1))])
    return kinds


def selfcheck():
    """The two kinds are cell_measures' central tetrahedra; gradients and Hessians agree with
    central differences."""
    import cell_mesh as C

    class Base:
        s_hat, tol, refine, hold = 0.05, 1e-3, 2, 0.1

    rng = np.random.default_rng(5)
    shape = (4, 5, 6)
    u = rng.normal(0, 0.4, (3, *shape))
    U = u.reshape(3, -1).T.copy()
    mesh = C.make_mesh(central_kinds(C), Base)(shape)
    tv, kind = mesh.simplices(np.arange(mesh.n_simp))
    assert mesh.n_simp == 2 * 3 * 4 * 5
    assert all(len(set(r)) == 4 for r in tv.tolist())  # exactly the tet's four vertices
    assert np.allclose(mesh.vols(np.zeros_like(U), tv, kind), 1 / 6, atol=1e-15)
    v = mesh.vols(U, tv, kind).reshape(-1, 2)
    cen = cell_measures(u[0], u[1], u[2])[3]
    assert np.allclose(6.0 * v.min(1), cen.ravel(), atol=1e-12), np.abs(6 * v.min(1) - cen.ravel()).max()
    assert (cen <= 0).any() and (cen > 0).any()  # the field exercises both signs
    _, g = mesh.vols_grads(U, tv, kind)
    Hs = mesh.vols_hess(U, tv, kind)
    assert np.abs(Hs - Hs.transpose(0, 2, 1)).max() < 1e-14
    h = 1e-5
    for r in range(0, mesh.n_simp, 7):  # both kinds: the step is odd
        one = slice(r, r + 1)
        for s in range(8):
            vid = tv[r, s]
            same = np.flatnonzero(tv[r] == vid)
            for p in range(3):
                Up, Um = U.copy(), U.copy()
                Up[vid, p] += h
                Um[vid, p] -= h
                fd = (mesh.vols(Up, tv[one], kind[one]) - mesh.vols(Um, tv[one], kind[one]))[0] / (2 * h)
                assert abs(fd - g[r, same, p].sum()) < 1e-8, (r, s, p)
                gp = mesh.vols_grads(Up, tv[one], kind[one])[1][0]
                gm = mesh.vols_grads(Um, tv[one], kind[one])[1][0]
                fdh = ((gp - gm) / (2 * h)).ravel()
                assert np.abs(fdh - Hs[r][:, 3 * same + p].sum(1)).max() < 1e-7, (r, s, p)
    print('central_trial self-check ok')


def main():
    path, tag = sys.argv[2], sys.argv[3]
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'runs_numpy_b' if CELL else 'runs_b')
    os.makedirs(out_dir, exist_ok=True)
    import fsp_tets_b as F

    assert F.COMPILED != CELL
    if CELL:
        import cell_mesh as C

        assert ARM == 'c35'
        F.Mesh3 = C.make_mesh(C.KINDS['c33'] + central_kinds(C), F.Mesh3)
        F.HESS_CHUNK = 20_000  # 24 x 24 Hessians: a chunk of 20,000 is about 100 MB
    phi = np.load(path).astype(np.float64)
    levels, lines = [], []

    def on_level(mu, _out, wall, stat):
        levels.append(dict(mu=mu, wall_s=wall, **stat))

    t0 = time.perf_counter()
    out = F.fsp_local(phi, on_level=on_level, log=lines.append)
    rec = dict(
        arm=ARM, tag=tag, path=path, shape=list(phi.shape[1:]), wall_s=time.perf_counter() - t0,
        code=F.CODE, compiled=F.COMPILED, newton=levels[-1]['newton'], cg=levels[-1]['cg'],
        mg=levels[-1]['mg'], trials=levels[-1]['trials'], levels=levels,
    )  # fmt: skip
    np.save(os.path.join(out_dir, f'{tag}_a{ARM}.npy'), out)
    with open(os.path.join(out_dir, f'{tag}_a{ARM}.log'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    rec.update(T.measure(phi, out))
    _, cmin, _, cen = cell_measures(out[0], out[1], out[2])
    rec.update(
        central_cells=int((cen <= 0).sum()),  # cells with a central tetrahedron <= 0
        central_min=float(cen.min()),  # as a multiple of its rest value (the wall: 0.0606)
        ten_cells=int(((cmin <= 0) | (cen <= 0)).sum()),  # cells failing any of the ten
    )
    with open(os.path.join(out_dir, f'{tag}_a{ARM}.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(
        f'{tag} arm {ARM}: newton {rec["newton"]} wall {rec["wall_s"]:.1f}s L2 {rec["l2"]:.3f} | '
        f'6-tet folds {rec["folds"]} min {rec["min_vol"]:+.5f} | below 0.01: t6 {rec["t6_lt_thr"]} t14 {rec["t14_lt_thr"]} '
        f't32 {rec["t32_lt_thr"]} | ten: {rec["ten_cells"]} (central {rec["central_cells"]}, min {rec["central_min"]:+.4f}) | '
        f'usual check {rec["cd_le0"]} | whole cell: corner {rec["wc_corner"]} inside {rec["wc_inside"]} '
        f'undecided {rec["wc_undecided"]} (coef<=0 {rec["wc_coef_le0"]}, min {rec["wc_coef_min"]:+.4f})',
        flush=True,
    )


if __name__ == '__main__':
    selfcheck() if ARM == 'selfcheck' else main()
