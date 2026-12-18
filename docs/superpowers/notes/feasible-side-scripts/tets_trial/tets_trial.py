# Trial of 2026-12-10 (throwaway): the 3D solver with more tetrahedra per cell.
#   python tets_trial.py ARM path tag [out_dir]      ARM = 6 | 14 | 32 | in
# Solves `path` with the scratch copy fsp_tets.py under the table ARM (in: no solve, the input
# itself is counted) and counts the result apart from the solver: the package's 6-tet census,
# an own count of each tetrahedron set from the cell-corner positions, the corner Jacobians,
# the central-difference Jacobian and the whole-cell test of the trilinear map.
# Writes <out_dir>/<tag>_a<ARM>.npy (not for in) and .json.
import itertools
import json
import os
import sys
import time

ARM = sys.argv[1]
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(
    os.path.join(HERE, *['..'] * 4, 'dvfopt-fsp2d', 'docs', 'superpowers', 'notes', 'feasible-side-scripts')
)
sys.path[:0] = [HERE, SCRIPTS]

import numpy as np  # noqa: E402
from dvfopt.jacobian.numpy_jdet import _numpy_jdet_3d  # noqa: E402
from dvfopt.jacobian.tetrahedron_sign import _TET_VERTICES, _voxel_corner_positions  # noqa: E402
from fsp_probe import census  # noqa: E402
from other_measures import cell_measures, det3  # noqa: E402
from whole_cell import decide, jac_values, to_bernstein  # noqa: E402


def own_tables():
    """The three tetrahedron sets as vertex sets, written apart from the solver's tables: the
    package's six, the 8 corner tetrahedra, and every path of three axis edges (24)."""
    kuhn = [frozenset(t) for t in np.asarray(_TET_VERTICES).tolist()]
    corner = [frozenset((c, c ^ 1, c ^ 2, c ^ 4)) for c in range(8)]
    path = {
        frozenset((s, s ^ a, s ^ a ^ b, s ^ a ^ b ^ c))
        for s in range(8)
        for a, b, c in itertools.permutations((1, 2, 4))
    }
    assert len(path) == 24 and set(kuhn) <= path and not set(corner) & path
    return {'6': kuhn, '14': kuhn + corner, '32': corner + sorted(path, key=sorted)}


def tet_min(pos, tets):
    """Smallest volume per cell over these tetrahedra, each signed so that the identity gives +1/6."""
    ident = _voxel_corner_positions(*np.zeros((3, 2, 2, 2)))  # one cell at rest
    out = None
    for t in tets:
        a, b, c, d = sorted(t)
        v0 = det3(ident[b] - ident[a], ident[c] - ident[a], ident[d] - ident[a]).item()
        assert abs(abs(v0) - 1.0) < 1e-12, v0
        v = det3(pos[b] - pos[a], pos[c] - pos[a], pos[d] - pos[a]) / (6.0 * v0)
        out = v if out is None else np.minimum(out, v)
    return out


def measure(phi_in, out):
    m = census(phi_in, out)
    pos = _voxel_corner_positions(out[0], out[1], out[2])
    for name, tets in own_tables().items():
        v = tet_min(pos, tets)
        m[f't{name}_min'] = float(v.min())
        m[f't{name}_lt_thr'] = int((v < 0.01).sum())
        m[f't{name}_le0'] = int((v <= 0).sum())
    _, cmin, _, _ = cell_measures(out[0], out[1], out[2])
    m['corner_cells'] = int((cmin <= 0).sum())  # cells with a corner Jacobian <= 0
    m['corner_min'] = float(cmin.min())
    j = _numpy_jdet_3d(out[0], out[1], out[2])
    m['cd_le0'] = int((j <= 0).sum())  # voxels the usual (central-difference) check flags
    m['cd_min'] = float(j.min())
    B = to_bernstein(jac_values(pos.reshape(8, 3, -1)))
    cor = B[::2, ::2, ::2].reshape(8, -1).min(0)
    low = B.reshape(27, -1).min(0)
    cand = (cor > 0) & (low <= 0)
    folded, und = decide(B[..., cand], 6)
    m['wc_corner'] = int((cor <= 0).sum())  # whole-cell test: folded at a corner
    m['wc_inside'] = int(folded.sum())  # folded only inside the cell
    m['wc_undecided'] = int(und.sum())
    m['wc_coef_le0'] = int((low <= 0).sum())  # cells with one of the 27 coefficients <= 0
    m['wc_coef_min'] = float(low.min())
    m['cells'] = int(low.size)
    return m


def main():
    path, tag = sys.argv[2], sys.argv[3]
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'runs')
    os.makedirs(out_dir, exist_ok=True)
    phi = np.load(path).astype(np.float64)
    rec = dict(arm=ARM, tag=tag, path=path, shape=list(phi.shape[1:]))
    if ARM == 'in':
        rec.update(measure(phi, phi))
    else:
        os.environ['FSP_TETS'] = ARM
        import fsp_tets as F

        levels, lines = [], []

        def on_level(mu, _out, wall, stat):
            levels.append(dict(mu=mu, wall_s=wall, **stat))

        t0 = time.perf_counter()
        out = F.fsp_local(phi, on_level=on_level, log=lines.append)
        rec.update(
            wall_s=time.perf_counter() - t0, code=F.CODE, compiled=F.COMPILED, nk=F.NK,
            newton=levels[-1]['newton'], cg=levels[-1]['cg'], mg=levels[-1]['mg'],
            trials=levels[-1]['trials'], levels=levels,
        )  # fmt: skip
        np.save(os.path.join(out_dir, f'{tag}_a{ARM}.npy'), out)
        with open(os.path.join(out_dir, f'{tag}_a{ARM}.log'), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
        rec.update(measure(phi, out))
    with open(os.path.join(out_dir, f'{tag}_a{ARM}.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(
        f'{tag} arm {ARM}: '
        + (f'newton {rec["newton"]} wall {rec["wall_s"]:.1f}s L2 {rec["l2"]:.3f} | ' if ARM != 'in' else '')
        + f'6-tet folds {rec["folds"]} min {rec["min_vol"]:+.5f} | below 0.01: t6 {rec["t6_lt_thr"]} t14 {rec["t14_lt_thr"]} '
        f't32 {rec["t32_lt_thr"]} | corner cells {rec["corner_cells"]} | usual check {rec["cd_le0"]} | '
        f'whole cell: corner {rec["wc_corner"]} inside {rec["wc_inside"]} undecided {rec["wc_undecided"]} '
        f'(coef<=0 {rec["wc_coef_le0"]}, min {rec["wc_coef_min"]:+.4f})',
        flush=True,
    )


if __name__ == '__main__':
    main()
