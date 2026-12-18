# Trial of 2026-12-10 (throwaway): the scratch solver on its NumPy path (FSP_COMPILED=0), with
# the tet tables or with cell elements (cell_mesh.py).
#   python cells_trial.py ARM path tag [out_dir]
#   ARM = t6 | t14 | t32  the tet mesh of fsp_tets.py under that table
#         c6              the six tets as cell elements (a check: the same problem as t6)
#         c27             the 27 Bernstein coefficients of the trilinear cell map (whole-cell condition)
#         c33             those 27 and the six tets
#         c64             all 64 determinants of three cell edges
# Counts as tets_trial.py, plus the smallest of the 64 determinants (own code).
import json
import os
import sys
import time

ARM = sys.argv[1]
os.environ['FSP_COMPILED'] = '0'
os.environ['FSP_TETS'] = {'t6': '6', 't14': '14', 't32': '32'}.get(ARM, '6')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tets_trial as T  # noqa: E402  (sets the thread variables and the paths; its ARM is not used)

import numpy as np  # noqa: E402
from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions  # noqa: E402
from other_measures import det3  # noqa: E402
from whole_cell import _edges  # noqa: E402

import fsp_tets as F  # noqa: E402

assert not F.COMPILED
if ARM.startswith('c'):
    import cell_mesh

    F.Mesh3 = cell_mesh.make_mesh(cell_mesh.KINDS[ARM], F.Mesh3)
    F.HESS_CHUNK = 20_000  # 24 x 24 Hessians: a chunk of 20,000 is about 100 MB


def det64(out):
    """Per cell, the smallest of the 64 determinants of three cell edges, as a volume (/ 6)."""
    Ez, Ey, Ex = _edges(_voxel_corner_positions(out[0], out[1], out[2]).reshape(8, 3, -1))
    low = None
    for ez in Ez.values():
        for ey in Ey.values():
            for ex in Ex.values():
                d = det3(ez, ey, ex) / 6.0
                low = d if low is None else np.minimum(low, d)
    return low


def main():
    path, tag = sys.argv[2], sys.argv[3]
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'runs_numpy')
    os.makedirs(out_dir, exist_ok=True)
    phi = np.load(path).astype(np.float64)
    levels, lines = [], []

    def on_level(mu, _out, wall, stat):
        levels.append(dict(mu=mu, wall_s=wall, **stat))

    def log(s):
        lines.append(s)
        if os.environ.get('TRIAL_VERBOSE'):
            print(s, flush=True)

    t0 = time.perf_counter()
    out = F.fsp_local(phi, on_level=on_level, log=log)
    rec = dict(
        arm=ARM, tag=tag, path=path, shape=list(phi.shape[1:]), wall_s=time.perf_counter() - t0,
        code=F.CODE, compiled=F.COMPILED, newton=levels[-1]['newton'], cg=levels[-1]['cg'],
        mg=levels[-1]['mg'], trials=levels[-1]['trials'], levels=levels,
    )  # fmt: skip
    np.save(os.path.join(out_dir, f'{tag}_a{ARM}.npy'), out)
    with open(os.path.join(out_dir, f'{tag}_a{ARM}.log'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    rec.update(T.measure(phi, out))
    d = det64(out)
    rec.update(d64_min=float(d.min()), d64_lt_thr=int((d < 0.01).sum()))
    with open(os.path.join(out_dir, f'{tag}_a{ARM}.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(
        f'{tag} arm {ARM}: newton {rec["newton"]} wall {rec["wall_s"]:.1f}s L2 {rec["l2"]:.3f} | '
        f'6-tet folds {rec["folds"]} min {rec["min_vol"]:+.5f} | below 0.01: t6 {rec["t6_lt_thr"]} t14 {rec["t14_lt_thr"]} '
        f't32 {rec["t32_lt_thr"]} d64 {rec["d64_lt_thr"]} | corner cells {rec["corner_cells"]} | usual check {rec["cd_le0"]} | '
        f'whole cell: corner {rec["wc_corner"]} inside {rec["wc_inside"]} undecided {rec["wc_undecided"]} '
        f'(coef<=0 {rec["wc_coef_le0"]}, min {rec["wc_coef_min"]:+.4f})',
        flush=True,
    )


if __name__ == '__main__':
    main()
