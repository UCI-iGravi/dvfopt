# Trial of 2026-12-10, evening (throwaway): the compiled cell element (cell_kernels.py) on a
# crop, with the counts of central_trial.py.
#   python cells_c_trial.py ARM path tag [out_dir]    ARM = c35 | c33 | c27 | c6 | c34; records in runs_cells/
import json
import os
import sys
import time

ARM = sys.argv[1]
os.environ['FSP_CELL'] = ARM
os.environ['FSP_TETS'] = '6'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tets_trial as T  # noqa: E402  (sets the thread variables and the paths; its ARM is not used)

import numpy as np  # noqa: E402
from other_measures import cell_measures  # noqa: E402

import cell_kernels as CK  # noqa: E402

F = CK.install()
path, tag = sys.argv[2], sys.argv[3]
out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'runs_cells')
os.makedirs(out_dir, exist_ok=True)
assert F.COMPILED and F.Mesh3 is CK.MeshC and CK.ARM == ARM
phi = np.load(path).astype(np.float64)
levels, lines = [], []
t0 = time.perf_counter()
out = F.fsp_local(
    phi, on_level=lambda mu, _o, wall, stat: levels.append(dict(mu=mu, wall_s=wall, **stat)), log=lines.append
)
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
    central_cells=int((cen <= 0).sum()),
    central_min=float(cen.min()),
    ten_cells=int(((cmin <= 0) | (cen <= 0)).sum()),
)
with open(os.path.join(out_dir, f'{tag}_a{ARM}.json'), 'w') as fh:
    json.dump(rec, fh, indent=1)
print(
    f'{tag} arm {ARM}: newton {rec["newton"]} wall {rec["wall_s"]:.1f}s L2 {rec["l2"]:.6f} | '
    f'6-tet folds {rec["folds"]} min {rec["min_vol"]:+.5f} | below 0.01: t6 {rec["t6_lt_thr"]} t14 {rec["t14_lt_thr"]} '
    f't32 {rec["t32_lt_thr"]} | ten: {rec["ten_cells"]} (central {rec["central_cells"]}, min {rec["central_min"]:+.4f}) | '
    f'usual check {rec["cd_le0"]} | whole cell: corner {rec["wc_corner"]} inside {rec["wc_inside"]} '
    f'undecided {rec["wc_undecided"]} (coef<=0 {rec["wc_coef_le0"]}, min {rec["wc_coef_min"]:+.4f})',
    flush=True,
)
