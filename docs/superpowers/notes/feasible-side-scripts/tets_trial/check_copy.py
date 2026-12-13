# Check C1 of the trial: with the table of six the scratch copy fsp_tets.py gives the output
# of the tracked solver fsp_local.py bit for bit.   python check_copy.py path [path ...]
import os
import sys

os.environ['FSP_TETS'] = '6'
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(
    os.path.join(HERE, *['..'] * 4, 'dvfopt-fsp2d', 'docs', 'superpowers', 'notes', 'feasible-side-scripts')
)
sys.path[:0] = [HERE, SCRIPTS]

import numpy as np  # noqa: E402

import fsp_local as F0  # noqa: E402
import fsp_tets as F1  # noqa: E402

assert F1.NK == 6 and (F1.TETS == F0.TETS).all() and (F1.SIGN == F0.SIGN).all()
assert (F1.EDGE0 == F0.EDGE0).all() and F0.COMPILED and F1.COMPILED
for path in sys.argv[1:]:
    phi = np.load(path).astype(np.float64)
    a = F0.fsp_local(phi, log=None)
    b = F1.fsp_local(phi, log=None)
    same = np.array_equal(a, b)
    print(
        f'{os.path.basename(path)}: tracked {F0.CODE} against copy {F1.CODE}: '
        f'{"the same bits" if same else "DIFFERENT"}, max |difference| {np.abs(a - b).max():.3e}, '
        f'L2 to the input {np.linalg.norm(a - phi):.6f} / {np.linalg.norm(b - phi):.6f}',
        flush=True,
    )
    assert same
print('C1 holds')
