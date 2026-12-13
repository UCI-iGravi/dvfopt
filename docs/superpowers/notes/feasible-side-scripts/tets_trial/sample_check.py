# Trial of 2026-12-10 (throwaway): a brute-force look at the trilinear cell map of every stored
# output, apart from the Bernstein form the whole-cell arms enforce and the whole-cell test uses.
#   python sample_check.py [n]      (n points an axis in every cell, default 9)
# Per arm: the smallest sampled Jacobian and the cells with a sample <= 0, beside the whole-cell
# test's count from the records. A sample can miss a fold, so its count is at most the test's;
# an output of a whole-cell arm (c27, c33, c35) must show no sample below 0.0606.
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(
    os.path.join(HERE, *['..'] * 4, 'dvfopt-fsp2d', 'docs', 'superpowers', 'notes', 'feasible-side-scripts')
)
sys.path[:0] = [HERE, SCRIPTS]
os.chdir(HERE)

import numpy as np  # noqa: E402
from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions  # noqa: E402
from whole_cell import jac_at  # noqa: E402

ORDER = [
    'slice090', 'slice200', 'slice350', 'sub20', 'sliver', 'twist', 'moderate', 'cluster',
    'B0304_moderate', 'B0032_moderate', 'B0049_moderate', 'B0053_moderate', 'B0200_moderate',
    'B0213_moderate',
]  # fmt: skip
FOLDER = {'6': 'runs', '14': 'runs', '16': 'runs_b', '32': 'runs', 'c27': 'runs_numpy',
          'c33': 'runs_numpy', 'c35': 'runs_numpy_b', 'c64': 'runs_numpy'}  # fmt: skip


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    g = np.linspace(0.0, 1.0, n)
    print(f'{n} points an axis ({n**3} a cell)')
    for arm, folder in FOLDER.items():
        cells = bad = test = files = 0
        low = np.inf
        for t in ORDER:
            p = os.path.join(folder, f'{t}_a{arm}')
            if not os.path.exists(p + '.json'):
                continue
            r = json.load(open(p + '.json'))
            f = np.load(p + '.npy')
            pos = _voxel_corner_positions(f[0], f[1], f[2]).reshape(8, 3, -1)
            smin = np.full(pos.shape[-1], np.inf)
            for a in g:
                for b in g:
                    for c in g:
                        smin = np.minimum(smin, jac_at(pos, a, b, c))
            files += 1
            cells += smin.size
            bad += int((smin <= 0).sum())
            test += r['wc_corner'] + r['wc_inside']
            low = min(low, float(smin.min()))
        assert bad <= test, (arm, bad, test)
        if arm in ('c27', 'c33', 'c35'):
            assert bad == 0 and low >= 0.0606 - 1e-9, (arm, bad, low)
        print(f'arm {arm:>3}: {files:2d} outputs, {cells:,} cells | smallest sampled Jacobian {low:+.4f} | '
              f'cells with a sample <= 0: {bad:,} | whole-cell test folded: {test:,}')  # fmt: skip


if __name__ == '__main__':
    main()
