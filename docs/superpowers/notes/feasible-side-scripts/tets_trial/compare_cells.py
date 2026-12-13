# Trial of 2026-12-10, evening (throwaway): the outputs of the compiled cell element against
# the stored references.  python compare_cells.py
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = {'c6': ('runs_c', '6'), 'c34': ('runs_c', '34'), 'c33': ('runs_numpy', 'c33'), 'c35': ('runs_numpy_b', 'c35'), 'c27': ('runs_numpy', 'c27')}
for f in sorted(glob.glob(os.path.join(HERE, 'runs_cells', '*.json'))):
    r = json.load(open(f))
    d, a = REF[r['arm']]
    g = os.path.join(HERE, d, f'{r["tag"]}_a{a}.json')
    if not os.path.exists(g):
        print(f'{r["tag"]:15s} {r["arm"]:4s} no reference')
        continue
    q = json.load(open(g))
    x, y = np.load(f[:-4] + 'npy'), np.load(g[:-4] + 'npy')
    keys = ('folds', 'ten_cells', 'cd_le0', 'wc_corner', 'wc_inside', 'wc_undecided')
    print(
        f'{r["tag"]:15s} {r["arm"]:4s} vs {d}/{a:4s}: max|diff| {np.abs(x - y).max():.2e} px  L2 {r["l2"]:.4f} / {q["l2"]:.4f} '
        f'({r["l2"] / q["l2"] - 1:+.1e})  newton {r["newton"]} / {q["newton"]}  wall {r["wall_s"]:.1f} / {q["wall_s"]:.1f} s  '
        f'counts {[r.get(k) for k in keys]} / {[q.get(k) for k in keys]}'
    )
