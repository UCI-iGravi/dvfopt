# Trial of 2026-12-10 (throwaway): every arm under every check, from the stored outputs.
#   python final_table.py          writes final_table.md
# The ten (8 corner + 2 central tetrahedra) are counted here from the .npy files, for every
# arm alike; the other counts come from the records. Ratios are to the compiled arm 6.
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(
    os.path.join(HERE, *['..'] * 4, 'dvfopt-fsp2d', 'docs', 'superpowers', 'notes', 'feasible-side-scripts')
)
sys.path[:0] = [HERE, SCRIPTS]
os.chdir(HERE)

import numpy as np  # noqa: E402
from other_measures import cell_measures  # noqa: E402

ORDER = [
    'slice090', 'slice200', 'slice350', 'sub20', 'sliver', 'twist', 'moderate', 'cluster',
    'B0304_moderate', 'B0032_moderate', 'B0049_moderate', 'B0053_moderate', 'B0200_moderate',
    'B0213_moderate',
]  # fmt: skip
ARMS = {  # arm: (folder, conditions a cell, what it enforces)
    'in': ('runs', '-', 'the input'),
    '6': ('runs', '6', 'the six tetrahedra (today)'),
    '14': ('runs', '14', 'six + 8 corner tetrahedra'),
    '16': ('runs_b', '16', 'six + the ten (8 corner + 2 central)'),
    '32': ('runs', '32', 'six + 8 corner + 18 more tetrahedra'),
    'c27': ('runs_numpy', '27', 'whole cell (27 coefficients)'),
    'c33': ('runs_numpy', '33', 'whole cell + six'),
    'c35': ('runs_numpy_b', '35', 'whole cell + six + central pair'),
    'c64': ('runs_numpy', '64', 'all 64 edge determinants'),
}


def rec(tag, arm):
    p = os.path.join(ARMS[arm][0], f'{tag}_a{arm}.json')
    return json.load(open(p)) if os.path.exists(p) else None


def ten(tag, arm):
    """(cells with a central tetrahedron <= 0, cells failing any of the ten)."""
    r = rec(tag, arm)
    f = np.load(r['path'] if arm == 'in' else os.path.join(ARMS[arm][0], f'{tag}_a{arm}.npy')).astype(np.float64)
    _, cmin, _, cen = cell_measures(f[0], f[1], f[2])
    return int((cen <= 0).sum()), int(((cmin <= 0) | (cen <= 0)).sum())


def block(tags, title):
    out = [title, '']
    out.append(
        '| Arm | enforces | conditions a cell | cells failing the 6-tet test | cells failing any of the ten (central alone) '
        '| voxels the usual check flags | whole-cell test: folded at a corner + only inside | L2 against arm 6: median (min to max) '
        '| Newton steps against arm 6: median (max) | wall against arm 6: median (max) |'
    )
    out.append('|---|---|---|---|---|---|---|---|---|---|')
    for arm, (_folder, n, what) in ARMS.items():
        recs = [rec(t, arm) for t in tags]
        if not all(recs):
            continue
        tens = [ten(t, arm) for t in tags]
        s = {k: sum(r[k] for r in recs) for k in ('folds', 'cd_le0', 'wc_corner', 'wc_inside', 'wc_undecided')}
        assert s['wc_undecided'] == 0
        row = (
            f'| {arm} | {what} | {n} | {s["folds"]:,} | {sum(t[1] for t in tens):,} ({sum(t[0] for t in tens):,}) | {s["cd_le0"]:,} '
            f'| {s["wc_corner"]:,} + {s["wc_inside"]:,} |'
        )
        if arm in ('in', '6'):
            row += ' - | - | - |'
        else:
            base = [rec(t, '6') for t in tags]
            q = {k: [r[k] / b[k] for r, b in zip(recs, base)] for k in ('l2', 'newton', 'wall_s')}
            row += (
                f' {statistics.median(q["l2"]):.3f} ({min(q["l2"]):.3f} to {max(q["l2"]):.3f}) '
                f'| {statistics.median(q["newton"]):.2f} ({max(q["newton"]):.2f}) |'
            )
            row += f' {statistics.median(q["wall_s"]):.2f} ({max(q["wall_s"]):.2f}) |' if recs[0]['compiled'] else ' not read (NumPy path) |'
        out.append(row)
    return out + ['']


def main():
    cells = {t: rec(t, 'in')['cells'] for t in ORDER}
    out = block(ORDER, f'All 14 crops ({sum(cells.values()):,} cells): sums over the crops; an arm is listed when it ran on all of them')
    light = ORDER[:6]
    out += block(light, f'The six lighter crops ({sum(cells[t] for t in light):,} cells)')
    seven = ORDER[:7]
    out += block(seven, f'The six lighter crops and moderate ({sum(cells[t] for t in seven):,} cells)')
    out += ['L2 to the input, every arm (ratio to arm 6 in brackets)', '']
    arms = [a for a in ARMS if a != 'in']
    out.append('| Crop | ' + ' | '.join(arms) + ' |')
    out.append('|---|' + '---|' * len(arms))
    for t in ORDER:
        b = rec(t, '6')['l2']
        cols = []
        for a in arms:
            r = rec(t, a)
            cols.append('-' if r is None else (f'{r["l2"]:.3f}' if a == '6' else f'{r["l2"]:.3f} ({r["l2"] / b:.3f})'))
        out.append(f'| {t} | ' + ' | '.join(cols) + ' |')
    text = '\n'.join(out) + '\n'
    with open('final_table.md', 'w') as fh:
        fh.write(text)
    print(text)


if __name__ == '__main__':
    main()
