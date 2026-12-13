# The trial's second table: the whole-cell arms beside the tet arms.   python cells_table.py
# A record of the NumPy path (runs_numpy/) is used where it exists; for a tet arm without one
# the compiled record (runs/) stands in, marked with *.
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = [
    'slice090', 'slice200', 'slice350', 'sub20', 'sliver', 'twist', 'moderate', 'cluster',
    'B0304_moderate', 'B0032_moderate', 'B0049_moderate', 'B0053_moderate', 'B0200_moderate',
    'B0213_moderate',
]  # fmt: skip
ARMS = ['t6', 't14', 't32', 'c27', 'c33', 'c64']


def load(tag, arm):
    p = os.path.join(HERE, 'runs_numpy', f'{tag}_a{arm}.json')
    if os.path.exists(p):
        return json.load(open(p)), ''
    if arm.startswith('t'):
        p = os.path.join(HERE, 'runs', f'{tag}_a{arm[1:]}.json')
        if os.path.exists(p):
            return json.load(open(p)), '*'
    return None, ''


def main():
    out = ['L2 to the input (ratio to t6 in brackets); * = the compiled record of that tet arm', '']
    out.append('| Artefact | ' + ' | '.join(ARMS) + ' |')
    out.append('|---|' + '---|' * len(ARMS))
    ratios = {a: [] for a in ARMS[1:]}
    r32 = {a: [] for a in ('c27', 'c33', 'c64')}
    steps = {a: [] for a in ARMS[1:]}
    for t in ORDER:
        recs = {a: load(t, a) for a in ARMS}
        base = recs['t6'][0]
        if base is None:
            continue
        cols = []
        for a in ARMS:
            r, mark = recs[a]
            if r is None:
                cols.append('-')
                continue
            q = r['l2'] / base['l2']
            cols.append(f'{r["l2"]:.3f}{mark} ({q:.3f})' if a != 't6' else f'{r["l2"]:.3f}{mark}')
            if a != 't6':
                ratios[a].append(q)
                steps[a].append(r['newton'] / base['newton'])
            if a in r32 and recs['t32'][0] is not None:
                r32[a].append(r['l2'] / recs['t32'][0]['l2'])
        out.append(f'| {t} | ' + ' | '.join(cols) + ' |')
    out.append('')
    for a in ARMS[1:]:
        if ratios[a]:
            out.append(
                f'{a} against t6 over {len(ratios[a])} artefacts: L2 ratio median {statistics.median(ratios[a]):.3f} '
                f'(min {min(ratios[a]):.3f}, max {max(ratios[a]):.3f}); Newton steps ratio median {statistics.median(steps[a]):.2f} '
                f'(min {min(steps[a]):.2f}, max {max(steps[a]):.2f})'
            )
    for a, v in r32.items():
        if v:
            out.append(f'{a} against t32 over {len(v)} artefacts: L2 ratio median {statistics.median(v):.3f} (min {min(v):.3f}, max {max(v):.3f})')
    out += ['', 'Counts on the outputs: 6-tet folds / whole-cell folded (corner + inside, undecided) / cells with a coefficient <= 0 / smallest coefficient / steps', '']
    out.append('| Artefact | ' + ' | '.join(ARMS) + ' |')
    out.append('|---|' + '---|' * len(ARMS))
    tot = {a: [0, 0, 0, 0, 0] for a in ARMS}
    for t in ORDER:
        cols = []
        for a in ARMS:
            r, mark = load(t, a)
            if r is None:
                cols.append('-')
                continue
            cols.append(
                f'{r["folds"]} / {r["wc_corner"]} + {r["wc_inside"]}, {r["wc_undecided"]} / {r["wc_coef_le0"]} / {r["wc_coef_min"]:+.4f} / {r["newton"]}{mark}'
            )
            for i, k in enumerate(('folds', 'wc_corner', 'wc_inside', 'wc_undecided', 'wc_coef_le0')):
                tot[a][i] += r[k]
        out.append(f'| {t} | ' + ' | '.join(cols) + ' |')
    out.append('| **sum** | ' + ' | '.join(f'{v[0]} / {v[1]} + {v[2]}, {v[3]} / {v[4]}' for v in tot.values()) + ' |')
    text = '\n'.join(out) + '\n'
    with open(os.path.join(HERE, 'runs_numpy', 'table.md'), 'w') as fh:
        fh.write(text)
    print(text)


if __name__ == '__main__':
    main()
