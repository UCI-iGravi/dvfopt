# The trial's table from the records of tets_trial.py:   python tets_table.py [runs_dir] [arms]
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'runs')
ARMS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['6', '14', '32']
ORDER = [
    'slice090', 'slice200', 'slice350', 'sub20', 'sliver', 'twist', 'moderate', 'cluster',
    'B0304_moderate', 'B0032_moderate', 'B0049_moderate', 'B0053_moderate', 'B0200_moderate',
    'B0213_moderate',
]  # fmt: skip


def load(tag, arm):
    p = os.path.join(RUNS, f'{tag}_a{arm}.json')
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    rows = [t for t in ORDER if all(load(t, a) for a in ['in', *ARMS])]
    out = []
    out.append('Folded cells by test, input and each arm (cells of the 6-tet test below 0.01 | cells with a corner Jacobian <= 0 | voxels the usual check flags | whole-cell test: folded = at a corner + only inside, undecided in brackets)')
    out.append('')
    out.append('| Artefact | cells | input | ' + ' | '.join(f'arm {a}' for a in ARMS) + ' |')
    out.append('|---|---|---|' + '---|' * len(ARMS))

    def cell(r):
        und = f' ({r["wc_undecided"]})' if r['wc_undecided'] else ''
        return f'{r["folds"]} / {r["corner_cells"]} / {r["cd_le0"]} / {r["wc_corner"]} + {r["wc_inside"]}{und}'

    tot = {a: dict(folds=0, corner_cells=0, cd_le0=0, wc_corner=0, wc_inside=0, wc_undecided=0, wc_coef_le0=0, cells=0) for a in ['in', *ARMS]}
    for t in rows:
        recs = {a: load(t, a) for a in ['in', *ARMS]}
        for a, r in recs.items():
            for k in tot[a]:
                tot[a][k] += r[k]
        out.append(f'| {t} | {recs["in"]["cells"]:,} | {cell(recs["in"])} | ' + ' | '.join(cell(recs[a]) for a in ARMS) + ' |')
    out.append(f'| **all {len(rows)}** | {tot["in"]["cells"]:,} | {cell(tot["in"])} | ' + ' | '.join(cell(tot[a]) for a in ARMS) + ' |')
    out.append('')
    out.append('Cells with one of the 27 coefficients <= 0 (not proven at once), all artefacts: ' + ', '.join(f'{a}: {tot[a]["wc_coef_le0"]:,}' for a in ['in', *ARMS]))
    out.append('')
    out.append('Distance and work (L2 to the input; moved = voxels moved by more than 0.5 px; steps = Newton steps; wall in seconds; ratios to the first arm)')
    out.append('')
    out.append('| Artefact | ' + ' | '.join(f'arm {a}: L2 / moved / steps / wall' for a in ARMS) + ' | ' + ' | '.join(f'{a}: L2, steps, wall ratio' for a in ARMS[1:]) + ' |')
    out.append('|---|' + '---|' * (2 * len(ARMS) - 1))
    ratios = {a: dict(l2=[], newton=[], wall_s=[]) for a in ARMS[1:]}
    for t in rows:
        recs = {a: load(t, a) for a in ARMS}
        base = recs[ARMS[0]]
        cols = [f'{r["l2"]:.2f} / {100 * r["frac_gt_0p5"]:.2f} % / {r["newton"]} / {r["wall_s"]:.1f}' for r in recs.values()]
        rc = []
        for a in ARMS[1:]:
            r = recs[a]
            q = {k: r[k] / base[k] for k in ('l2', 'newton', 'wall_s')}
            for k, v in q.items():
                ratios[a][k].append(v)
            rc.append(f'{q["l2"]:.3f}, {q["newton"]:.2f}, {q["wall_s"]:.2f}')
        out.append(f'| {t} | ' + ' | '.join(cols) + ' | ' + ' | '.join(rc) + ' |')
    out.append('')
    for a in ARMS[1:]:
        q = ratios[a]
        if not q['l2']:
            continue
        out.append(
            f'arm {a} against arm {ARMS[0]} over {len(q["l2"])} artefacts: L2 ratio median {statistics.median(q["l2"]):.3f} '
            f'(min {min(q["l2"]):.3f}, max {max(q["l2"]):.3f}); step ratio median {statistics.median(q["newton"]):.2f} '
            f'(max {max(q["newton"]):.2f}); wall ratio median {statistics.median(q["wall_s"]):.2f} (max {max(q["wall_s"]):.2f})'
        )
    out.append('')
    out.append('Checks on every output (own count of each tetrahedron set: cells with a tetrahedron below 0.01, and the smallest volume)')
    out.append('')
    out.append('| Artefact | ' + ' | '.join(f'arm {a}: t6 / t14 / t32 below 0.01; min of its own set; exits' for a in ARMS) + ' |')
    out.append('|---|' + '---|' * len(ARMS))
    for t in rows:
        cols = []
        for a in ARMS:
            r = load(t, a)
            own = r.get(f't{a}_min', float('nan'))
            exits = ','.join(str(lv.get('exit', '-')) for lv in r['levels'][1:])
            cols.append(f'{r["t6_lt_thr"]} / {r["t14_lt_thr"]} / {r["t32_lt_thr"]}; {own:+.5f}; {exits}')
        out.append(f'| {t} | ' + ' | '.join(cols) + ' |')
    text = '\n'.join(out) + '\n'
    with open(os.path.join(RUNS, 'table.md'), 'w') as fh:
        fh.write(text)
    print(text)


if __name__ == '__main__':
    main()
