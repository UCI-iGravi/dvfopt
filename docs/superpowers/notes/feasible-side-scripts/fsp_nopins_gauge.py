"""No-pins gauge for the feasible-side projection - research probe, NOT part of the dvfopt package.

Context and results: docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md

How good is FSP on RAW Laplacian fields, with no pin preprocessing? For each brain and each
sampled z, take the 24x128x128 block of the raw field with the MOST folded cells in that slab
(the hardest window, on a stride-32 grid), run fsp_local.py on it, and compare on the same
block with what the two existing full-volume routes left there:

    nopins   final/cohort_3d/<brain>/nopins.npy   per-slice 2D engine + 2.5D marching (12.9-33.3 h per volume)
    pins     final/cohort_3d/<brain>/pins.npy     the pin chain (31-42 min per volume)

usage (repo root, project venv):

    python docs/superpowers/notes/feasible-side-scripts/fsp_nopins_gauge.py cut      # writes the raw blocks
    ... run fsp_local.py on every block (see the note, section 9) ...
    python docs/superpowers/notes/feasible-side-scripts/fsp_nopins_gauge.py table    # prints the comparison
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, 'benchmarks')
from benchmark_utils import load_cohort_correspondences, load_cohort_field

from dvfopt.jacobian.tetrahedron_sign import six_tet_min_volume_3d

BRAINS = ('B0032', 'B0039', 'B0049', 'B0053', 'B0200', 'B0213')
Z0S = (128, 320)
VARIANT = 'laplacian_exterior'
DZ, DY, DX = 24, 128, 128
THR = 0.01
IN_DIR = 'benchmarks/output/feasible_side_inputs'
OUT_DIR = 'benchmarks/output/feasible_side_nopins'


def cut():
    os.makedirs(IN_DIR, exist_ok=True)
    blocks = []
    for brain in BRAINS:
        raw = load_cohort_field(brain, VARIANT)
        for z0 in Z0S:
            slab = np.asarray(raw[:, z0 : z0 + DZ], dtype=np.float64)
            folded = six_tet_min_volume_3d(slab) < THR
            best = None
            for y0 in range(0, slab.shape[2] - DY + 1, 32):
                for x0 in range(0, slab.shape[3] - DX + 1, 32):
                    n = int(folded[:, y0 : y0 + DY - 1, x0 : x0 + DX - 1].sum())
                    if best is None or n > best[0]:
                        best = (n, y0, x0)
            n, y0, x0 = best
            tag = f'{brain}_z{z0}'
            np.save(
                os.path.join(IN_DIR, f'nopins_{tag}.npy'), slab[:, :, y0 : y0 + DY, x0 : x0 + DX]
            )
            blocks.append(dict(tag=tag, brain=brain, origin=[z0, y0, x0], folds=n))
            print(blocks[-1], flush=True)
    with open(os.path.join(IN_DIR, 'nopins_blocks.json'), 'w') as fh:
        json.dump(blocks, fh, indent=1)


def stats(raw, phi, pts, disp):
    """Certificate and closeness of a block `phi` against the raw block."""
    mv = six_tet_min_volume_3d(phi)
    d = np.linalg.norm(phi - raw, axis=0)
    row = dict(
        folds=int((mv < THR).sum()),
        below_zero=int((mv <= 0).sum()),
        min_vol=float(mv.min()),
        l2=float(np.linalg.norm((phi - raw).ravel())),
        gt_0p5=float((d > 0.5).mean()),
        unmoved=float((d == 0).mean()),
        move_max=float(d.max()),
        dz_max=float(np.abs(phi[0] - raw[0]).max()),
    )
    if len(
        pts
    ):  # in-plane landmark residual at the fixed points inside the block, as final/cohort_3d/census.py
        res = np.linalg.norm(phi[1:][:, pts[:, 0], pts[:, 1], pts[:, 2]].T - disp, axis=1)
        row.update(
            resid_med=float(np.median(res)),
            resid_within_10=float((res <= 10).mean()),
            n_landmarks=len(pts),
        )
    return row


def table():
    with open(os.path.join(IN_DIR, 'nopins_blocks.json')) as fh:
        blocks = json.load(fh)
    rows = []
    for b in blocks:
        z0, y0, x0 = b['origin']
        sl = (slice(None), slice(z0, z0 + DZ), slice(y0, y0 + DY), slice(x0, x0 + DX))
        raw = np.load(os.path.join(IN_DIR, f'nopins_{b["tag"]}.npy'))
        mp, fp = load_cohort_correspondences(b['brain'], VARIANT)
        pv = np.round(fp).astype(int)
        inside = np.all((pv >= [z0, y0, x0]) & (pv < [z0 + DZ, y0 + DY, x0 + DX]), axis=1)
        pts, disp = pv[inside] - [z0, y0, x0], (mp - fp)[inside, 1:]
        arms = {'raw': raw}
        fsp_json = os.path.join(OUT_DIR, b['tag'] + '.json')
        wall = None
        if os.path.isfile(fsp_json):
            arms['fsp'] = np.load(os.path.join(OUT_DIR, b['tag'] + '.npy'))
            with open(fsp_json) as fh:
                lv = json.load(fh)['levels'][-1]
            wall = (lv['wall_s'], lv['mu'])
        for arm in ('nopins', 'pins'):
            path = f'final/cohort_3d/{b["brain"]}/{arm}.npy'
            if os.path.isfile(path):
                arms[arm] = np.asarray(np.load(path, mmap_mode='r')[sl], dtype=np.float64)
        for arm, phi in arms.items():
            rows.append(
                dict(
                    block=b['tag'],
                    arm=arm,
                    wall=wall if arm == 'fsp' else None,
                    **stats(raw, phi, pts, disp),
                )
            )
            print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(OUT_DIR, 'gauge.json'), 'w') as fh:
        json.dump(rows, fh, indent=1)
    print()
    print(
        '| Block | Arm | Folds < 0.01 / <= 0 | Min volume | L2 move | Moved > 0.5 px | Exactly untouched | Max move | Landmark residual (median / within 10 px) | Wall |'
    )
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        res = (
            f'{r["resid_med"]:.2f} px / {100 * r["resid_within_10"]:.1f} % (n={r["n_landmarks"]})'
            if 'resid_med' in r
            else '-'
        )
        wall = f'{r["wall"][0]:.0f} s (to mu={r["wall"][1]})' if r['wall'] else '-'
        print(
            f'| {r["block"]} | {r["arm"]} | {r["folds"]} / {r["below_zero"]} | {r["min_vol"]:+.4f} | {r["l2"]:.1f} | '
            f'{100 * r["gt_0p5"]:.2f} % | {100 * r["unmoved"]:.1f} % | {r["move_max"]:.1f} px | {res} | {wall} |'
        )


if __name__ == '__main__':
    {'cut': cut, 'table': table}[sys.argv[1]]()
