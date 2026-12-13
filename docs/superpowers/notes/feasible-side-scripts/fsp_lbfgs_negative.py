"""NEGATIVE RESULT, kept for the record - research probe, NOT part of the dvfopt package.

Context: docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md, section 6 item 1.
The repo barrier core (L-BFGS-B) started at the identity freezes at about 40 % of a
load-stepped target: certified in about a second, but far from the input (sub20: L2 222
against the engine 19.12). Use fsp_probe.py (Gauss-Newton) instead.

usage: python docs/superpowers/notes/feasible-side-scripts/fsp_lbfgs_negative.py sub20

Feasible-side projection: start at the identity (always strictly feasible), keep
every iterate strictly feasible (log barrier + rejected infeasible steps), pull
toward the input field. Uses the repo's existing barrier core unchanged.

Question: on the 3D gate crops, how close to the input does this get, how fast,
compared with the windowed engine's recorded result (0 folds, L2 move, wall)?
"""

import sys
import time

import numpy as np

from dvfopt.constraints import SimplexConstraint3D
from dvfopt.core.barrier._core import run_penalty_barrier_lbfgs
from dvfopt.jacobian.tetrahedron_sign import n_neg_best_diagonal, six_tet_min_volume_3d
from dvfopt.metrics import field_change_stats
from dvfopt.objectives import L2Objective

THR = 0.01
TAU = 0.0101  # barrier wall; matches the +0.0101 the pipelines end at

# windowed-engine results recorded in findings 13.1 (L2 move, wall s)
ENGINE = {
    'twist': (27.055, 719),
    'sliver': (23.301, 703.5),
    'moderate': (58.796, 1020),
    'cluster': (90.44, 6449),
    'sub20': (19.12, 611.1),
    'B0032_moderate': (64.22, 1042),
    'B0049_moderate': (43.97, 934.7),
    'B0053_moderate': (50.34, 931),
    'B0200_moderate': (55.85, 1901),
    'B0213_moderate': (40.38, 1791),
    'B0304_moderate': (60.85, 704),
}


def project(
    phi,
    n_load=20,
    mu_load=1e-2,
    mus=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6),
    it_load=200,
    it_final=500,
    log=False,
):
    c = SimplexConstraint3D(shape=phi.shape[1:])
    x0 = c.flatten(phi)
    x = np.zeros_like(x0)  # identity: every tet = 1/6
    kw = dict(
        constraint_values=c.values,
        constraint_adjoint=c.adjoint,
        threshold=TAU,
        margin=0.0,
        objective=L2Objective(),
    )
    for k in range(1, n_load + 1):  # load stepping: anchor = s * input
        s = k / n_load
        x, info = run_penalty_barrier_lbfgs(
            x, s * x0, mu_schedule=(mu_load,), max_iter=it_load, **kw
        )
        assert info['feasible']
        if log:
            print(
                f'   s={s:.2f}  min={c.values(x).min():+.5f}  |x - s x0|={np.linalg.norm(x - s * x0):.2f}',
                flush=True,
            )
    x, info = run_penalty_barrier_lbfgs(x, x0, mu_schedule=mus, max_iter=it_final, **kw)
    return c.unflatten(x)


def report(name, phi, out, wall):
    mv0, mv1 = six_tet_min_volume_3d(phi), six_tet_min_volume_3d(out)
    move = out - phi
    st = field_change_stats(phi, out)
    eng = ENGINE.get(name)
    rec = dict(
        case=name,
        shape='x'.join(map(str, phi.shape[1:])),
        folds_in=int((mv0 < THR).sum()),
        min_in=float(mv0.min()),
        folds_out=int((mv1 < THR).sum()),
        below0_out=int((mv1 <= 0).sum()),
        floor_out=int(n_neg_best_diagonal(out, THR)),
        min_out=float(mv1.min()),
        l2=float(np.linalg.norm(move.ravel())),
        l1=float(np.abs(move).sum()),
        max_move=float(np.abs(move).max()),
        moved_frac=float(st.get('moved_frac', np.nan)),
        wall=wall,
        eng_l2=eng[0] if eng else float('nan'),
        eng_wall=eng[1] if eng else float('nan'),
    )
    print(
        f"{rec['case']:16s} {rec['shape']:9s} folds {rec['folds_in']:5d} (min {rec['min_in']:+8.3f}) -> "
        f"{rec['folds_out']} / <=0 {rec['below0_out']} / floor {rec['floor_out']}, min {rec['min_out']:+.5f} | "
        f"L2 {rec['l2']:7.2f} (engine {rec['eng_l2']:6.2f}) | moved>0.5px {100 * rec['moved_frac']:5.1f}% | "
        f"max {rec['max_move']:6.2f} px | wall {rec['wall']:7.1f}s (engine {rec['eng_wall']:.0f}s)",
        flush=True,
    )
    return rec


if __name__ == '__main__':
    root = 'data/dvfs/crops_3d/'
    names = sys.argv[1:] or ['sub20', 'twist', 'sliver', 'moderate']
    for name in names:
        phi = np.load(root + name + '.npy').astype(np.float64)
        t = time.perf_counter()
        out = project(phi, log=(len(names) == 1))
        report(name, phi, out, time.perf_counter() - t)
