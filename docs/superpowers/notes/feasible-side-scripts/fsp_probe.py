"""Feasible-side projection (FSP) - research probe, NOT part of the dvfopt package.

Context and results: docs/superpowers/notes/2026-11-17-3d-review-feasible-side-projection.md

Problem: given a folded 3D displacement field x_in, find a field close to it whose
fixed 6-tet decomposition has every signed tet volume >= 0.01.

Method (the whole of it):

    minimise   1/2 ||x - x_in||^2  -  mu * sum_k log(V_k(x) - TAU)        mu -> 0

    start      x = 0 (the identity map: every tet volume is 1/6, strictly feasible)
    step       Gauss-Newton: (I + mu J^T diag(1/slack^2) J) d = -grad, Jacobi-PCG
    line search backtrack until EVERY tet stays above TAU and the merit decreases

Every accepted iterate is therefore a certified fold-free field; stopping early
costs fidelity, never the certificate.

usage (from the repo root, with the project venv):

    python docs/superpowers/notes/feasible-side-scripts/fsp_probe.py FIELD.npy TAG \
        [mus=0.05,0.01,0.002,0.0004] [max_newton=40] [cg=400] [rtol=1e-4] [out=benchmarks/output/feasible_side]

FIELD.npy is a (3, D, H, W) array, channels [dz, dy, dx]. Writes <out>/<TAG>.npy
(the latest certified field, rewritten after every mu level) and <out>/<TAG>.json
(one record per mu level: certificate census, move statistics, wall, work counts).

Known limits of this probe (see the note): assembled sparse Hessian, Jacobi-PCG,
one global step length, NumPy kernels - it does not scale past ~200k voxels as is.
"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from dvfopt.constraints import SimplexConstraint3D
from dvfopt.jacobian.tetrahedron_sign import n_neg_best_diagonal, six_tet_min_volume_3d

THR = 0.01  # the certificate threshold
TAU = 0.0101  # the barrier wall (the pipelines also end at +0.0101)
FLOOR_GUARD = 1e-6  # census() skips the floor count when the smallest volume is above THR + this


def cell_min(phi, z_chunk=32):
    """Per-cell minimum tet volume, in z-chunks so a full volume fits in memory."""
    depth = phi.shape[1]
    out = np.empty((depth - 1, phi.shape[2] - 1, phi.shape[3] - 1))
    for z0 in range(0, depth - 1, z_chunk):
        z1 = min(depth - 1, z0 + z_chunk)
        out[z0:z1] = six_tet_min_volume_3d(np.ascontiguousarray(phi[:, z0 : z1 + 1]))
    return out


def census(phi_in, phi_out, z_chunk=32):
    """Certificate + move statistics of phi_out against phi_in (canonical kernels).

    Computed over z-slabs of z_chunk planes: apart from the per-cell minimum and one float64
    array with the per-voxel move (for the median and the 95th percentile), no temporary is
    larger than a slab. (On a 77M-voxel volume the all-at-once version failed with a
    MemoryError after the solver had finished.)

    The best-diagonal floor is not counted when the smallest cell volume is above
    THR + FLOOR_GUARD: it is then 0 (see the comment at the count)."""
    mv = cell_min(phi_out, z_chunk)
    depth = phi_out.shape[1]
    d = np.empty(phi_out.shape[1:])  # per-voxel displacement change, px
    l2sq = l1 = 0.0
    for z0 in range(0, depth, z_chunk):
        move = phi_out[:, z0 : z0 + z_chunk] - phi_in[:, z0 : z0 + z_chunk]
        d[z0 : z0 + z_chunk] = np.linalg.norm(move, axis=0)
        l2sq += float((move**2).sum())
        l1 += float(np.abs(move).sum())
    min_vol = float(mv.min())
    # The floor counts the cells whose best main diagonal still has a tetrahedron at or below
    # THR. The fixed decomposition is one of the four diagonals, so a cell's best value is at
    # least its mv: when every mv is above THR no cell can be counted. mv and the count come
    # from two compiled kernels that agree to rounding only (far below FLOOR_GUARD), and every
    # certified field is 1e-4 above THR, so the count is skipped behind that guard.
    if min_vol > THR + FLOOR_GUARD:
        floor = 0
    else:
        floor = int(n_neg_best_diagonal(phi_out, THR, z_chunk=z_chunk))
    return dict(
        folds=int((mv < THR).sum()),
        below_zero=int((mv <= 0).sum()),
        floor=floor,
        min_vol=min_vol,
        l2=float(np.sqrt(l2sq)),
        l1=l1,
        move_med=float(np.median(d)),
        move_p95=float(np.percentile(d, 95)),
        move_max=float(d.max()),
        frac_unmoved=float((d == 0).mean()),
        frac_gt_1e3=float((d > 1e-3).mean()),
        frac_gt_0p1=float((d > 0.1).mean()),
        frac_gt_0p5=float((d > 0.5).mean()),
        frac_gt_1=float((d > 1.0).mean()),
    )


def main():
    path, tag = sys.argv[1], sys.argv[2]
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    mus = [float(m) for m in kv.get('mus', '0.05,0.01,0.002,0.0004').split(',')]
    max_newton = int(kv.get('max_newton', 40))
    cg_max = int(kv.get('cg', 400))
    rtol = float(kv.get('rtol', 1e-4))
    out_dir = kv.get('out', 'benchmarks/output/feasible_side')
    os.makedirs(out_dir, exist_ok=True)

    phi = np.load(path).astype(np.float64)
    c = SimplexConstraint3D(shape=phi.shape[1:])
    x_in = c.flatten(phi)
    mv0 = six_tet_min_volume_3d(phi)
    head = dict(
        tag=tag,
        path=path,
        shape=list(map(int, phi.shape[1:])),
        folds_in=int((mv0 < THR).sum()),
        below_zero_in=int((mv0 <= 0).sum()),
        min_vol_in=float(mv0.min()),
    )
    print(json.dumps(head), flush=True)

    x = np.zeros_like(x_in)  # identity: strictly feasible
    eye = sp.identity(x.size, format='csr')
    t0 = time.perf_counter()
    n_newton = n_cg = n_eval = 0
    levels = []

    def merit(x, cv, mu):
        r = x - x_in
        return 0.5 * float(r @ r) - mu * float(np.log(cv - TAU).sum())

    for mu in mus:
        cv = c.values(x)
        f = merit(x, cv, mu)
        for it in range(max_newton):
            J = c.jacobian(x)
            w = 1.0 / (cv - TAU)
            g = (x - x_in) - mu * (J.T @ w)
            H = (eye + J.T @ sp.diags(mu * w * w) @ J).tocsr()
            cnt = [0]

            def cb(_xk, cnt=cnt):
                cnt[0] += 1

            d, _ = spla.cg(
                H, -g, rtol=rtol, maxiter=cg_max, M=sp.diags(1.0 / H.diagonal()), callback=cb
            )
            n_cg += cnt[0]
            n_newton += 1
            gd = float(g @ d)
            if -gd < 1e-8 * (1.0 + abs(f)):
                break
            a, ok = 1.0, False
            for _ in range(60):  # feasibility-filtered backtracking
                xn = x + a * d
                cn = c.values(xn)
                n_eval += 1
                if cn.min() > TAU:
                    fn = merit(xn, cn, mu)
                    if fn <= f + 1e-4 * a * gd:
                        ok = True
                        break
                a *= 0.5
            if not ok:
                break
            x, cv, f = xn, cn, fn
            if it % 5 == 4:
                print(
                    f'   t={time.perf_counter() - t0:7.0f}s mu={mu:.0e} it={it + 1:3d} a={a:.3g} '
                    f'L2={np.linalg.norm(x - x_in):9.3f} min={cv.min():+.5f} cg={n_cg}',
                    flush=True,
                )
        out = c.unflatten(x)
        np.save(os.path.join(out_dir, tag + '.npy'), out)
        rec = dict(
            mu=mu,
            wall_s=time.perf_counter() - t0,
            newton=n_newton,
            cg=n_cg,
            evals=n_eval,
            **census(phi, out),
        )
        levels.append(rec)
        with open(os.path.join(out_dir, tag + '.json'), 'w') as fh:
            json.dump(dict(head, levels=levels), fh, indent=1)
        print(
            f'{tag} mu={mu:.0e} DONE t={rec["wall_s"]:.0f}s: folds {rec["folds"]} / <=0 {rec["below_zero"]} / '
            f'floor {rec["floor"]}, min {rec["min_vol"]:+.5f} | L2 {rec["l2"]:.3f} L1 {rec["l1"]:.1f} | '
            f'moved >0.5px {100 * rec["frac_gt_0p5"]:.2f}% >1e-3px {100 * rec["frac_gt_1e3"]:.1f}% | '
            f'newton {n_newton} cg {n_cg}',
            flush=True,
        )
        assert rec['folds'] == 0, rec  # the invariant: every level is certified


if __name__ == '__main__':
    main()
