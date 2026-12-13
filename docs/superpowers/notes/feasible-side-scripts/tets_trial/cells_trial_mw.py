# Trial of 2026-12-10 (throwaway): the cell elements of cell_mesh.py with the curvature term
# taken member by member. For a kind that is a mean of determinants the NumPy path takes the
# positive part of w1 * Hess(sum of the members) (one 24 x 24 eigen-decomposition a simplex).
# A compiled version would rather reuse the closed form that exists for ONE determinant. This
# driver emulates that: the curvature term is the sum over the members of K P K^T, P the
# positive part of w1 * (member Hessian) in its 9 edge components (w1 <= 0 for every simplex
# the barrier acts on). The mesh hands the solver -sum K P(-E) K^T, which is negative
# semi-definite, so the solver's own projection of w1 * that leaves it as it is.
#   python cells_trial_mw.py ARM path tag [out_dir]     ARM = c27 | c33 | c64
import json
import os
import sys
import time

ARM = sys.argv[1]
os.environ['FSP_COMPILED'] = '0'
os.environ['FSP_TETS'] = '6'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tets_trial as T  # noqa: E402  (sets the thread variables and the paths; its ARM is not used)

import numpy as np  # noqa: E402

import cell_mesh as C  # noqa: E402
import cells_trial as CT  # noqa: E402  (its module code needs the same argv; it patches fsp_tets)
import fsp_tets as F  # noqa: E402


def memberwise(kinds, base):
    Base = C.make_mesh(kinds, base)
    packed = []
    for mem in kinds:
        ms = []
        for w, (iz, iy, ix) in mem:
            trio = (C.ZE[iz], C.YE[iy], C.XE[ix])
            dm = np.zeros((8, 3))
            for e, (a, b) in enumerate(trio):
                dm[a, e], dm[b, e] = -1.0, 1.0
            ms.append((w / 6.0, trio, np.kron(dm, np.eye(3))))
        packed.append(ms)

    class MeshMW(Base):
        def vols_hess(self, U, tv, kind):
            m = len(kind)
            H = np.zeros((m, 24, 24))
            for q in np.unique(kind):
                sel = np.flatnonzero(kind == q)
                P = U[tv[sel]]
                z = np.zeros(sel.size)

                def skew(a, z=z):
                    return np.stack(
                        [z, -a[:, 2], a[:, 1], a[:, 2], z, -a[:, 0], -a[:, 1], a[:, 0], z], 1
                    ).reshape(-1, 3, 3)

                Hq = np.zeros((sel.size, 24, 24))
                for c, (pz, py, px), K in packed[q]:
                    s1, s2, s3 = (skew(self._edge(P, p)) for p in (pz, py, px))
                    o = np.zeros_like(s1)
                    E = np.block([[o, -c * s3, c * s2], [c * s3, o, -c * s1], [-c * s2, c * s1, o]])
                    lam, Q = np.linalg.eigh(-E)  # the positive part of -E, in the edge components
                    Ppos = (Q * np.maximum(lam, 0.0)[:, None, :]) @ Q.transpose(0, 2, 1)
                    Hq -= K @ Ppos @ K.T
                H[sel] = Hq
            return H

    return MeshMW


# cells_trial has already put a cell mesh in place of Mesh3; it carries the same defaults
F.Mesh3 = memberwise(C.KINDS[ARM], F.Mesh3)


def main():
    path, tag = sys.argv[2], sys.argv[3]
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'runs_numpy_mw')
    os.makedirs(out_dir, exist_ok=True)
    phi = np.load(path).astype(np.float64)
    levels = []

    def on_level(mu, _out, wall, stat):
        levels.append(dict(mu=mu, wall_s=wall, **stat))

    t0 = time.perf_counter()
    out = F.fsp_local(phi, on_level=on_level, log=None)
    rec = dict(
        arm=ARM + 'mw', tag=tag, path=path, shape=list(phi.shape[1:]), wall_s=time.perf_counter() - t0,
        code=F.CODE, compiled=F.COMPILED, newton=levels[-1]['newton'], cg=levels[-1]['cg'],
        mg=levels[-1]['mg'], trials=levels[-1]['trials'], levels=levels,
    )  # fmt: skip
    np.save(os.path.join(out_dir, f'{tag}_a{ARM}mw.npy'), out)
    rec.update(T.measure(phi, out))
    d = CT.det64(out)
    rec.update(d64_min=float(d.min()), d64_lt_thr=int((d < 0.01).sum()))
    with open(os.path.join(out_dir, f'{tag}_a{ARM}mw.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(
        f'{tag} arm {ARM} member-wise curvature: newton {rec["newton"]} wall {rec["wall_s"]:.1f}s L2 {rec["l2"]:.3f} | '
        f'6-tet folds {rec["folds"]} | whole cell: corner {rec["wc_corner"]} inside {rec["wc_inside"]} undecided {rec["wc_undecided"]} '
        f'(coef<=0 {rec["wc_coef_le0"]}, min {rec["wc_coef_min"]:+.4f}) | exits '
        + ','.join(str(lv.get('exit', '-')) for lv in levels[1:]),
        flush=True,
    )


if __name__ == '__main__':
    main()
