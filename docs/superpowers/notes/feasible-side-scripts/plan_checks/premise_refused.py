"""The plan's Task 7 filter test and Task 5 regions test, on the trial's kernels (c35)."""

import sys

import numpy as np

sys.path.insert(0, sys.argv[2])  # S: the solver
sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK
import fsp_local as fl

F = CK.install()
shape = (4, 5, 6)
u = np.random.default_rng(11).normal(0, 0.25, (3, *shape))
U = u.reshape(3, -1).T.copy()
mesh = CK.MeshC(shape)
ids = np.arange(mesh.n_simp)
tv, kind = mesh.simplices(ids)
for scale in (0.5, 30.0):
    rng = np.random.default_rng(8)
    U1 = U + rng.normal(0, scale, U.shape) * (rng.random((U.shape[0], 1)) < 0.6)
    v = CK.vols_into(mesh, U, tv, kind, np.empty(ids.size))
    ok = np.flatnonzero(v - fl.TAU > 0)
    s_old = (v - fl.TAU)[ok]
    out = np.zeros(ok.size, dtype=np.int64)
    CK._crefused(
        U,
        U1,
        tv[ok],
        kind[ok],
        np.arange(ok.size, dtype=np.int32),
        s_old,
        fl.KEEP,
        fl.SKIP_MAX,
        out,
        mesh.off,
        mesh.koff0,
        CK.T,
    )
    clear, at_all = np.zeros_like(out), np.zeros_like(out)
    live_c, live_a = np.ones(ok.size, dtype=bool), np.ones(ok.size, dtype=bool)
    al = 1.0
    for _ in range(fl.SKIP_MAX):
        vt = CK.vols_into(mesh, U + al * (U1 - U), tv[ok], kind[ok], np.empty(ok.size))
        live_c &= vt - fl.TAU < fl.KEEP * s_old - 1e-5
        live_a &= ~(vt - fl.TAU >= fl.KEEP * s_old)
        clear += live_c
        at_all += live_a
        al *= 0.5
    print(
        f'scale {scale}: {ok.size} of {ids.size} above the wall | out<=at_all {(out <= at_all).all()} | '
        f'out.max {out.max()} | out>=clear {(out >= clear).all()} | refuse a length: {(out > 0).sum()} '
        f'| clear.max {clear.max()} at_all.max {at_all.max()}'
    )
# regions: the compiled union-find against the solver's generic NumPy path
rng = np.random.default_rng(2)
u = np.random.default_rng(3).normal(0, 0.4, (3, *shape))
A = np.sort(rng.choice(mesh.n, mesh.n // 5, replace=False))
sub = np.sort(rng.choice(ids.size, ids.size // 6, replace=False))
got = CK.regions(mesh.n, A, tv[sub])
fl.COMPILED = False
want = fl.regions(mesh.n, A, tv[sub])
print('regions:', got[0], want[0], (got[1] == want[1]).all(), (got[2] == want[2]).all())
