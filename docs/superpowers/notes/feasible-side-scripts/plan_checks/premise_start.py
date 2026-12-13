"""The plan's Task 7 start test on the trial's kernels: the compiled start without values
against the solver's NumPy halving loop with values, on the cell mesh (c35)."""

import sys
import types

import numpy as np

sys.path.insert(0, sys.argv[2])  # S: the solver
sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK
import fsp_local as fl

CK.install()


def lazy(mesh, u, u_in, s_lim, max_pass=12, min_step=1e-3):
    for p in range(max_pass):
        d = u_in - u
        in_a = np.abs(d).max(1) > 1e-13
        A = np.flatnonzero(in_a)
        if A.size == 0:
            return p
        alpha = in_a.astype(np.float64)
        ut = u + d
        CK._cinflate_loop(u, d, alpha, ut, A, s_lim, fl.TAU, *mesh.shape, mesh.off, CK.T)
        step = alpha[A, None] * d[A]
        u[A] += step
        full = A[alpha[A] == 1.0]
        u[full] = u_in[full]
        if np.abs(step).max() < min_step:
            return p + 1
    return max_pass


for sigma in (0.6, 2.5):
    phi = np.random.default_rng(3).normal(0, sigma, (3, 6, 7, 8))
    mesh = CK.MeshC(phi.shape[1:])
    mesh.chunks = types.MethodType(fl.Mesh3.chunks, mesh)
    u_in = phi.reshape(3, mesh.n).T.copy()
    s_lim = 0.5 * mesh.s_hat
    fl.COMPILED = False  # the solver's NumPy loop, on the trial's mesh (values kept)
    want, vol = np.zeros_like(u_in), np.full(mesh.n_simp, mesh.rest)
    passes = [fl.inflate(mesh, want, t, vol, s_lim) for t in (0.5 * u_in, u_in)]
    fl.COMPILED = True
    got = np.zeros_like(u_in)
    again = [lazy(mesh, got, t, s_lim) for t in (0.5 * u_in, u_in)]
    low = CK._cmin_vol(got, *mesh.shape, mesh.off, CK.T)
    print(
        f'sigma {sigma}: passes {passes} {again} | max diff {np.abs(got - want).max():.2e} | '
        f'min - TAU - s_lim {low - fl.TAU - s_lim:+.2e} | moved {(got != 0).any()} held {(got != u_in).any()} '
        f'| bit-equal {np.array_equal(got, want)}'
    )
