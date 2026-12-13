"""The six as cell conditions (trial, FSP_CELL=c6) against the six of the untouched solver."""

import sys

import numpy as np

sys.path.insert(0, sys.argv[2])  # S: the solver
sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK
import fsp_local as fl

F = CK.install()
print('arm', CK.ARM, '| solver', fl.CODE)


def run(mod, phi, **kw):
    last = {}
    out = mod.fsp_local(phi, log=None, on_level=lambda m, f, w, s: last.update(s), **kw)
    return out, last


for shape, seed in (
    ((3, 10, 12, 11), 1),
    ((3, 10, 12, 11), 3),
    ((3, 8, 9, 10), 13),
    ((3, 7, 9, 13), 12),
):
    phi = np.random.default_rng(seed).normal(0, 0.6, shape)
    want, six = run(fl, phi)
    got, cells = run(F, phi)
    l2 = np.linalg.norm(want - phi)
    print(
        f'{shape} seed {seed}: newton six {six["newton"]} cells {cells["newton"]} | L2 six {l2:.6f} '
        f'cells {np.linalg.norm(got - phi):.6f} rel diff {abs(np.linalg.norm(got - phi) - l2) / l2:.2e} | '
        f'max field diff {np.abs(got - want).max():.2e}'
    )
