"""A run cut by its budget under the trial's cell element, with the tests' counter clock."""

import sys

import numpy as np

sys.path.insert(0, sys.argv[1])  # the trial's folder
import cell_kernels as CK

F = CK.install()


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


phi = np.random.default_rng(16).normal(0, 0.6, (3, 10, 12, 11))
real = F.time.perf_counter
for budget in (6.5, 12.5, 20.5, 40.5):
    F.time.perf_counter = Clock()
    seen = []
    out = F.fsp_local(
        phi, budget=budget, log=None, on_level=lambda m, f, w, s: seen.append((m, dict(s)))
    )
    F.time.perf_counter = real
    mesh = F.Mesh3(phi.shape[1:])
    U = np.ascontiguousarray(out.reshape(3, -1).T)
    low = CK.vols_ids_into(mesh, U, np.arange(mesh.n_simp), np.empty(mesh.n_simp)).min()
    print(
        f'budget {budget}: reports {[m for m, _ in seen]} | last: complete {seen[-1][1]["complete"]} '
        f'newton {seen[-1][1]["newton"]} exit {seen[-1][1].get("exit")} | smallest {low:+.5f}'
    )
