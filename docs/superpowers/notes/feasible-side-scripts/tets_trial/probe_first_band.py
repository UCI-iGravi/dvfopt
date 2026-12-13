# Trial of 2026-12-10, evening (throwaway): the sizes of the sets of one Newton step on a band
# (how many vertices are held back, how many cells the step touches, how large the system is),
# under table 6. For the memory a worker needs under a larger table or the cell element.
#   python probe_first_band.py BAND.npy
import os
import sys
import time

os.environ['FSP_TETS'] = '6'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tets_trial as T  # noqa: E402,F401

import numpy as np  # noqa: E402
import psutil  # noqa: E402

import fsp_tets_c as F  # noqa: E402

phi = np.load(sys.argv[1]).astype(np.float64)
n = phi[0].size
ncell = int(np.prod(np.array(phi.shape[1:]) - 1))
proc = psutil.Process()
M = F.Mesh3
touch0, simp0, asm0 = M.touching, M.simplices, F.assemble_slots


def touching(self, verts):
    out = touch0(self, verts)
    print(f'   touching: {len(verts)} moving vertices ({100 * len(verts) / n:.1f} %), {out.size // F.NK} cells touched ({100 * out.size / F.NK / ncell:.1f} %), rss {proc.memory_info().rss / 2**30:.2f} GB', flush=True)
    return out


def assemble(mesh, u, tv, kind, gr, w1, d2, Fv, rF):
    print(f'   system: {tv.shape[0]} active simplices in {np.unique(tv // 1).size} vertices, {Fv.size} unknown vertices ({100 * Fv.size / n:.1f} %), rss {proc.memory_info().rss / 2**30:.2f} GB', flush=True)
    return asm0(mesh, u, tv, kind, gr, w1, d2, Fv, rF)


M.touching, F.assemble_slots = touching, assemble
t0 = time.perf_counter()
F.fsp_local(phi, mus=(0.05,), max_newton=int(sys.argv[2]) if len(sys.argv) > 2 else 2, log=lambda s: print(s, flush=True))
print(f'{sys.argv[1]}: {n} vertices, {ncell} cells; wall {time.perf_counter() - t0:.0f} s; peak rss {proc.memory_info().peak_wset / 2**30:.2f} GB')
