# Trial of 2026-12-10, evening (throwaway): where the time of a crop solve goes, by function.
#   python profile_arms.py ARM path      ARM = 6 | 16 | 34 (fsp_tets_c.py) | c35 | c33 | c34 | c6 (cell_kernels.py)
# Wraps the solver's functions with clocks (the wrappers add a little to each call) and prints
# seconds per function; "other" is the rest of fsp_local (sets, sums, the step rule in NumPy).
import os
import sys
import time

ARM = sys.argv[1]
CELL = ARM.startswith('c')
os.environ['FSP_TETS'] = '6' if CELL else ARM
if CELL:
    os.environ['FSP_CELL'] = ARM
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tets_trial as T  # noqa: E402,F401  (thread variables and paths)

import numpy as np  # noqa: E402

if CELL:
    import cell_kernels as CK

    F = CK.install()
else:
    import fsp_tets_c as F

acc, calls = {}, {}


def clocked(name, fn):
    def run(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc[name] = acc.get(name, 0.0) + time.perf_counter() - t
            calls[name] = calls.get(name, 0) + 1

    return run


for name in ('assemble_slots', 'solve_slots', 'vols_into', 'vols_ids_into', '_refused_lengths', 'regions',
             'inflate', 'complete_near_wall', 'low_after', 'barsum', 'low_slack', '_min_vol'):  # fmt: skip
    setattr(F, name, clocked(name, getattr(F, name)))
M = F.Mesh3
for name in ('vols_grads', 'touching', 'simplices'):
    setattr(M, name, clocked('mesh.' + name, getattr(M, name)))

phi = np.load(sys.argv[2]).astype(np.float64)
F.fsp_local(phi, mus=(0.05,), max_newton=2, log=None)  # the compiled kernels are loaded before the clock
acc.clear()
calls.clear()
levels = []
t0 = time.perf_counter()
out = F.fsp_local(phi, on_level=lambda mu, _o, wall, stat: levels.append(dict(mu=mu, **stat)), log=None)
wall = time.perf_counter() - t0
inner = sum(v for k, v in acc.items() if k not in ('barsum',))  # barsum is called from fsp_local only
print(f'arm {ARM} {os.path.basename(sys.argv[2])}: wall {wall:.2f} s, newton {levels[-1]["newton"]}, trials {levels[-1]["trials"]}, L2 {np.linalg.norm(out - phi):.4f}')
for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
    print(f'  {k:22s} {v:8.2f} s  {100 * v / wall:5.1f} %  {calls[k]:6d} calls')
print(f'  {"other (fsp_local)":22s} {wall - inner - acc.get("barsum", 0.0):8.2f} s  {100 * (wall - inner - acc.get("barsum", 0.0)) / wall:5.1f} %')
