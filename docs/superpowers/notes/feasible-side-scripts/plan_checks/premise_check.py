"""Premises of the plan's tests, checked on the untouched solver: premise_check.py S OUTDIR."""

import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import fsp_local as fl
import other_measures as om
import whole_cell as wc

out_dir = sys.argv[2]


def noise(shape, seed, sigma=0.6):
    return np.random.default_rng(seed).normal(0, sigma, shape)


def counted(name, field):
    p = out_dir + '/' + name + '.npy'
    np.save(p, field)
    print('  [' + name + ']')
    om.run(p)
    wc.run(p)


print('CODE', fl.CODE, 'COMPILED', fl.COMPILED)
t0 = time.time()
# A, B: the start alone, compiled against NumPy, both starts
phi = noise((3, 9, 10, 11), 5, 2.5)
for start in ('identity', 'multiscale'):
    lines = []
    got = fl.fsp_local(phi, mus=(), start=start, log=lines.append)
    fl.COMPILED = False
    want = fl.fsp_local(phi, mus=(), start=start, log=None)
    fl.COMPILED = True
    print(
        'A', start, 'bit-equal:', np.array_equal(got, want), '| max diff', np.abs(got - want).max()
    )
    print('B', start, 'first log line:', lines[0][:110])
print('t', round(time.time() - t0, 1))
# E, F: the statistics of a report, and the reports with snap_every=1
seen = []
fl.fsp_local(
    noise((3, 6, 8, 7), 21),
    log=None,
    snap_every=1,
    on_level=lambda m, f, w, s: seen.append((m, dict(s))),
)
print('E keys:', sorted(seen[-1][1]))
print('F reports with snap_every=1:', len(seen), '| mus seen:', sorted({str(m) for m, _ in seen}))
print('t', round(time.time() - t0, 1))
# C: a field that passes the six only
phi = noise((3, 8, 9, 10), 41)
six = fl.fsp_local(phi, log=None)
counted('six_only', six)
# D: a field that already passes
phi = noise((3, 8, 9, 10), 51, 0.01)
counted('clean', phi)
print('D six: comes back bit for bit:', np.array_equal(fl.fsp_local(phi, log=None), phi))
print('t', round(time.time() - t0, 1))
