# Where in the volume the other measures still count folds: per band of 24 planes,
# and how many of those cells are ones the certificate holds at its margin.
import sys
import numpy as np
from dvfopt.jacobian.numpy_jdet import _numpy_jdet_3d
from other_measures import cell_measures, selfcheck


def run(path, band=24):
    f = np.load(path, mmap_mode="r")
    _, D, H, W = f.shape
    print("%s" % path.replace("\\", "/").split("/")[-1])
    print("  band | central-diff voxels <= 0 | cells with a corner Jacobian <= 0 | of those, cells with Kuhn min < 0.12 | cells with Kuhn min < 0.12 | cells failing any of the ten")
    tot = np.zeros(5, dtype=np.int64)
    for z0 in range(0, D, band):
        z1 = min(z0 + band, D)
        a, b = max(z0 - 1, 0), min(z1 + 1, D)
        blk = np.asarray(f[:, a:b], dtype=np.float64)
        j = _numpy_jdet_3d(blk[0], blk[1], blk[2])[z0 - a: z0 - a + (z1 - z0)]
        cd = int((j <= 0).sum())
        c1 = min(z1, D - 1)                                   # cell layers z0 .. c1-1
        row = np.zeros(4, dtype=np.int64)
        for s in range(z0, c1, 12):
            e = min(s + 12, c1)
            blk = np.asarray(f[:, s:e + 1], dtype=np.float64)
            k, c, nb, ce = cell_measures(blk[0], blk[1], blk[2])
            near = k < 0.12
            row += (int((c <= 0).sum()), int(((c <= 0) & near).sum()), int(near.sum()),
                    int(((c <= 0) | (ce <= 0)).sum()))
        print("  z[%3d,%3d) | %8d | %8d | %8d | %8d | %8d" % (z0, z1, cd, row[0], row[1], row[2], row[3]), flush=True)
        tot += np.array([cd, row[0], row[1], row[2], row[3]])
    print("  whole      | %8d | %8d | %8d | %8d | %8d" % tuple(tot), flush=True)


if __name__ == "__main__":
    selfcheck()
    for p in sys.argv[1:]:
        run(p)
