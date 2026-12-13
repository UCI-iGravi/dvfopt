# Are the voxels the standard (central-difference) check flags on an FSP output
# real negatives of the trilinear map, and how negative are they?
import sys
import numpy as np
from dvfopt.jacobian.numpy_jdet import _numpy_jdet_3d
from dvfopt.jacobian.tetrahedron_sign import _voxel_corner_positions
from other_measures import det3

path = sys.argv[1]
f = np.load(path, mmap_mode="r")
_, D, H, W = f.shape
neg = []
n_flag = n_with_corner = 0
worst_gap = 0.0
step = 24
for z0 in range(0, D, step):
    a, b = max(z0 - 1, 0), min(z0 + step + 1, D)
    blk = np.asarray(f[:, a:b], dtype=np.float64)
    j = _numpy_jdet_3d(blk[0], blk[1], blk[2])
    pos = _voxel_corner_positions(blk[0], blk[1], blk[2])
    Jc = np.stack([det3(pos[c | 4] - pos[c & ~4], pos[c | 2] - pos[c & ~2], pos[c | 1] - pos[c & ~1])
                   for c in range(8)])
    d, h, w = j.shape
    mean = np.zeros((d - 2, h - 2, w - 2))
    mn = np.full((d - 2, h - 2, w - 2), np.inf)
    for c in range(8):
        cz, cy, cx = c >> 2, (c >> 1) & 1, c & 1
        part = Jc[c][1 - cz: d - 1 - cz, 1 - cy: h - 1 - cy, 1 - cx: w - 1 - cx]
        mean += part
        mn = np.minimum(mn, part)
    mean /= 8.0
    ji = j[1:-1, 1:-1, 1:-1]
    worst_gap = max(worst_gap, float(np.abs(ji - mean).max()))
    lo = z0 - a - 1 if z0 > 0 else 0                 # planes of this band inside the interior block
    hi = lo + min(step, D - z0) - (1 if z0 == 0 else 0) - (1 if z0 + step >= D else 0)
    ji, mn = ji[lo:hi], mn[lo:hi]
    flag = ji <= 0
    n_flag += int(flag.sum())
    n_with_corner += int((flag & (mn <= 0)).sum())
    neg.append(ji[flag])
neg = np.concatenate(neg)
print(path.replace("\\", "/").split("/")[-1])
print("  interior voxels flagged by the standard check: %d; of those with a negative corner Jacobian of the trilinear map at that voxel: %d" % (n_flag, n_with_corner))
print("  largest |central-difference J - mean of the 8 corner Jacobians| over the volume: %.2e" % worst_gap)
q = np.quantile(neg, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9])
print("  the flagged values: min %.2f, 10th pct %.3f, quartile %.3f, median %.3f, upper quartile %.3f, 90th pct %.4f" % tuple(q))
print("  flagged voxels below -0.01: %d (%.1f %%); below -0.1: %d (%.1f %%); below -1: %d (%.1f %%)" % (
    (neg < -0.01).sum(), 100.0 * (neg < -0.01).mean(), (neg < -0.1).sum(), 100.0 * (neg < -0.1).mean(),
    (neg < -1).sum(), 100.0 * (neg < -1).mean()))
