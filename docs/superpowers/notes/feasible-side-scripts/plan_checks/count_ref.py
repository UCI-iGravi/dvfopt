import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import other_measures as om
import whole_cell as wc

f = np.random.default_rng(5).normal(0, 0.45, (3, 7, 8, 9))
p = sys.argv[2]
np.save(p, f)
om.run(p)
wc.run(p)
