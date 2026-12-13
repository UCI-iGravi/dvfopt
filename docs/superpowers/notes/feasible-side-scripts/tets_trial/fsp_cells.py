# Trial of 2026-12-10, evening (throwaway): fsp_tets_c.py with the compiled cell element of
# cell_kernels.py (FSP_CELL = c35 | c33 | c27 | c6 | c34) in place of the tetrahedron.
#   python -u fsp_cells.py IN.npy TAG slab=24 workers=4 out=DIR     (the options of fsp_tets_c.py)
# The element is put in place at import, so the workers of a spawn pool (which import this
# script again before they take a task) run the same element.
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cell_kernels  # noqa: E402

F = cell_kernels.install()

if __name__ == '__main__':
    F.main()
