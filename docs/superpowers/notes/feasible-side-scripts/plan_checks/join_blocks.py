"""Joins the plan's blocks into the two files they describe: join_blocks.py BLOCKS OUT."""

import pathlib
import sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)


def read(k):
    return (src / f'block{k:02d}.py').read_text(encoding='utf-8').rstrip('\n')


(out / 'six_baselines.py').write_text(read(0) + '\n', encoding='utf-8', newline='\n')
head = read(1).replace('import os\n', 'import json\nimport os\n', 1)
body = '\n\n\n'.join([head, *[read(k) for k in range(2, 11)]])
(out / 'test_fsp_cells.py').write_text(body + '\n', encoding='utf-8', newline='\n')
