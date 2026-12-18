"""List or extract the python blocks of a plan: plan_blocks.py PLAN [OUTDIR]."""

import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8').split('\n')
blocks, cur, start = [], None, 0
for i, line in enumerate(lines, 1):
    if cur is None and line.strip() == '```python':
        cur, start = [], i
    elif cur is not None and line.strip() == '```':
        blocks.append((start, cur))
        cur = None
    elif cur is not None:
        cur.append(line)
for k, (start, body) in enumerate(blocks):
    compile('\n'.join(body), f'block{k}', 'exec')
    print(k, start, len(body), '|', next(s for s in body if s.strip())[:70])
if len(sys.argv) > 2:
    out = pathlib.Path(sys.argv[2])
    out.mkdir(exist_ok=True)
    for k, (_start, body) in enumerate(blocks):
        (out / f'block{k:02d}.py').write_text('\n'.join(body) + '\n', encoding='utf-8')
