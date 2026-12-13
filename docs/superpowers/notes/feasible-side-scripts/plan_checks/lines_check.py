"""Every expected line of the plan's Task 2 test is in today's printed output: BLOCK OUTPUT."""

import ast
import pathlib
import sys

tree = ast.parse(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
out = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')
want = [
    n.value
    for n in ast.walk(tree)
    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith('  ')
]
print(len(want), 'expected lines')
for line in want:
    print('ok  ' if line in out else 'MISS', line)
