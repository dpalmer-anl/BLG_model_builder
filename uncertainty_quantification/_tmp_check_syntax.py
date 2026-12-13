import ast
from pathlib import Path

p = Path(__file__).with_name("run_uq_propagation_relaxation.py")
try:
    ast.parse(p.read_text(encoding="utf-8"))
    print("OK")
except SyntaxError as e:
    print(f"{e.msg} at line {e.lineno}")
    lines = p.read_text(encoding="utf-8").splitlines()
    i = max(0, (e.lineno or 1) - 5)
    j = min(len(lines), (e.lineno or 1) + 5)
    for n in range(i, j):
        print(f"{n+1:5d}|{lines[n]}")
