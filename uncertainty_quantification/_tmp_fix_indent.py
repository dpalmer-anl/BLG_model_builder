"""Fix corrupted ``if is_root:`` / ``if ...:`` bodies in relaxation script."""
from __future__ import annotations

from pathlib import Path

path = Path(__file__).with_name("run_uq_propagation_relaxation.py")
lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
out: list[str] = []
i = 0
while i < len(lines):
    line = lines[i]
    out.append(line)
    stripped = line.lstrip(" \t")
    # Only repair simple one-statement suites that lost indentation.
    if stripped.startswith("if ") and stripped.rstrip().endswith(":"):
        indent = len(line) - len(stripped)
        # Find next non-blank, non-comment line
        j = i + 1
        while j < len(lines) and lines[j].strip() == "":
            out.append(lines[j])
            j += 1
        if j >= len(lines):
            i = j
            continue
        nxt = lines[j]
        nxt_stripped = nxt.lstrip(" \t")
        nxt_indent = len(nxt) - len(nxt_stripped)
        # If body is at same or shallower indent than the if, indent it once.
        if nxt_stripped and not nxt_stripped.startswith("#") and nxt_indent <= indent:
            # Don't touch elif/else/except/finally/dedent structural keywords
            # that belong to an outer block — only when clearly a statement.
            first = nxt_stripped.split(None, 1)[0] if nxt_stripped else ""
            if first not in {
                "elif",
                "else:",
                "except",
                "except:",
                "finally:",
                "finally",
                "class",
                "def",
            } and not nxt_stripped.startswith("@"):
                need = indent + 4
                out.append(" " * need + nxt_stripped + ("\n" if nxt.endswith("\n") else ""))
                # If this opened a multi-line (, [, { keep indenting following
                # continuation lines that are currently shallower than need.
                i = j + 1
                # Handle parenthesized print / call blocks: indent until the
                # closing paren line that is currently at <= indent.
                open_parens = nxt_stripped.count("(") - nxt_stripped.count(")")
                open_brackets = nxt_stripped.count("[") - nxt_stripped.count("]")
                open_braces = nxt_stripped.count("{") - nxt_stripped.count("}")
                while i < len(lines) and (
                    open_parens > 0 or open_brackets > 0 or open_braces > 0
                ):
                    cont = lines[i]
                    cs = cont.lstrip(" \t")
                    if cs == "":
                        out.append(cont)
                    else:
                        out.append(" " * need + cs + ("\n" if cont.endswith("\n") else ""))
                    open_parens += cs.count("(") - cs.count(")")
                    open_brackets += cs.count("[") - cs.count("]")
                    open_braces += cs.count("{") - cs.count("}")
                    i += 1
                continue
        i = j
        continue
    i += 1

path.write_text("".join(out), encoding="utf-8")
print(f"Wrote {path}")
