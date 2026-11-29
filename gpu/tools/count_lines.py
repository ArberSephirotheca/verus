#!/usr/bin/env python3
"""Annotation-burden count for the kernel files (non-blank, non-comment lines).

usage: count_lines.py [--json] FILE.rs ...

Categories (per file):
  exec      executable kernel code: the kernel struct (its fields are the kernel parameters)
            and the executable lines of `impl Kernel { fn body }` and of other exec functions
  contract  the user-supplied contract: everything inside `impl Protocol for ..` (launch
            contract, footprints, schedules, operand invariant, the race_free proof) and
            inside `impl GridProtocol for ..` (the grid_free proof)
  annot     proof annotations inside executable code: loop `invariant`/`decreases` clauses,
            `proof { }` blocks, `assert`s, ghost lets, verifier attributes
  aux       auxiliary spec functions and lemmas outside the two impls
  host      the host-side launch function
  (boilerplate: the use lines and the `verus!` braces; reported, not counted)
spec+proof = contract + annot + aux.
"""
import json
import re
import sys


def strip_comment(line):
    out, i, in_str = [], 0, False
    while i < len(line):
        c = line[i]
        if in_str:
            out.append(c)
            if c == "\\":
                i += 1
                if i < len(line):
                    out.append(line[i])
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif line.startswith("//", i):
            break
        else:
            out.append(c)
        i += 1
    return "".join(out).rstrip()


def depth_delta(line):
    return line.count("{") - line.count("}")


def count(path):
    with open(path) as f:
        raw = f.read().split("\n")
    lines = [strip_comment(l) for l in raw]
    cat = {"exec": 0, "contract": 0, "annot": 0, "aux": 0, "host": 0, "boilerplate": 0}
    i, n = 0, len(lines)

    def block_end(start):
        """Index of the line that closes the brace block opened at/after `start`."""
        d, k, opened = 0, start, False
        while k < n:
            d += depth_delta(lines[k])
            opened = opened or "{" in lines[k]
            if opened and d <= 0:
                return k
            k += 1
        return n - 1

    def fn_end(start):
        """Closing line of the fn starting at `start` (its clauses may contain braces)."""
        k = start
        while k < n and not (lines[k].strip() == "{" or (k == start and lines[k].rstrip().endswith("{"))):
            k += 1
        return block_end(k)

    def count_exec_fn(start, end):
        """Classify the lines of an exec fn (signature..closing brace)."""
        k = start
        in_sig = True
        while k <= end:
            s = lines[k].strip()
            if not s:
                k += 1
                continue
            if in_sig:
                # signature: the `fn ..(..)` line and the opening brace are exec; the
                # requires/ensures clauses in between are annotations
                if k == start:
                    cat["exec"] += 1
                    in_sig = not s.endswith("{")
                elif s == "{":
                    cat["exec"] += 1
                    in_sig = False
                else:
                    cat["annot"] += 1
                k += 1
                continue
            if s.startswith("#["):
                cat["annot"] += 1
                k += 1
            elif re.match(r"proof\s*\{", s):
                e = block_end(k)
                cat["annot"] += sum(1 for x in lines[k:e + 1] if x.strip())
                k = e + 1
            elif re.match(r"assert\b", s) or s.startswith("let ghost") or s.startswith("let tracked"):
                e = k
                while e < end and not lines[e].strip().endswith(";"):
                    e += 1
                cat["annot"] += sum(1 for x in lines[k:e + 1] if x.strip())
                k = e + 1
            elif re.match(r"('\w+:\s*)?(while|loop|for)\b", s) and not s.endswith("{"):
                cat["exec"] += 1  # the loop header
                k += 1
                while k <= end and lines[k].strip() != "{":
                    if lines[k].strip():
                        cat["annot"] += 1  # invariant / decreases clauses
                    k += 1
                cat["exec"] += 1  # the opening brace
                k += 1
            else:
                cat["exec"] += 1
                k += 1

    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("use ") or s.startswith("verus!") or s == "}":
            cat["boilerplate"] += 1
            i += 1
        elif re.match(r"pub struct\b", s):
            e = block_end(i)
            cat["exec"] += sum(1 for x in lines[i:e + 1] if x.strip())
            i = e + 1
        elif re.match(r"(#\[verifier::external\]\s*)?impl (Grid)?Protocol for\b", s) or (
                s.startswith("#[verifier::external]") and i + 1 < n and "impl Protocol for" in lines[i + 1]):
            e = block_end(i)
            cat["contract"] += sum(1 for x in lines[i:e + 1] if x.strip())
            i = e + 1
        elif re.match(r"impl Kernel for\b", s):
            e = block_end(i)
            cat["exec"] += 2  # `impl Kernel for X {` and its closing brace
            k = i + 1
            while k < e:
                t = lines[k].strip()
                if not t:
                    k += 1
                elif t.startswith("#["):
                    cat["annot"] += 1
                    k += 1
                else:
                    fe = fn_end(k)
                    count_exec_fn(k, fe)
                    k = fe + 1
            i = e + 1
        elif re.match(r"pub fn host\b", s):
            e = block_end(i)
            cat["host"] += sum(1 for x in lines[i:e + 1] if x.strip())
            i = e + 1
        elif re.match(r"(pub )?fn\b", s):  # other exec functions (helpers)
            e = fn_end(i)
            count_exec_fn(i, e)
            i = e + 1
        elif re.match(r"impl\b", s):  # inherent impl: exec helpers, spec fns, lemmas
            e = block_end(i)
            cat["aux"] += 2  # `impl X {` and its closing brace
            k = i + 1
            while k < e:
                t = lines[k].strip()
                if not t:
                    k += 1
                    continue
                fe = fn_end(k)
                if re.match(r"(pub )?fn\b", t):
                    count_exec_fn(k, fe)
                else:
                    cat["aux"] += sum(1 for x in lines[k:fe + 1] if x.strip())
                k = fe + 1
            i = e + 1
        else:  # free spec fns and proof fns
            e = fn_end(i)
            cat["aux"] += sum(1 for x in lines[i:e + 1] if x.strip())
            i = e + 1
    cat["spec_proof"] = cat["contract"] + cat["annot"] + cat["aux"]
    return cat


def main():
    args = [a for a in sys.argv[1:] if a != "--json"]
    rows = [(p, count(p)) for p in args]
    if "--json" in sys.argv:
        print(json.dumps([{"file": p, **c} for p, c in rows], indent=1))
        return
    print("%-46s %5s %9s %6s %4s %11s %5s" % ("file", "exec", "contract", "annot", "aux", "spec+proof", "host"))
    for p, c in rows:
        print("%-46s %5d %9d %6d %4d %11d %5d" % (p, c["exec"], c["contract"], c["annot"], c["aux"], c["spec_proof"], c["host"]))


if __name__ == "__main__":
    main()
