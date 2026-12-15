#!/usr/bin/env python3
"""Check one benchmark item with the complete checker and decide OK / MISMATCH.

usage: check.py ID EXPECTED FILE [--spec NAME] [--verbose]     EXPECTED is 'verifies' or 'rejected'

The complete checker is ONE tool: Verus with the participation pass (this repository's
Verus), run as `verus --no-cheating --no-external-by-default` on the crate root
that harness.py generates: gpu.rs as the trusted module, FILE as the module `kernel`, locked
with `#[verus::untrusted]` and `#[forbid(unsafe_code)]`.

There is no lint and no pattern matching on source text any more. What lint.py (rules D, T,
X, A) used to check outside Verus is now checked inside it, on resolved items.

A negative item is OK only if every reported problem is at an INTENDED PLACE. Intended places
are marked by a trailing comment on the line to be blamed (in FILE, or in a file of the same
directory that FILE loads):

    //~ ERROR[tag]     must be reported
    //~ ERROR?[tag]    follow-on error: accepted if reported, not required

The blamed line is: for a failed precondition, the call (Verus's primary span); for a failed
postcondition, the `fn` line of the function whose body fails it; otherwise the primary span.
`tag` is the short name of the obligation. For obligations of gpu.rs it is read from Verus's
own diagnostic: the library clause that Verus labels "failed precondition" / "failed this
postcondition" / "invariants opened by caller" carries a comment `// OBL[short-name: explanation]`.
So the obligation printed is the one Verus blamed, not one this script guessed. Other tags:
    msg:TEXT   any Verus/rustc error whose message contains TEXT
    pass       an error of the participation pass (`lint` is accepted as an old name for it)

With `--spec NAME`, FILE is an implementation and the root is the root of the gate (harness.py):
FILE is measured against the specification gpu/spec/NAME.rs. An error that is not located in
the implementation's files (the gate's own line, when `Impl` does not implement the trait; the
expansion of a macro of the standard library, such as `panic!`) is blamed at the line of FILE
that declares `Impl`, or at its first line.
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402

# Messages of the participation pass (vir/src/warp_participation.rs and its attribute checks)
PASS = [
    "may execute with only part of its",
    "in a function that is not marked `#[verifier::warp(convergent)]`",
    "inside a closure",
    "through `dyn`",
    "with an associated type among its type arguments",
    "cannot be used as a function value",
    "is not checked by Verus",
    "which is not checked for termination",
    "termination checking cannot be switched off for",
    "the termination of this loop is assumed",
    "must be declared on the method in the trait",
    "can be used only on",
    "only one `warp`, `block` or `cluster` role attribute",
    # the trust policy that the participation check relies on (`--no-cheating`)
    "the roles `primitive` and `uniform`",
    "`#[verifier::exec_allows_no_decreases_clause]` not allowed with `--no-cheating`",
    "`#[verifier::assume_termination]` on a loop not allowed with `--no-cheating`",
    "`#[verifier::external]` on a trait implementation is not allowed with `--no-cheating`",
]

OBL = re.compile(r"OBL\[([^\]]*)\]")
MARK = re.compile(r"//~\s*ERROR(\??)\[([^\]]*)\]")
FN = re.compile(r"\bfn\s+(\w+)")


def obl_of(span):
    for t in span.get("text", []):
        m = OBL.search(t.get("text", ""))
        if m:
            return m.group(1)
    return None


def fn_line_above(lines, line):
    k = line
    while k >= 1:
        if k <= len(lines) and FN.search(lines[k - 1]):
            return k
        k -= 1
    return line


class Sources:
    """The item file and the files of its directory: text and //~ markers, by basename."""

    def __init__(self, path):
        self.dir = os.path.dirname(os.path.abspath(path))
        self.main = os.path.basename(path)
        self.cache = {}

    def lines(self, base):
        if base not in self.cache:
            p = os.path.join(self.dir, base)
            text = ""
            if base != "gpu.rs" and os.path.isfile(p):
                with open(p) as f:
                    text = f.read()
            self.cache[base] = text.split("\n")
        return self.cache[base]

    def is_item_file(self, file_name):
        p = os.path.abspath(file_name)
        return os.path.dirname(p) == self.dir and os.path.abspath(harness.GPU) != p

    def markers(self):
        """-> (expected, optional): lists of (basename, line, tag) over the item file and the files of
        its directory that it declares as modules (`mod NAME;`, `#[path = "NAME.rs"]`). This only
        decides where //~ markers are read from; it plays no part in accepting a kernel."""
        expected, optional = [], []
        names = [self.main]
        code = "\n".join(l.split("//")[0] for l in self.lines(self.main))
        declared = re.findall(r'#\s*\[\s*path\s*=\s*"([^"/]+\.rs)"\s*\]', code)
        declared += [m + ".rs" for m in re.findall(r"\bmod\s+(\w+)\s*;", code)]
        for other in declared:
            if other not in names and os.path.isfile(os.path.join(self.dir, other)):
                names.append(other)
        for base in names:
            for no, l in enumerate(self.lines(base), 1):
                for m in MARK.finditer(l):
                    (optional if m.group(1) else expected).append((base, no, m.group(2).strip()))
        return expected, optional


def run_verus(path, src, spec=None):
    work = harness.tmp_dir("vir-")
    root = harness.make_root(path, work, spec)
    cmd = [harness.VERUS] + harness.BASE_FLAGS + ["--multiple-errors", "20", "--error-format=json"]
    cmd += os.environ.get("VERUS_EXTRA", "").split()
    cmd.append(root)
    p = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    vir = None
    shutil.rmtree(work, ignore_errors=True)
    text = p.stdout + "\n" + p.stderr
    summary = ""
    found = []  # (file, line, short tag, long tag, where)
    for l in text.split("\n"):
        l = l.strip()
        if l.startswith("verification results::"):
            summary = l.replace("verification results:: ", "")
        if not l.startswith("{"):
            continue
        try:
            d = json.loads(l)
        except ValueError:
            continue
        msg = d.get("message", "")
        if d.get("level") != "error" or msg.startswith("aborting due to"):
            continue
        spans = d.get("spans", [])
        prim = next((s for s in spans if s.get("is_primary")), None)
        by_label = {}
        for s in spans:
            if s.get("label"):
                by_label.setdefault(s["label"], s)
        here = lambda s: s is not None and src.is_item_file(s["file_name"])  # noqa: E731
        base_of = lambda s: os.path.basename(s["file_name"])  # noqa: E731
        file, line, tag = None, None, "msg:" + msg
        if any(pat in msg for pat in PASS):
            tag = "pass: " + msg
        if msg == "precondition not satisfied":
            clause = by_label.get("failed precondition")
            tag = (obl_of(clause) if clause else None) or "precondition"
            if here(prim):
                file, line = base_of(prim), prim["line_start"]
        elif msg == "postcondition not satisfied":
            clause = by_label.get("failed this postcondition")
            tag = (obl_of(clause) if clause else None) or "postcondition"
            end = by_label.get("at the end of the function body")
            if here(end):
                file = base_of(end)
                line = fn_line_above(src.lines(file), end["line_start"])
            else:  # failed at a `return` statement
                for s in spans:
                    if not s.get("is_primary") and here(s):
                        file = base_of(s)
                        line = fn_line_above(src.lines(file), s["line_start"])
        elif msg == "callee may open invariants that caller cannot":
            clause = by_label.get("invariants opened by caller")
            tag = (obl_of(clause) if clause else None) or tag
            call = by_label.get("at this call-site") or prim
            if here(call):
                file, line = base_of(call), call["line_start"]
        elif here(prim):
            file, line = base_of(prim), prim["line_start"]
        where = "%s:%s" % (file, line) if line else (
            "%s:%s" % (os.path.basename(prim["file_name"]), prim["line_start"]) if prim else "?")
        short = tag if tag.startswith("msg:") else tag.split(":")[0].strip()
        found.append((file, line, short, tag, where))
    ok = p.returncode == 0 and not found and ", 0 errors" in summary
    return ok, summary, found, vir, text, p.returncode


IMPL = re.compile(r"\b(struct|type|enum)\s+Impl\b")


def at_impl(src, f):
    """(the gate) Where an error outside the implementation's files is blamed: the line of `Impl`."""
    file, line, short, tag, where = f
    if file is not None:
        return f
    line = next((no for no, l in enumerate(src.lines(src.main), 1) if IMPL.search(l)), 1)
    origin = "the gate" if where.startswith(harness.CRATE + ".rs:") else "from " + where
    return (src.main, line, short, tag, "%s:%d (%s)" % (src.main, line, origin))


def locate_lint(src, file, line, msg):
    """Rule X has no source position in the VIR: blame the unique `fn NAME` line if there is one."""
    if line:
        return file, line
    m = re.search(r"`([^`]*)`", msg)
    name = m.group(1).split("::")[-1] if m else None
    hits = [no for no, l in enumerate(src.lines(src.main), 1)
            if name and re.search(r"\b(fn|struct|enum)\s+%s\b" % re.escape(name), l)]
    return src.main, (hits[0] if len(hits) == 1 else 1)


def matches(exp_tag, f):
    _file, _line, short, long_tag, _where = f
    if exp_tag == "lint":  # old name
        exp_tag = "pass"
    if exp_tag.startswith("msg:"):
        return long_tag.startswith("msg:") and exp_tag[4:].strip() in long_tag
    return exp_tag == short


def main():
    ident, expect, path = sys.argv[1], sys.argv[2], sys.argv[3]
    verbose = "--verbose" in sys.argv
    spec = sys.argv[sys.argv.index("--spec") + 1] if "--spec" in sys.argv else None
    src = Sources(path)
    expected, optional = src.markers()

    v_ok, summary, found, vir, raw, rc = run_verus(path, src, spec)
    problems = [at_impl(src, f) for f in found] if spec else list(found)

    layers = "verus=%s" % ("verifies" if v_ok else "REJECTS")
    if spec:
        layers += " spec=" + spec
    accepted = v_ok
    observed = "verifies" if accepted else "rejected"
    ok = observed == expect
    notes = []
    if expect == "verifies":
        if expected or optional:
            ok = False
            notes.append("positive item must not contain //~ ERROR markers")
        if accepted:
            notes.append(summary)
        else:
            notes += ["UNEXPECTED %s at %s" % (f[3], f[4]) for f in problems]
            if not problems:
                notes.append("verus exit code %d, %s" % (rc, summary or "no summary"))
    elif accepted:
        notes.append("the checker accepted it: " + summary)
    else:
        if not expected:
            ok = False
            notes.append("negative item has no //~ ERROR marker")
        same_place = lambda e, f: e[0] == f[0] and e[1] == f[1] and matches(e[2], f)  # noqa: E731
        remaining = list(expected)
        for f in problems:
            hit = next((e for e in remaining if same_place(e, f)), None)
            if hit is not None:
                remaining.remove(hit)
                notes.append("%s at %s" % (f[3], f[4]))
            elif any(same_place(e, f) for e in expected):
                notes.append("%s at %s (again)" % (f[3], f[4]))
            elif any(same_place(e, f) for e in optional):
                notes.append("(follow-on: %s at %s)" % (f[3], f[4]))
            else:
                ok = False
                notes.append("UNEXPECTED %s at %s" % (f[3], f[4]))
        for e in remaining:
            ok = False
            notes.append("MISSING expected [%s] at %s:%d" % (e[2], e[0], e[1]))
        if not problems:
            ok = False
            notes.append("verus failed without a diagnostic (exit code %d)" % rc)
    print("%-8s expected=%-8s observed=%-8s %-8s [%s] %s" % (
        ident, expect, observed, "OK" if ok else "MISMATCH", layers, " | ".join(notes)))
    if verbose or not ok:
        for l in raw.split("\n"):
            l = l.strip()
            if l.startswith("{"):
                try:
                    sys.stderr.write(json.loads(l).get("rendered") or "")
                except ValueError:
                    pass
            elif l:
                sys.stderr.write(l + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
