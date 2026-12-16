#!/usr/bin/env python3
"""Run the accepted kernels of the test suites on the device and compare with what Verus proved.

usage: suite.py [--json OUT] [ID ...]

Every accepted case of gpu/tests/kernels is compiled to PTX and checked (`ptx.py`). If it has a
host, the host runs, and each value that it loads from the device and that Verus proved equal to a
number (`let v = dev.download(..); assert(v == 77);`) is compared with what was loaded. The cases
are not verified again here: step `kernels` does that.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import build

TESTS = os.path.join(build.ROOT, "gpu", "tests", "kernels")


def proved(text):
    """[number or None] for each `download` of `host`, in the order of the text."""
    host = re.sub(r"//[^\n]*", "", text[text.index("pub fn host("):])
    out = []
    for m in re.finditer(r"dev\.download\(", host):
        statement = host[max(host.rfind(c, 0, m.start()) for c in ";{}") + 1:m.start()]
        to = re.match(r"\s*let\s+(?:mut\s+)?(\w+)[^=]*=\s*$", statement)
        n = to and re.search(r"\bassert\(\s*%s\s*==\s*(0x[0-9a-fA-F_]+|\d[\d_]*)(?:u32)?\s*\)" % to.group(1),
                             host[m.end():])
        out.append(int(n.group(1).replace("_", ""), 0) if n else None)
    return out


def one(path):
    """(verdict, detail)"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    work = tempfile.mkdtemp(prefix="backend-")
    try:
        if not re.search(r"\bpub fn host\(\s*\)", text):
            kernel = os.path.join(work, "kernel.rs")
            shutil.copy(path, kernel)
            build.ptx.check(build.device(work, kernel, build.glue(build.kernels(kernel))[0]))
            return "compiled", "no host"
        program, _ = build.build(path, work, verify=False)
        done = subprocess.run([program], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
                              env=dict(os.environ, GPU_TRACE="1"))
        if done.returncode:
            return "FAILED", done.stdout.strip().split("\n")[-1][:200]
        seen = [int(v) for v in re.findall(r"^download \[\d+\] = (\d+)$", done.stdout, re.M)]
        want = proved(text)
        if len(seen) != len(want):
            return "ran", "%d values loaded, in a loop or in a function" % len(seen)
        wrong = ["%d, proved %d" % (s, w) for s, w in zip(seen, want) if w is not None and s != w]
        if wrong:
            return "WRONG", "; ".join(wrong)
        n = sum(w is not None for w in want)
        return ("as proved", "%d values" % n) if n else ("ran", "%d values, none proved to be a number" % len(seen))
    except build.ptx.Refused as e:
        return "refused", str(e)[:300]
    except SystemExit as e:
        return "refused" if "PTX is refused" in str(e) else "NOT BUILT", re.sub(r"\s+", " ", str(e))[:400]
    except subprocess.TimeoutExpired:
        return "FAILED", "still running after 120 s"
    finally:
        shutil.rmtree(work)


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    only = [a for a in argv if a != "--json" and a != out]
    rows, found = [], {}
    with open(os.path.join(TESTS, "items.txt")) as f:
        rows = [l.split()[:3] for l in f if l.strip() and not l.startswith("#")]
    for name, verdict, path in rows:
        if verdict == "verifies" and (not only or name in only):
            found[name] = one(os.path.join(TESTS, path))
            print("%-7s %-10s %s" % ((name,) + found[name]), flush=True)
    kinds = [v for v, _ in found.values()]
    print("---- %d cases: %s" % (len(kinds), ", ".join("%d %s" % (kinds.count(k), k) for k in sorted(set(kinds)))))
    if out:
        with open(out, "w") as f:
            json.dump(found, f, indent=1)
    return any(k in ("WRONG", "FAILED", "NOT BUILT") for k in kinds)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
