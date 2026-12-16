#!/usr/bin/env python3
"""The tests of the prototype (`tests/items.txt`). Exit status 0 iff every line is OK.

usage: run.py [ID ...]      needs a CUDA driver and a device
       run.py --model       the programs of gpu/tests/model against this copy of the model
       run.py --kernels     the kernels of gpu/tests/kernels, likewise
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def contains(text, parts):
    at = 0
    for part in parts:
        at = text.find(part, at)
        if at < 0:
            return False
        at += len(part)
    return True


def main(argv):
    for suite in ("model", "kernels"):
        if argv[:1] == ["--" + suite]:
            sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
            import run_items
            run_items.CHECK = os.path.join(HERE, "check.py")
            os.chdir(HERE)
            return run_items.main([os.path.join("..", "..", "tests", suite, "items.txt")] + argv[1:])
    bad = 0
    with open(os.path.join(HERE, "tests", "items.txt")) as f:
        rows = [l.rstrip("\n").split(None, 3) for l in f if l.strip() and not l.startswith("#")]
    for name, want, path, expected in rows:
        if argv and name not in argv:
            continue
        files = [os.path.join(HERE, "tests", f) for f in path.split("+")]
        tool = [os.path.join(HERE, "ptx.py")] + files if want in ("accepts", "refuses") else [
            os.path.join(HERE, "build.py")] + files + ["--trace"]
        done = subprocess.run([sys.executable] + tool, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ok = (done.returncode == 0) == (want in ("runs", "accepts")) and contains(done.stdout, expected.split("|"))
        bad += not ok
        print("%-4s %-8s %s" % (name, want, "OK" if ok else "MISMATCH\n" + done.stdout[-1500:]), flush=True)
    print("---- %d mismatches" % bad)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
