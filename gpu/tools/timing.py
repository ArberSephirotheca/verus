#!/usr/bin/env python3
"""Verification time of the positive items of items.txt (Verus through the harness, no lint).

usage: timing.py [ITEMS_FILE]      one line per item:
    ID wall=..s verus-total=..ms smt=..ms rlimit=..  kernel: smt=..ms rlimit=..  N verified, M errors
`smt` and `rlimit` are Verus's `smt-run` time and resource count for the whole crate (the
trusted module gpu.rs included); the `kernel:` part is the share of the kernel module.
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402


def main():
    items = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "items.txt")
    for line in open(items):
        parts = line.split()
        if len(parts) != 3 or parts[0].startswith("#") or parts[1] != "verifies":
            continue
        ident, _, path = parts
        work = harness.tmp_dir("time-")
        try:
            root = harness.make_root(os.path.join(HERE, path), work)
            t0 = time.time()
            p = subprocess.run([harness.VERUS] + harness.BASE_FLAGS + ["--time", "--output-json", root],
                               cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            wall = time.time() - t0
        finally:
            shutil.rmtree(work, ignore_errors=True)
        try:
            d = json.loads(p.stdout)
            t, r = d["times-ms"], d["verification-results"]
            smt = t["smt"]
            kern = [m for m in smt.get("smt-run-module-times", []) if m["module"].startswith("kernel")]
            print("%-8s wall=%.2fs verus-total=%dms smt=%dms rlimit=%d  kernel: smt=%dms rlimit=%d  %d verified, %d errors" % (
                ident, wall, t["total"], smt["smt-run"], smt["rlimit-run"],
                sum(m["time"] for m in kern), sum(m["rlimit"] for m in kern), r["verified"], r["errors"]))
        except (ValueError, KeyError) as e:
            print("%-8s wall=%.2fs  NO TIMING (%r), exit code %d" % (ident, wall, e, p.returncode))
    try:
        os.rmdir(os.path.join(HERE, ".tmp"))
    except OSError:
        pass


if __name__ == "__main__":
    main()
