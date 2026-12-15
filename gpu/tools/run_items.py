#!/usr/bin/env python3
"""Run check.py on the items of an items file, several at a time.

usage: run_items.py [ITEMS_FILE] [-j N] [--only ID ...] [--list]

ITEMS_FILE (default: items.txt in the current directory) has lines `ID verifies|rejected FILE`
with FILE relative to the directory of ITEMS_FILE; lines that start with `#` are comments and
are printed as they are. A line `ID verifies|rejected FILE NAME` is an implementation, checked
against the specification gpu/spec/NAME.rs (check.py --spec NAME). One line per item is printed, in the order of the file, as check.py
prints it, then `---- N items, F mismatches`. Exit status 0 iff every item is OK.

-j N        run N items at a time (default: $GPU_JOBS, else two thirds of the cores)
--only ID   run only these items (no comment lines are printed then)
--list      print `ID EXPECTED FILE` of the selected items and run nothing
"""
import concurrent.futures
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "check.py")


def default_jobs():
    env = os.environ.get("GPU_JOBS")
    if env:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 1) * 2 // 3)


def read_items(path):
    """The lines of an items file: ("comment", text) or ("item", id, expected, file), with the
    name of a specification as one more element where the line has one."""
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0].startswith("#"):
                out.append(("comment", line.rstrip("\n")))
            elif len(parts) >= 3 and parts[1] in ("verifies", "rejected"):
                out.append(("item", parts[0], parts[1], parts[2]) + tuple(parts[3:4]))
            else:
                raise SystemExit("%s: not `ID verifies|rejected FILE`: %s" % (path, line.strip()))
    return out


def run_one(item, cwd):
    ident, expected, file = item[1:4]
    p = subprocess.run(
        [sys.executable, CHECK, ident, expected, file] + (["--spec", item[4]] if len(item) > 4 else []),
        cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    return p.returncode, p.stdout


def main(argv):
    path, jobs, only, listing = "items.txt", default_jobs(), [], False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-j":
            jobs = max(1, int(argv[i + 1]))
            i += 2
        elif a.startswith("-j") and a[2:].isdigit():
            jobs = max(1, int(a[2:]))
            i += 1
        elif a == "--only":
            i += 1
            while i < len(argv) and not argv[i].startswith("-"):
                only.append(argv[i])
                i += 1
        elif a == "--list":
            listing = True
            i += 1
        elif a in ("-h", "--help"):
            sys.stdout.write(__doc__)
            return 0
        else:
            path = a
            i += 1
    cwd = os.path.dirname(os.path.abspath(path))
    lines = read_items(path)
    if only:
        known = {l[1] for l in lines if l[0] == "item"}
        missing = [x for x in only if x not in known]
        if missing:
            raise SystemExit("%s has no item %s" % (path, ", ".join(missing)))
        lines = [l for l in lines if l[0] == "item" and l[1] in only]
    items = [l for l in lines if l[0] == "item"]
    if listing:
        for item in items:
            print(*item[1:])
        return 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {id(l): pool.submit(run_one, l, cwd) for l in items}
        for l in lines:  # print in the order of the file, each line as soon as it is known
            if l[0] == "comment":
                print(l[1], flush=True)
                continue
            code, out = futures[id(l)].result()
            sys.stdout.write(out)
            sys.stdout.flush()
            if code != 0:
                failed += 1
    try:
        os.rmdir(os.path.join(HERE, ".tmp"))
    except OSError:
        pass
    print("---- %d items, %d mismatches" % (len(items), failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
