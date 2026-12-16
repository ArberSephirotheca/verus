#!/usr/bin/env python3
"""The tests that run on a device (the step `device`). Exit status 0 iff nothing is wrong.

usage: device_tests.py [--json OUT] [ID ...]

1. `gpu/tests/device/items.txt`: programs that run and programs that are refused, and PTX that the
   check of collective operations (`ptx.py`) has to accept or to refuse.
2. Every accepted case of `gpu/tests/kernels` is compiled to PTX and checked. If it has a host, the
   host runs, and each value that it loads from the device and that Verus proved equal to a number
   (`let v = dev.download(..); assert(v == 77);`) is compared with what was loaded. The cases are not
   verified again here: the step `kernels` does that.

On a machine without a CUDA device only the PTX of the first part is checked, and the last line says so.
"""
import concurrent.futures
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import device

ITEMS = os.path.join(device.ROOT, "gpu", "tests", "device")
CASES = os.path.join(device.ROOT, "gpu", "tests", "kernels")


def there_is_a_device():
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        n = ctypes.c_int(0)
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0
    except OSError:
        return False


def rows(folder, columns):
    with open(os.path.join(folder, "items.txt")) as f:
        return [l.rstrip("\n").split(None, columns - 1) for l in f if l.strip() and not l.startswith("#")]


# ---- 1. the items

def contains(text, parts):
    at = 0
    for part in parts:
        at = text.find(part, at)
        if at < 0:
            return False
        at += len(part)
    return True


def item(want, files, expected):
    files = [os.path.join(ITEMS, f) for f in files.split("+")]
    tool = ["ptx.py"] if want in ("accepts", "refuses") else ["device.py", "--trace"]
    done = subprocess.run([sys.executable, os.path.join(device.HERE, tool[0])] + files + tool[1:], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if (done.returncode == 0) == (want in ("runs", "accepts")) and contains(done.stdout, expected.split("|")):
        return "OK", want
    return "MISMATCH", "%s is expected, with `%s`\n%s" % (want, expected, done.stdout[-1500:])


# ---- 2. the cases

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


def case(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    work = tempfile.mkdtemp(prefix="gpu-run-")
    try:
        if not re.search(r"\bpub fn host\(\s*\)", text):
            kernel = os.path.join(work, "kernel.rs")
            shutil.copy(path, kernel)
            device.ptx.check(device.device(work, kernel, device.glue(device.kernels(kernel))[0]))
            return "compiled", "no host"
        program, _ = device.build(path, work, verify=False)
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
    except device.ptx.Refused as e:
        return "REFUSED", str(e)[:300]
    except SystemExit as e:
        return "NOT BUILT", re.sub(r"\s+", " ", str(e))[:400]
    except subprocess.TimeoutExpired:
        return "FAILED", "still running after 120 s"
    finally:
        shutil.rmtree(work)


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    only = [a for a in argv if a != "--json" and a != out]
    here = there_is_a_device()
    jobs = [(r[0], item, r[1:]) for r in rows(ITEMS, 4) if here or r[1] in ("accepts", "refuses")]
    if here:
        jobs += [(r[0], case, (os.path.join(CASES, r[2]),)) for r in rows(CASES, 4) if r[1] == "verifies"]
    jobs = [j for j in jobs if not only or j[0] in only]
    found = {}
    with concurrent.futures.ThreadPoolExecutor(device.SLOTS) as pool:
        for (name, _, _), result in zip(jobs, pool.map(lambda j: j[1](*j[2]), jobs)):
            found[name] = result
            print("%-7s %-10s %s" % ((name,) + result), flush=True)
    kinds = [v for v, _ in found.values()]
    bad = sum(k.isupper() and k != "OK" for k in kinds)
    print("---- %d programs, %d wrong: %s" % (len(kinds), bad, ", ".join(
        "%d %s" % (kinds.count(k), k) for k in sorted(set(kinds)))))
    if not here:
        print("---- SKIPPED: everything that runs on a device (there is no CUDA device on this machine)")
    if out:
        with open(out, "w") as f:
            json.dump(found, f, indent=1)
    return bad != 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
