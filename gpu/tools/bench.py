#!/usr/bin/env python3
"""rustc against nvcc: the same kernels as Rust and as CUDA.

usage: bench.py [--json OUT] [ID ...]

For every accepted kernel of gpu/tests/kernels that `gpu-kernel emit-cuda` can print as CUDA:
  - both are compiled to PTX and then, by the same `ptxas`, to the instructions of the device
    (`cuobjdump -sass`), which are counted. nvcc runs twice: as people run it, and with
    `-fmad=false`, since by default it makes one operation of a product and a sum;
  - if the kernel has a host, the host runs with rustc's PTX and with nvcc's (`-fmad=false`), on
    the same data, and every buffer is compared bit by bit after every launch.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import device
from device_tests import CASES

CUDA = os.environ.get("CUDA_HOME", "/usr/local/cuda")
ARCH = os.environ.get("GPU_ARCH", "sm_110")  # what both are compiled to; the PTX is for device.CPU
PRELUDE = """
#include <cuda_bf16.h>
#define __assume(x)
__device__ inline unsigned f_to_bf16(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
__device__ inline float bf16_to_f(unsigned h) { return __bfloat162float(__ushort_as_bfloat16((unsigned short) h)); }
__device__ unsigned warp_reduce_sum(unsigned v) {
  for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
  return v;
}
"""


def tool(name, *args, cwd):
    rc, log = device.run([os.path.join(CUDA, "bin", name), *args], cwd=cwd)
    if rc:
        raise SystemExit("%s: %s" % (name, log.strip()[:400]))
    return log


def nvcc(work, text, *flags):
    with open(os.path.join(work, "twin.cu"), "w") as f:
        text = re.sub(r"^__global__", 'extern "C" __global__', text, flags=re.M)
        f.write(PRELUDE + text + "\n")
    tool("nvcc", "-arch=" + device.CPU, "-ptx", "-o", "twin.ptx", *flags, "twin.cu", cwd=work)
    with open(os.path.join(work, "twin.ptx")) as f:
        return f.read()


def machine_code(work, text):
    """The machine code, and {kernel: number of instructions} without the padding at the end"""
    with open(os.path.join(work, "a.ptx"), "w") as f:
        f.write(text)
    tool("ptxas", "-arch=" + ARCH, "-o", "a.cubin", "a.ptx", cwd=work)
    out, name = {}, None
    for line in tool("cuobjdump", "-sass", "a.cubin", cwd=work).split("\n"):
        m = re.search(r"Function : (\S+)", line)
        if m:
            name = m.group(1)
            out[name] = 0
        m = re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
        if m and name and not re.match(r"NOP|BRA 0x[0-9a-f]+$", m.group(1).strip()):
            out[name] += 1
    with open(os.path.join(work, "a.cubin"), "rb") as f:
        return f.read(), out


def ran(path, work, code):
    program, _ = device.build(path, work, verify=False, other=code)
    done = subprocess.run([program], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
                          env=dict(os.environ, GPU_TRACE="1"))
    return done.stdout if done.returncode == 0 else "FAILED\n" + done.stdout


def one(path):
    rc, twin = device.run([device.GPU_KERNEL, "emit-cuda", path])
    if rc:
        return None
    work = tempfile.mkdtemp(prefix="gpu-run-")
    try:
        kernel = os.path.join(work, "kernel.rs")
        shutil.copy(path, kernel)
        rust = device.device(work, kernel, device.glue(device.kernels(kernel))[0])
        device.ptx.check(rust)
        as_usual, exact = nvcc(work, twin), nvcc(work, twin, "-fmad=false")
        codes = [machine_code(work, p) for p in (rust, as_usual, exact)]
        counts = [c for _, c in codes]
        same = "no host"
        with open(path, encoding="utf-8") as f:
            if re.search(r"\bpub fn host\(\s*\)", f.read()):
                a, b = ran(path, work, codes[0][0]), ran(path, work, codes[2][0])
                same = "FAILED" if "FAILED" in a + b else "same" if a == b else "DIFFERENT"
                if same == "FAILED":
                    print("\n".join("    %s" % x for x in (a + b).split("\n")[:6]))
                if same == "DIFFERENT":
                    print("\n".join("    rustc %s\n    nvcc  %s" % (x, y) for x, y in zip(a.split("\n"), b.split("\n")) if x != y))
        return {k: [c.get(k) for c in counts] + [same] for k in counts[0]}
    finally:
        shutil.rmtree(work)


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    only = [a for a in argv if a != "--json" and a != out]
    found = {}
    with open(os.path.join(CASES, "items.txt")) as f:
        rows = [l.split()[:3] for l in f if l.strip() and not l.startswith("#")]
    print("case    kernel                   rustc  nvcc  nvcc -fmad=false   buffers")
    for name, verdict, path in rows:
        if verdict != "verifies" or (only and name not in only):
            continue
        try:
            result = one(os.path.join(CASES, path))
        except (SystemExit, device.ptx.Refused) as e:
            result = {"-": [None, None, None, "FAILED " + re.sub(r"\s+", " ", str(e))[:250]]}
        if result:
            found[name] = result
            for k, (a, b, c, same) in result.items():
                print("%-7s %-24s %5s %5s %5s   %s" % (name, k, a, b, c, same), flush=True)
    if out:
        with open(out, "w") as f:
            json.dump(found, f, indent=1)
    bad = [n for n, r in found.items() if any(str(v[3]).split()[0] in ("FAILED", "DIFFERENT") for v in r.values())]
    print("---- %d cases, %d wrong%s" % (len(found), len(bad), ": " + " ".join(bad) if bad else ""))
    return bad != []


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
