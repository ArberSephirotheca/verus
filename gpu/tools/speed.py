#!/usr/bin/env python3
"""How fast the code of rustc is, next to nvcc's: kernels.rs against kernels.cu of
gpu/tests/device/speed.

usage: speed.py

Both are compiled to PTX and then by the same `ptxas`. The first table has nvcc as people run it, the
second with `-fmad=false`, with which the results have to be the same bit by bit.
"""
import os
import shutil
import sys
import tempfile

import bench
import device

HERE = os.path.join(device.ROOT, "gpu", "tests", "device", "speed")


def main():
    work = tempfile.mkdtemp(prefix="gpu-run-")
    try:
        kernel = os.path.join(work, "kernel.rs")
        shutil.copy(os.path.join(HERE, "kernels.rs"), kernel)
        rust = device.device(work, kernel, device.glue(device.kernels(kernel))[0])
        print("collective operations, each reached by all: %s" % device.ptx.check(rust))
        bench.tool("nvcc", "-O2", "-o", "speed", os.path.join(HERE, "speed.cpp"), "-lcuda", "-L" + device.libcuda(work),
                   cwd=work)
        with open(os.path.join(work, "rust.image"), "wb") as f:
            code, rust_count = bench.machine_code(work, rust)
            f.write(code)
        for flags in ([], ["-fmad=false"]):
            bench.tool("nvcc", "-arch=" + device.CPU, "-ptx", "-o", "cuda.ptx", *flags, os.path.join(HERE, "kernels.cu"),
                       cwd=work)
            with open(os.path.join(work, "cuda.ptx")) as f:
                code, count = bench.machine_code(work, f.read())
            with open(os.path.join(work, "cuda.image"), "wb") as f:
                f.write(code)
            print("rustc, then nvcc %s   instructions: %s" % (" ".join(flags), ", ".join(
                "%s %d %d" % (k, rust_count[k], count[k]) for k in count)))
            print(device.run([os.path.join(work, "speed"), "rust.image", "cuda.image"], cwd=work)[1], end="")
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    sys.exit(main())
