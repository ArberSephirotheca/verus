#!/usr/bin/env python3
"""device.py of gpu/tools (`gpu/x run`), with the proposal (the gpu.rs of this directory and the two
files beside it) as the trusted module: verify a program against the proposal, build it, and run
its `pub fn host()` on this machine's device.

usage: device.py FILE.rs [--trace] [--no-run] [--keep DIR]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import harness  # noqa: E402

harness.GPU = os.path.join(HERE, "gpu.rs")
import device  # noqa: E402

if __name__ == "__main__":
    sys.exit(device.main())
