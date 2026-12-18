#!/usr/bin/env python3
"""check.py of gpu/tools, with the proposal (the gpu.rs of this directory) as the trusted module.

usage: check.py ID verifies|rejected FILE [--verbose]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import harness  # noqa: E402

harness.GPU = os.path.join(HERE, "gpu.rs")
import check  # noqa: E402

if __name__ == "__main__":
    sys.exit(check.main())
