#!/usr/bin/env python3
"""Whether the draft `decoder.rs` of this directory is a specification that Verus accepts: the
root of the gate (gpu/tools/harness.py) without an implementation, with the proposal of RFC 0019
(gpu/proto/sqrt/gpu.rs) as the trusted module and the draft among the specifications of gpu/spec.
With IMPLEMENTATION.rs: the gate itself, the implementation against the draft.

usage: check.py [--draft OTHER.rs] [IMPLEMENTATION.rs] [verus flags]
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import harness  # noqa: E402

harness.GPU = os.path.join(HERE, "..", "sqrt", "gpu.rs")


def main():
    args = sys.argv[1:]
    draft = os.path.join(HERE, "decoder.rs")
    if args and args[0] == "--draft":
        draft = os.path.abspath(args[1])
        args = args[2:]
    kernel = args.pop(0) if args and args[0].endswith(".rs") else None
    work = harness.tmp_dir("draft-")
    try:
        specs = os.path.join(work, "spec")
        shutil.copytree(harness.SPECS, specs)
        shutil.copy(draft, os.path.join(specs, "decoder.rs"))
        harness.SPECS = specs
        if kernel:
            root = harness.make_root(kernel, work, "decoder")
        else:
            empty = os.path.join(work, "none.rs")
            open(empty, "w").close()
            root = harness.make_root(empty, work, "decoder")
            with open(root) as f:
                text = f.read()
            with open(root, "w") as f:
                f.write(text[:text.index(harness.LOCKED + "mod gate")])
        return subprocess.call([harness.VERUS] + harness.BASE_FLAGS + args + [root], cwd=work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            os.rmdir(os.path.join(harness.HERE, ".tmp"))
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
