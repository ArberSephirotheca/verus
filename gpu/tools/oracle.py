#!/usr/bin/env python3
"""Run the original faial-subgroup on a CUDA file and classify its verdict.

usage:
    oracle.py KERNEL.cu [--export-protocol OUT.json] [--timeout SECONDS] [--faial DIR] [-- FAIAL_FLAGS...]
    oracle.py --self-test

Prints one JSON object:
    {"verdict": "drf" | "racy" | "unsupported" | "error",
     "exit":    exit status of faial-drf (null: not run, or killed at the time limit; negative: a signal),
     "commit":  git commit of the faial-subgroup checkout,
     "flags":   FAIAL_FLAGS as given,
     "detail":  short text when the verdict is neither drf nor racy, or when some kernel is neither,
     "kernels": [{"name", "status", "verdict"}, ...]   one per kernel, `status` in the tool's own words,
     "binary":  {"commit", "tree", "matches_commit"}   what the binary says it was built from,
     "protocol": OUT.json if the tool wrote it, else null}

The exit status of oracle.py itself is 0 when faial-drf ran (whatever the verdict) and 2 when it
could not be run (bad arguments, no such file, no binary).

How the tool is run. One run:
    _build/default/drf/bin/main.exe --json FAIAL_FLAGS [--export-protocol OUT.json] KERNEL.cu
in the environment of ~/.local/share/faial-toolchain/env.sh (if that file exists), with cu-to-json on
PATH (~/.local/bin is added if cu-to-json is found nowhere else). The checkout is --faial, else
$FAIAL_SUBGROUP, else the line FAIAL_SUBGROUP=DIR of gpu/local.env (a file of this machine, not
tracked), else `faial-subgroup` next to this repository. OUT.json is removed first, so a file
that is there afterwards is from this run. --timeout is a wall-clock limit of this script (default
600 s); the tool's own solver timeout is its flag -t MILLISECONDS.

Why --json. Without it the tool prints text and its exit status is 0 only if every kernel is
"DRF!" (and also when the file has no kernel at all), 1 if some kernel is anything else: racy,
unsupported, timed out, vacuous, without accesses. The exit status alone cannot tell these apart.
With --json the tool prints a report (last line of stdout) and exits 0 whatever the report says, so
`exit` is 0 for every verdict that comes from a report and tells the failures apart:
    2    the front end failed: cu-to-json reports a syntax error or is not found (the tool's
         source also exits 2 on a bad launch contract or subgroup configuration)
    123  the tool refused its arguments: an --assume that does not apply, --kernel with a name
         that is not there, options that exclude each other
    124  the command line itself is wrong: unknown option, no such file
    125  an uncaught exception in the tool (for example -p with a name that is not a parameter)

How a report is classified. Per kernel:
    ordinary kernel         status "drf" -> drf, "racy" -> racy,
                            "timeout", "vacuous", "zero-accesses" and anything else -> error
    kernel of the subgroup analysis (--subgroup-size; the entry has mem_drf)
                            status "drf" -> drf
                            status "not_drf": mem_drf "not_drf" -> racy (a memory race was found)
                                              mem_drf "unsupported" -> unsupported
                                              otherwise -> error: the memory check timed out or
                                              is unknown, or memory is race free and participation
                                              fails (subgroup_uniformity "undefined_behavior"),
                                              which is a verdict of the tool but not a data race
                            status "vacuous" and anything else -> error
    entry of `rejected`     -> unsupported (the tool declined the kernel: "Kernel ... is unsupported")
For the file: racy if some kernel is racy, else error if some kernel is, else unsupported if some
kernel is, else drf if there is at least one kernel; a report without any kernel is an error.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "faial-subgroup"))
LOCAL_ENV = os.path.join(os.path.dirname(HERE), "local.env")
ENV_SH = os.path.expanduser("~/.local/share/faial-toolchain/env.sh")
LOCAL_BIN = os.path.expanduser("~/.local/bin")
DEFAULT_TIMEOUT = 600
# flags that take the report away or stop the tool before it has a verdict
NOT_THROUGH = {"--json": "oracle.py passes it itself",
               "--export-protocol": "use oracle.py's own --export-protocol, before the `--`",
               "--stop-at": "the tool stops before it has a verdict",
               "--list-kernels": "the tool lists the kernels and has no verdict",
               "--pyz3": "the tool writes a Python module instead of the report",
               "--help": "the tool prints its manual", "--version": "the tool prints its version"}


def classify_kernel(entry):
    """One entry of the report's `kernels` -> (verdict, status in the tool's words)."""
    status = entry.get("status")
    if "mem_drf" in entry:
        memory, participation = entry.get("mem_drf"), entry.get("subgroup_uniformity")
        text = "%s (mem_drf: %s, subgroup_uniformity: %s)" % (status, memory, participation)
        if status == "drf":
            ok = memory == "drf" and participation == "drf" and entry.get("drf_full") == "drf"
            return ("drf" if ok else "error", text)
        if status == "not_drf" and memory == "not_drf":
            return ("racy", text)
        if status == "not_drf" and memory == "unsupported":
            return ("unsupported", text)
        if status == "not_drf" and memory == "drf" and participation == "undefined_behavior":
            return ("error", text + ": incomplete participation, not a data race")
        return ("error", text)
    if status in ("drf", "racy"):
        return (status, status)
    return ("error", str(status))


def classify(report):
    """A --json report of faial-drf -> (verdict, detail, kernels)."""
    kernels = []
    for entry in report.get("kernels") or []:
        verdict, status = classify_kernel(entry)
        kernels.append({"name": entry.get("kernel_name"), "status": status, "verdict": verdict})
    for entry in report.get("rejected") or []:
        status = "rejected: %s" % entry.get("reason")
        if entry.get("path"):
            status += " (%s)" % " -> ".join(map(str, entry["path"]))
        kernels.append({"name": entry.get("kernel_name"), "status": status, "verdict": "unsupported"})
    verdicts = [k["verdict"] for k in kernels]
    if not kernels:
        return ("error", "the report has no kernel: nothing was analysed", kernels)
    verdict = next(v for v in ("racy", "error", "unsupported", "drf") if v in verdicts)
    detail = "; ".join("kernel '%s': %s" % (k["name"], k["status"]) for k in kernels
                       if k["verdict"] not in ("drf", "racy"))
    return (verdict, detail, kernels)


def last_json_line(text):
    """The report is the last line the tool prints (--show-* flags print before it)."""
    for line in reversed(text.split("\n")):
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            return None
        try:
            report = json.loads(line)
        except ValueError:
            return None
        return report if isinstance(report, dict) and "kernels" in report else None
    return None


def short(text, limit=400):
    """The first lines of `text`, without colour codes, on one line."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text or "")
    text = " | ".join(line.strip() for line in text.strip().split("\n") if line.strip())
    return text if len(text) <= limit else text[:limit - 4] + " ..."


def git(root, *args):
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", root] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, universal_newlines=True, stdin=subprocess.DEVNULL)
    except OSError:
        return None
    return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None


def environment():
    """The environment faial-drf runs in -> (env, problem)."""
    env = dict(os.environ)
    if os.path.isfile(ENV_SH):
        try:
            p = subprocess.run(["bash", "-c", '. "$0" >/dev/null && env -0', ENV_SH], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
        except OSError as e:
            return (env, "cannot run bash to read %s: %s" % (ENV_SH, e))
        if p.returncode != 0:
            return (env, "cannot source %s: %s" % (ENV_SH, short(p.stderr.decode(errors="replace"))))
        env = dict(item.split("=", 1) for item in p.stdout.decode(errors="surrogateescape").split("\0")
                   if "=" in item)
    if not shutil.which("cu-to-json", path=env.get("PATH", "")) and \
            os.path.isfile(os.path.join(LOCAL_BIN, "cu-to-json")):
        env["PATH"] = LOCAL_BIN + os.pathsep + env.get("PATH", "")
    return (env, None)


def binary_identity(exe, env, root):
    """What the binary says it was built from, and whether that is the checkout's commit."""
    identity = {"commit": None, "tree": None, "matches_commit": None}
    try:
        p = subprocess.run([exe, "--version"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           universal_newlines=True, env=env, stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return identity
    m = re.match(r"\s*(\S+) \(tree (\S+)\)", p.stdout)
    if m:
        identity["commit"], identity["tree"] = m.group(1), m.group(2)
        head_tree = git(root, "rev-parse", "HEAD^{tree}")
        if head_tree is not None and m.group(2) != "unknown":
            identity["matches_commit"] = (m.group(2) == head_tree)
    return identity


def local_setting(key):
    """A setting of this machine: the environment variable, else the line KEY=VALUE of
    gpu/local.env, else None."""
    value = os.environ.get(key)
    if value:
        return value
    try:
        with open(LOCAL_ENV) as f:
            for line in f:
                name, eq, value = line.strip().partition("=")
                if eq and name.strip() == key and value.strip():
                    return value.strip()
    except OSError:
        pass
    return None


def reference_root(explicit=None):
    """The faial-subgroup checkout that is the reference."""
    return explicit or local_setting("FAIAL_SUBGROUP") or DEFAULT_ROOT


def run(kernel, flags, export=None, timeout=DEFAULT_TIMEOUT, root=None):
    """Run faial-drf on `kernel` -> (the object to print, whether the tool ran)."""
    root = reference_root(root)
    exe = os.path.join(root, "_build", "default", "drf", "bin", "main.exe")
    result = {"verdict": "error", "exit": None, "commit": git(root, "rev-parse", "HEAD"),
              "flags": list(flags), "detail": "", "kernels": [],
              "binary": {"commit": None, "tree": None, "matches_commit": None}, "protocol": None}

    def cannot(why):
        result["detail"] = why
        return (result, False)

    for flag in flags:
        name = flag.split("=", 1)[0]
        if name in NOT_THROUGH:
            return cannot("the flag %s cannot be passed through: %s" % (name, NOT_THROUGH[name]))
    if not os.path.isfile(kernel):
        return cannot("no such file: %s" % kernel)
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        return cannot("the checker is not built: %s" % exe)
    env, problem = environment()
    if problem:
        return cannot(problem)
    result["binary"] = binary_identity(exe, env, root)
    command = [exe, "--json"] + list(flags)
    if export:
        if os.path.lexists(export):
            os.remove(export)
        command += ["--export-protocol", export]
    command.append(kernel)
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        return cannot("cannot run %s: %s" % (exe, e))
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)     # the tool and the translator it started
        except OSError:
            process.kill()
        process.communicate()
        result["detail"] = "no answer after %s s: killed (the limit is oracle.py's --timeout)" % timeout
        return (result, True)
    out, err = out.decode(errors="replace"), err.decode(errors="replace")
    result["exit"] = process.returncode
    if export and os.path.isfile(export):
        result["protocol"] = export
    report = last_json_line(out) if process.returncode == 0 else None
    if report is None:
        said = short(err) or short(out) or "no output"
        if process.returncode == 0:
            result["detail"] = "exit status 0 without a report: %s" % said
        else:
            result["detail"] = "faial-drf exit status %d: %s" % (process.returncode, said)
        return (result, True)
    result["verdict"], result["detail"], result["kernels"] = classify(report)
    return (result, True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = []
    if "--" in argv:
        cut = argv.index("--")
        argv, flags = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(
        prog="oracle.py", usage="oracle.py KERNEL.cu [--export-protocol OUT.json] [--timeout SECONDS] "
        "[--faial DIR] [-- FAIAL_FLAGS...]",
        description="Run the original faial-subgroup on a CUDA file and print its verdict as one JSON "
        "object. The rules are at the top of this file.")
    parser.add_argument("kernel", nargs="?", metavar="KERNEL.cu")
    parser.add_argument("--export-protocol", metavar="OUT.json",
                        help="also have the tool write its protocol (faial-protocol) to OUT.json")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, metavar="SECONDS",
                        help="wall-clock limit for the tool (default %(default)s)")
    parser.add_argument("--faial", metavar="DIR", help="the faial-subgroup checkout (default: "
                        "$FAIAL_SUBGROUP, else FAIAL_SUBGROUP in gpu/local.env, else " + DEFAULT_ROOT + ")")
    parser.add_argument("--self-test", action="store_true", help="check the classification rules and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.kernel:
        parser.print_usage(sys.stderr)
        return 2
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    result, ran = run(args.kernel, flags, args.export_protocol, args.timeout, args.faial)
    sys.stdout.write(json.dumps(result) + "\n")
    return 0 if ran else 2


# ---------------------------------------------------------------------------------------------
# self-test: the classification of reports, on entries copied from real `faial-drf --json` runs
# (faial-subgroup 3b41f9c1; the fields the classification does not read are left out). The file and
# flags of each run are given; `nonuniform` is a kernel written for this test: a __shfl_sync under
# `if (threadIdx.x < 16)`, run with --subgroup-size=32 --block-dim=32.

def self_test():
    def ordinary(name, status):
        return {"kernel_name": name, "status": status, "unknowns": [], "logics": ["DEFAULT"], "errors": []}

    def subgroup(name, status, memory, participation):
        return {"kernel_name": name, "status": status, "mem_drf": memory,
                "subgroup_uniformity": participation, "drf_full": status}

    touch = {"kernel_name": "k", "reason": "undefined-kernel", "path": ["k", "touch"]}
    declined = {"kernel_name": "declined", "reason": "undefined-kernel", "path": ["declined", "touch"]}
    cases = [
        ("drf-saxpy.cu", [ordinary("saxpy", "drf")], [], "drf", ""),
        ("racy-saxpy.cu", [ordinary("saxpy", "racy")], [], "racy", ""),
        ("undefined-call.cu", [], [touch], "unsupported",
         "kernel 'k': rejected: undefined-kernel (k -> touch)"),
        ("discarded-with-survivor.cu", [ordinary("analyzed", "drf")], [declined], "unsupported",
         "kernel 'declined': rejected: undefined-kernel (declined -> touch)"),
        ("zero-accesses-no-memory.cu", [ordinary("k", "zero-accesses")], [], "error",
         "kernel 'k': zero-accesses"),
        ("vacuous-clz-pre.cu --check-pre-sat --assume '__clz(n) > 40'", [ordinary("k", "vacuous")], [],
         "error", "kernel 'k': vacuous"),
        ("drf-loop-mul-chain.cu -t 1", [ordinary("mul_chain", "timeout")], [], "error",
         "kernel 'mul_chain': timeout"),
        ("drf-subgroup-shuffle-syncwarp.cu --subgroup-size=32 --block-dim=32",
         [subgroup("syncwarp_orders_memory_after_shuffle", "drf", "drf", "drf")], [], "drf", ""),
        ("racy-subgroup-shuffle.cu --subgroup-size=32 --block-dim=32",
         [subgroup("shuffle_does_not_order_memory", "not_drf", "not_drf", "drf")], [], "racy", ""),
        ("nonuniform.cu --subgroup-size=32 --block-dim=32",
         [subgroup("nonuniform", "not_drf", "drf", "undefined_behavior")], [], "error",
         "kernel 'nonuniform': not_drf (mem_drf: drf, subgroup_uniformity: undefined_behavior): "
         "incomplete participation, not a data race"),
        ("a file without a kernel", [], [], "error", "the report has no kernel: nothing was analysed"),
        # not from a run: combinations of the entries above
        ("a racy kernel next to a declined one", [ordinary("a", "racy")], [declined], "racy",
         "kernel 'declined': rejected: undefined-kernel (declined -> touch)"),
        ("a timeout next to a declined kernel", [ordinary("a", "timeout")], [declined], "error",
         "kernel 'a': timeout; kernel 'declined': rejected: undefined-kernel (declined -> touch)"),
        ("a status this script does not know", [ordinary("a", "sleepy")], [], "error", "kernel 'a': sleepy"),
        ("subgroup: the memory check was declined", [subgroup("a", "not_drf", "unsupported", "drf")], [],
         "unsupported", "kernel 'a': not_drf (mem_drf: unsupported, subgroup_uniformity: drf)"),
        ("subgroup: the memory check timed out", [subgroup("a", "not_drf", "timeout", "drf")], [],
         "error", "kernel 'a': not_drf (mem_drf: timeout, subgroup_uniformity: drf)"),
        ("subgroup: vacuous", [subgroup("a", "vacuous", "drf", "drf")], [],
         "error", "kernel 'a': vacuous (mem_drf: drf, subgroup_uniformity: drf)"),
    ]
    failures = []
    for what, kernels, rejected, verdict, detail in cases:
        got = classify({"kernels": kernels, "rejected": rejected})[:2]
        if got != (verdict, detail):
            failures.append("%s\n      got  %r\n      want %r" % (what, got, (verdict, detail)))
    printed = 'name: k;\n; end of code\n{"kernels": [], "rejected": []}\n'     # what --show-map adds
    checks = [
        ("the report is the last line", last_json_line(printed), {"kernels": [], "rejected": []}),
        ("text is not a report", last_json_line("Kernel 'saxpy' is DRF!\n"), None),
        ("another JSON object is not a report", last_json_line('{"format": "faial-protocol"}\n'), None),
        ("no output", last_json_line(""), None),
        ("short: one line, no colours", short("\x1b[1ma\x1b[0m\n\n  b  \n"), "a | b"),
        ("short: cut", len(short("x" * 1000, 50)), 50),
        ("a flag that cannot be passed through", run(__file__, ["--stop-at=map"])[0]["detail"][:23],
         "the flag --stop-at cann"),
        ("a file that is not there", run(__file__ + ".none", [])[1], False),
    ]
    for what, got, want in checks:
        if got != want:
            failures.append("%s\n      got  %r\n      want %r" % (what, got, want))
    for failure in failures:
        sys.stdout.write("FAIL " + failure + "\n")
    total = len(cases) + len(checks)
    sys.stdout.write("oracle.py self-test: %d checks, %s\n"
                     % (total, "all passed" if not failures else "%d FAILED" % len(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
