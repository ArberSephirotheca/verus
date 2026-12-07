#!/usr/bin/env python3
"""Measure the port against the original faial-subgroup.

usage:
    conform.py record [ID ...]    run the reference on the CUDA twin of every case (or of the
                                  given ids) and write, next to each case FILE.rs:
                                      FILE.cu            the twin (gpu-kernel emit-cuda)
                                      FILE.expect.json   the reference's verdict and the events of
                                                         its protocol on a few concrete launches
                                  Needs the reference (gpu/tools/oracle.py) and its toolchain.
    conform.py verify-record [ID ...]
                                  run the reference again and compare with what is recorded,
                                  without writing anything. Exit status 0 iff nothing changed.
    conform.py check  [ID ...]    needs neither. For every case with a record:
                                      - the stored twin is what emit-cuda prints today;
                                      - the port's verdict agrees with the recorded one;
                                      - the port's protocol (gpu-kernel emit-protocol) gives the
                                        recorded events on every recorded launch.
                                  Exit status 0 iff every case agrees or its disagreement is listed
                                  in gpu/tests/kernels/DISAGREEMENTS.md, and every row of that
                                  file is about a case that disagrees today.
    conform.py --self-test        the rule that decides which case fails the check
    conform.py benchmark [--check]
                                  bring the two result columns and the count of
                                  gpu/tests/kernels/BENCHMARK.md up to date: *Port* is what Verus
                                  says about the row's case today, *Reference* the recorded class.
                                  The other columns are written by hand. With --check nothing is
                                  written; exit status 0 iff the file is up to date.
    options: --items FILE         default gpu/tests/kernels/items.txt

Directives in a case file (comments anywhere in FILE.rs):
    //@ oracle: FLAGS      flags for the reference (default: --all-dims --all-levels, i.e. every
                           launch shape, threads of one block and blocks of one grid)
    //@ events: --block-dim B [--grid-dim G] [--param NAME=VALUE ...]
                           a launch on which the two protocols are executed and compared; several
                           lines give several launches (default: three small launches with every
                           scalar parameter set to the same small value)

The reference is two tools of faial-subgroup, run on the same twin: faial-drf (memory; with
--subgroup-size also participation in warp collectives; through oracle.py) and faial-sync
(barrier divergence: does every thread of a block reach every block barrier).

Verdict classes.
  reference   drf          faial-drf proved data-race freedom (and, on its subgroup route,
                           complete participation), and faial-sync found no divergence
              racy         faial-drf found a data race
              nonuniform   memory is race free and participation fails: in faial-drf's
                           subgroup report, or because faial-sync found a divergence
              no-accesses  the kernel has no memory access; the tool has nothing to check
              unsupported  the tool declined the kernel
              error        anything else (time-out, vacuous precondition, front-end failure)
  port        drf          Verus verifies the kernel
              racy         some pair of accesses is reported as a data race
              nonuniform   a barrier or collective under a guard that is not uniform, or that
                           depends on a loaded value which could not be shown to be the same
                           for the group
              unsupported  the kernel syntax rejects a construct by name
              other        only obligations the reference does not have fail: bounds, the launch
                           contract at a host call, arithmetic overflow, a zero step

Agreement: equal classes; or `other` on our side (we check more); or `no-accesses` on the
reference's side (it checked nothing). `unsupported` on our side is reported as such: it is
allowed for a construct that the kernel syntax rejects by name (`gpu/x capabilities`).
Anything else is a disagreement; a disagreement that DISAGREEMENTS.md lists is reported as
LISTED and does not fail the check. A row for a case on which the two agree is reported as
RESOLVED and fails it, as does a row whose id is not a case: the list says what differs today.
"""
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check  # noqa: E402
import events  # noqa: E402
import harness  # noqa: E402
import oracle  # noqa: E402

REPO = harness.REPO
KERNELS = os.path.join(REPO, "gpu", "tests", "kernels")
GPU_KERNEL = os.environ.get("GPU_KERNEL", os.path.join(REPO, "source", "target-verus", "release", "gpu-kernel"))
ORACLE = os.path.join(HERE, "oracle.py")
DEFAULT_FLAGS = ["--all-dims", "--all-levels"]
DIRECTIVE = re.compile(r"//@\s*(oracle|events)\s*:\s*(.*)$")


def items(path):
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3 and not parts[0].startswith("#"):
                out.append(tuple(parts))
    return out


def directives(case):
    flags, launches = None, []
    with open(case) as f:
        for line in f:
            m = DIRECTIVE.search(line)
            if not m:
                continue
            if m.group(1) == "oracle":
                flags = m.group(2).split()
            else:
                launches.append(parse_launch(m.group(2).split()))
    return flags, launches


def parse_launch(words):
    launch = {"block_dim": None, "grid_dim": 1, "params": {}}
    i = 0
    while i < len(words):
        w = words[i]
        if w in ("--block-dim", "--grid-dim"):
            launch[w[2:].replace("-", "_")] = int(words[i + 1])
            i += 2
        elif w == "--param":
            name, value = words[i + 1].split("=")
            launch["params"][name] = int(value)
            i += 2
        else:
            raise SystemExit("bad `//@ events:` directive: %s" % " ".join(words))
    if launch["block_dim"] is None:
        raise SystemExit("`//@ events:` needs --block-dim")
    return launch


def fixed_dim(flags, name):
    """The value of --block-dim / --grid-dim among the reference's flags, if it is fixed."""
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            return int(flags[i + 1])
        if f.startswith(name + "="):
            return int(f.split("=", 1)[1])
    return None


def default_launches(port_doc, faial_doc, flags):
    """Three small launches; a dimension the reference's flags fix is kept as fixed."""
    names = []
    for k in (port_doc or {}).get("kernels", []):
        names += [p["name"] for p in k.get("params", [])]
    # a kernel the port rejects has no port protocol: take the names from the reference's
    for k in (faial_doc or {}).get("kernels", []):
        for g in k.get("globals", []):
            var = g.get("var", {})
            name = var.get("name", "")
            # (`_1` .. `_9` are placeholders of the reference's front end, not parameters)
            if var.get("var_kind") == "kernel-parameter" and name not in names and not re.match(r"^_\d+$", name):
                names.append(name)
    bd, gd = fixed_dim(flags, "--block-dim"), fixed_dim(flags, "--grid-dim")
    shapes = [(4, 2, 5), (3, 1, 2), (34, 1, 3)]
    out = []
    for b, g, v in shapes:
        launch = {"block_dim": bd or b, "grid_dim": gd or (1 if bd else g), "params": {n: v for n in names}}
        if launch not in out:
            out.append(launch)
    return out


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


def twin_of(case):
    p = run([GPU_KERNEL, "emit-cuda", case])
    return (p.stdout, None) if p.returncode == 0 else (None, first_line(p.stderr))


def port_protocol(case):
    p = run([GPU_KERNEL, "emit-protocol", case])
    if p.returncode != 0:
        return None, first_line(p.stderr)
    return json.loads(p.stdout), None


def first_line(text):
    lines = [l for l in text.strip().split("\n") if l.strip()]
    # drop the "FILE:LINE:COL: error: " prefix
    return re.sub(r"^\S+:\d+:\d+: error: ", "", lines[0]) if lines else ""


def reference_class(verdict):
    """The reference's verdict in the classes of this tool (see the top of the file)."""
    v = verdict.get("verdict")
    if v in ("drf", "racy", "unsupported"):
        return v
    statuses = [k.get("status", "") for k in verdict.get("kernels", [])]
    if statuses and all(s == "zero-accesses" for s in statuses):
        return "no-accesses"
    if statuses and all("subgroup_uniformity: undefined_behavior" in s and "mem_drf: drf" in s for s in statuses):
        return "nonuniform"
    return "error"


def sync_verdict(cu, flags):
    """faial-sync on the twin: "attended" (every thread reaches every block barrier),
    "divergent", or "error: ..."."""
    root = oracle.reference_root()
    exe = os.path.join(root, "_build", "default", "barrier_div", "bin", "check.exe")
    env, problem = oracle.environment()
    if problem or not os.path.isfile(exe):
        return "error: " + (problem or "no faial-sync binary at " + exe)
    # the launch shape of the memory run, as far as this tool has the flag
    shape = [f for f in flags if f == "--all-dims" or f.startswith("--block-dim") or f.startswith("--grid-dim")]
    try:
        p = run([exe] + shape + [cu], env=env, timeout=600)
    except subprocess.TimeoutExpired:
        return "error: time limit"
    return {0: "attended", 1: "divergent"}.get(p.returncode, "error: exit %d" % p.returncode)


def with_sync(memory, sync):
    """The reference's class from its two tools."""
    if memory in ("drf", "no-accesses") and sync == "divergent":
        return "nonuniform"
    if memory == "drf" and sync != "attended":
        return "error"
    return memory


def port_class(case):
    """What the port (Verus with the kernel syntax) says about the case."""
    src = check.Sources(case)
    ok, _summary, found, _vir, _raw, rc = check.run_verus(case, src)
    if ok:
        return "drf", []
    tags = [f[3] for f in found]
    if not tags:
        return "other", ["verus failed without a diagnostic (exit %d)" % rc]
    if any("data race" in t for t in tags):
        return "racy", tags
    if any("must take it the same way" in t or "must run it the same number of times" in t
           or "must get the same value" in t for t in tags):
        return "nonuniform", tags
    if any("not supported in a kernel yet" in t for t in tags):
        return "unsupported", tags
    return "other", tags


def agree(ref, port):
    return ref == port or port in ("other", "unsupported") or ref == "no-accesses"


def event_list(fn, doc, launch):
    try:
        cfg = events.Config(launch["block_dim"], launch["grid_dim"], dict(launch["params"]))
        return sorted([list(e) for e in fn(doc, cfg)], key=lambda e: [str(x) for x in e]), None
    except events.EventsError as e:
        return None, str(e)


def put(path, text, dry, changed, ident):
    """Write `text` to `path`, or (dry) note whether it differs from what is there."""
    old = open(path).read() if os.path.exists(path) else None
    if dry:
        if old != text:
            changed.append("%s: %s differs from the record" % (ident, os.path.relpath(path, KERNELS)))
    else:
        with open(path, "w") as f:
            f.write(text)


def record_one(ident, rel, dry):
    """One case: (what differs from the record, the line to print)."""
    changed = []
    case = os.path.join(KERNELS, rel)
    base = case[:-3]
    twin, why = twin_of(case)
    out = {"case": rel}
    if twin is None:
        out["twin"] = None
        out["no_twin"] = why
        if os.path.exists(base + ".cu"):
            if dry:
                changed.append("%s: the case has no twin any more" % ident)
            else:
                os.remove(base + ".cu")
        put(base + ".expect.json", json.dumps(out, indent=1) + "\n", dry, changed, ident)
        return changed, "%-6s no twin: %s" % (ident, why)
    put(base + ".cu", twin, dry, changed, ident)
    flags, launches = directives(case)
    flags = flags or DEFAULT_FLAGS
    with tempfile.TemporaryDirectory() as tmp:
        proto = os.path.join(tmp, "protocol.json")
        p = run([sys.executable, ORACLE, base + ".cu", "--export-protocol", proto, "--"] + flags)
        if p.returncode != 0:
            raise SystemExit("oracle.py failed on %s: %s" % (rel, p.stderr.strip()))
        verdict = json.loads(p.stdout)
        faial_doc = None
        if os.path.exists(proto):
            with open(proto) as f:
                faial_doc = json.load(f)
    port_doc, _ = port_protocol(case)
    if not launches:
        launches = default_launches(port_doc, faial_doc, flags)
    sync = sync_verdict(base + ".cu", flags)
    out["reference"] = {
        "commit": verdict.get("commit"),
        "flags": flags,
        "class": with_sync(reference_class(verdict), sync),
        "kernels": [{"name": k.get("name"), "status": k.get("status")} for k in verdict.get("kernels", [])],
        "barrier_divergence": sync,
    }
    out["launches"] = []
    for launch in launches:
        entry = {"launch": launch}
        if faial_doc is None:
            entry["error"] = "the reference wrote no protocol"
        else:
            evs, err = event_list(events.faial_events, faial_doc, launch)
            if err:
                entry["error"] = err
            else:
                entry["events"] = evs
        out["launches"].append(entry)
    put(base + ".expect.json", json.dumps(out, indent=1) + "\n", dry, changed, ident)
    n = sum(len(l.get("events", [])) for l in out["launches"])
    return changed, "%-6s reference: %-12s %d launches, %d events  [%s]" % (
        ident, out["reference"]["class"], len(launches), n, " ".join(flags))


def jobs():
    return int(os.environ.get("GPU_JOBS") or max(1, (os.cpu_count() or 1) * 2 // 3))


def record(case_items, dry=False):
    """The reference on every case, several at a time ($GPU_JOBS), printed in order."""
    changed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs()) as pool:
        futures = [pool.submit(record_one, ident, rel, dry) for ident, _expect, rel in case_items]
        for fut in futures:
            diff, line = fut.result()
            print(line, flush=True)
            changed += diff
    for c in changed:
        print("CHANGED " + c)
    return changed


def listed_disagreements():
    path = os.path.join(KERNELS, "DISAGREEMENTS.md")
    ids = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                m = re.match(r"\|\s*(K[A-Z]+\d+)\s*\|", line)
                if m:
                    ids.add(m.group(1))
    return ids


def classify(record_problems, disagreements, is_listed, cls, ref):
    """(status, 1 if the case fails the check). A row of DISAGREEMENTS.md is owed exactly when
    the port and the reference disagree: a disagreement without a row fails, and so does a row
    without a disagreement. A record that is out of date fails whether or not there is a row."""
    if record_problems:
        return "DISAGREE", 1
    if disagreements:
        return ("LISTED", 0) if is_listed else ("DISAGREE", 1)
    if is_listed:
        return "RESOLVED", 1
    if cls == "unsupported" and ref != "unsupported":
        return "unsupported", 0
    return "agree", 0


def self_test():
    twin, verdict = ["the stored twin is not what emit-cuda prints"], ["verdict: reference=drf port=racy"]
    table = [
        # record problems, disagreements, listed, port class, reference class -> status, fails
        (([], [], False, "drf", "drf"), ("agree", 0)),
        (([], verdict, False, "racy", "drf"), ("DISAGREE", 1)),
        (([], verdict, True, "racy", "drf"), ("LISTED", 0)),
        (([], [], True, "drf", "drf"), ("RESOLVED", 1)),            # the row outlived the disagreement
        (([], [], True, "unsupported", "drf"), ("RESOLVED", 1)),    # no verdict of the port: nothing to list
        (([], [], False, "unsupported", "drf"), ("unsupported", 0)),
        (([], [], False, "unsupported", "unsupported"), ("agree", 0)),
        ((twin, [], False, "drf", "drf"), ("DISAGREE", 1)),
        ((twin, verdict, True, "racy", "drf"), ("DISAGREE", 1)),    # a row does not excuse a stale twin
    ]
    for args, want in table:
        got = classify(*args)
        assert got == want, (args, got, want)
    assert rows_without_case({"KG2", "KX9"}, ["KG2", "KF2"]) == ["KX9"]
    print("conform.py self-test ok (%d situations)" % len(table))
    return 0


def rows_without_case(listed, idents):
    """Ids with a row in DISAGREEMENTS.md that are not among the cases."""
    return sorted(listed - set(idents))


def check_one(ident, rel, listed):
    """One case against its record: (status or None, 1 if it counts as bad, the line to print)."""
    case = os.path.join(KERNELS, rel)
    base = case[:-3]
    notes, problems, record_problems = [], [], []
    if not os.path.exists(base + ".expect.json"):
        return None, 1, "%-6s NO RECORD   run `conform.py record %s`" % (ident, ident)
    with open(base + ".expect.json") as f:
        rec = json.load(f)
    twin, why = twin_of(case)
    if rec.get("twin", "") is None:
        # no twin when recorded: nothing of the reference to compare with
        if twin is not None:
            problems.append("the case has a twin now; record it")
        cls, _ = port_class(case)
        status = "STALE" if problems else "no-twin"
        return status, (1 if problems else 0), "%-6s %-10s port=%-11s (%s)" % (ident, status, cls, rec.get("no_twin", "")[:90])
    stored = open(base + ".cu").read() if os.path.exists(base + ".cu") else None
    if twin != stored:
        record_problems.append("the stored twin is not what emit-cuda prints (%s)" % (why or "they differ"))
    ref = rec["reference"]["class"]
    cls, tags = port_class(case)
    if not agree(ref, cls):
        problems.append("verdict: reference=%s port=%s" % (ref, cls))
    elif cls == "other":
        what = sorted(set(t[4:60] if t.startswith("msg:") else t.split(":")[0] for t in tags))
        notes.append("beyond the reference: " + "; ".join(what)[:90])
    port_doc, perr = port_protocol(case)
    compared = equal = total = 0
    for entry in rec.get("launches", []):
        if "events" not in entry:
            notes.append("reference events: " + entry.get("error", "?")[:60])
            continue
        if port_doc is None:
            continue
        ours, err = event_list(events.port_events, port_doc, entry["launch"])
        if err:
            problems.append("port events: " + err[:80])
            continue
        compared += 1
        total += len(entry["events"])
        if ours == entry["events"]:
            equal += 1
        else:
            theirs = set(map(tuple, entry["events"]))
            mine = set(map(tuple, ours))
            problems.append("events differ on block_dim=%d grid_dim=%d: %d only in the reference, %d only in the port; e.g. %s" % (
                entry["launch"]["block_dim"], entry["launch"]["grid_dim"], len(theirs - mine), len(mine - theirs),
                sorted(theirs ^ mine, key=str)[:2]))
    if port_doc is None:
        notes.append("no port protocol (%s)" % (perr or "")[:50])
    status, bad = classify(record_problems, problems, ident in listed, cls, ref)
    if status == "RESOLVED":
        notes.insert(0, "DISAGREEMENTS.md has a row for this case, and the two agree on it: remove the row")
    return status, bad, "%-6s %-10s reference=%-11s port=%-11s events: %d/%d launches equal, %d events  %s" % (
        ident, status, ref, cls, equal, compared, total, " | ".join(record_problems + problems + notes))


def check_cases(case_items, every_case=False):
    """Every case against its record, several at a time ($GPU_JOBS), printed in order. With
    `every_case` (no ids were selected) a row of DISAGREEMENTS.md without a case fails too."""
    listed = listed_disagreements()
    bad = 0
    counts = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs()) as pool:
        futures = [pool.submit(check_one, ident, rel, listed) for ident, _expect, rel in case_items]
        for fut in futures:
            status, is_bad, line = fut.result()
            print(line, flush=True)
            bad += is_bad
            if status is not None:
                counts[status] = counts.get(status, 0) + 1
    if every_case:
        for ident in rows_without_case(listed, [it[0] for it in case_items]):
            print("%-6s NO CASE    DISAGREEMENTS.md has a row for it, and items.txt has no such case" % ident)
            bad += 1
    print("---- %d cases: %s" % (len(case_items), ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items()))))
    return 1 if bad else 0


def benchmark(check_only):
    """The Port and Reference columns of BENCHMARK.md, and its count, from today's results."""
    path = os.path.join(KERNELS, "BENCHMARK.md")
    lines = open(path).read().split("\n")
    with_case = same = rows = 0
    out = []

    def case_of(line):
        # a row of the table: | Item | Kernel | Case | Port | Reference | note |
        cells = line.split("|")
        row = len(cells) == 8 and cells[1].strip() not in ("Item", "---") and line.startswith("| ")
        m = re.search(r"`([a-z_0-9]+/[a-z_0-9]+\.rs)`", cells[3]) if row else None
        return cells, row, (os.path.join(KERNELS, m.group(1)) if m else None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs()) as pool:
        classes = {c: pool.submit(port_class, c) for c in {case_of(l)[2] for l in lines} if c}
    for line in lines:
        cells, row, case = case_of(line)
        rows += 1 if row else 0
        if case:
            with open(case[:-3] + ".expect.json") as f:
                ref = json.load(f)["reference"]["class"]
            cls, _ = classes[case].result()
            with_case += 1
            same += 1 if agree(ref, cls) else 0
            cells[4], cells[5] = " %s " % cls, " %s " % ref
            line = "|".join(cells)
        elif re.match(r"\d+ of the \d+ items have a case in the kernel syntax", line):
            line = ("%d of the %d items have a case in the kernel syntax; on %d of them the port and "
                    "the reference are in the same class." % (with_case, rows, same))
        out.append(line)
    text = "\n".join(out)
    if text == "\n".join(lines):
        print("BENCHMARK.md is up to date: %d of %d items with a case, %d in the same class" % (with_case, rows, same))
        return 0
    if check_only:
        print("BENCHMARK.md is out of date: run `conform.py benchmark`")
        return 1
    with open(path, "w") as f:
        f.write(text)
    print("BENCHMARK.md updated: %d of %d items with a case, %d in the same class" % (with_case, rows, same))
    return 0


def main():
    args = sys.argv[1:]
    items_path = os.path.join(KERNELS, "items.txt")
    if "--items" in args:
        i = args.index("--items")
        items_path = args[i + 1]
        del args[i:i + 2]
    if args and args[0] == "--self-test":
        return self_test()
    if args and args[0] == "benchmark":
        return benchmark("--check" in args[1:])
    if not args or args[0] not in ("record", "verify-record", "check"):
        sys.stderr.write(__doc__)
        return 2
    wanted = set(args[1:])
    cases = [it for it in items(items_path) if not wanted or it[0] in wanted]
    if args[0] == "record":
        record(cases)
        return 0
    if args[0] == "verify-record":
        return 1 if record(cases, dry=True) else 0
    return check_cases(cases, every_case=not wanted)


if __name__ == "__main__":
    sys.exit(main())
