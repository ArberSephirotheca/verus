#!/usr/bin/env python3
"""A budget on how often the solver instantiates a quantifier.

An expansion can hold a quantifier that the solver instantiates without end: a clause is asked
about a term, its answer names a new term, and that term asks again (a matching loop). Such a
kernel still verifies, or fails only under some seeds of the solver, so no other step sees it;
it was found by profiling by hand, afterwards. This tool profiles every case of
gpu/tests/kernels and compares the counts with a budget.

For each case of items.txt it takes the expansion (`gpu-kernel expand FILE`), verifies it as
the kernel module of the crate root that harness.py makes, with Verus's profiler on for every
function (`--profile-all -V spinoff-all`: every query of a function is put to a solver of its
own, and Verus reports how often that solver instantiated each quantifier), and reads the
report:

  per query        the instantiations of all quantifiers together (a function is one query,
                   and one more for each loop and each assertion with a prover of its own)
  per quantifier   the instantiations of each of the ten costliest quantifiers of the query
                   (Verus lists ten), with the place and the text of the quantifier. What the
                   quantifiers it does not list had together is the rest of the query's total;
                   the rest is held to the limit of one quantifier, so that none hides there.

A quantifier is one of the expansion, of the model (gpu/lib/gpu.rs) or of vstd. The limits are
the same for the three: a loop that an expansion starts can run through a quantifier of the
model. The lines of an expansion are those of `gpu-kernel expand FILE`. Verus counts the
quantifiers that are written (`forall`, `exists`, a lemma that is `broadcast`); what the solver
does with the definition of a function is not in its report.

The two limits depend on the kind of the function, because the counts do (`measure` prints
them by kind):

  author      a function outside the kernel's type: the host code and the author's lemmas
  generated   a function of the kernel's type that is not its body: `launch`, the lemmas
  body        the body of the kernel and the pieces it is verified in

This run decides nothing about a kernel; `gpu/x step kernels` does. It leaves out
`--no-cheating`: Verus profiles every function only of one module (`--verify-only-module`),
and refuses that flag together with `--no-cheating`. A case that the kernel syntax refuses, or
that Verus rejects before it asks the solver, has nothing to profile (`measure` lists them). A
query in which Verus reports an error is measured, and not held to the budget: there the
solver was looking for a proof that does not exist. A case that is expected to verify has to
be profiled, and without an error: `check` fails otherwise, so that a run that measured
nothing does not pass.

usage: quant.py check [-j N] [--only ID ...]     exit 0 iff no query and no quantifier is over the budget
       quant.py measure [-j N] [--only ID ...] [--json FILE]
                                                 the counts of every case, and how they are distributed
       quant.py --self-test                      the reader of the report on a recorded one; and a matching
                                                 loop put back into an expansion must be over the budget
options: --budget author=Q/N,generated=Q/N,body=Q/N
                                                 a budget to try in place of `BUDGET` below: for each kind the
                                                 limit of a query, then that of one quantifier
env: VERUS, GPU_KERNEL, GPU_JOBS (cases at a time)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402
import run_items  # noqa: E402

REPO = harness.REPO
KERNELS = os.path.join(REPO, "gpu", "tests", "kernels")
GPU_KERNEL = os.environ.get("GPU_KERNEL", os.path.join(REPO, "source", "target-verus", "release", "gpu-kernel"))

# The budget, for each kind of function: the most instantiations of all quantifiers of one
# query together, and of one quantifier in one query. The maintainer's, from a measurement of
# every case under three seeds of the solver: about one and a half times the largest counts
# (419 and 168; 1073 and 384, 530 not listed; 23405 and 13449). With the matching loop of the
# self-test put back, the hosts that showed it had 696 to 1557, and 316 to 686 of one
# quantifier. A change of these numbers is the maintainer's too.
KINDS = ("author", "generated", "body")
BUDGET = {"author": (600, 250), "generated": (1600, 800), "body": (35000, 20000)}

EXPANSION = "expansion.rs"
# (rustc prints a note once that it has printed before, word for word: the total of a query
# that equals the total of an earlier one would be missing from the report)
PROFILE_FLAGS = [f for f in harness.BASE_FLAGS if f != "--no-cheating"] + [
    "--profile-all", "-V", "spinoff-all", "--verify-only-module", "kernel", "--error-format=json",
    "-Zdeduplicate-diagnostics=no"]

NUM = r"([0-9][0-9,]*)"
STATS = re.compile(r"^profile statistics for (.+)$")
TOTAL = re.compile(r"^Observed " + NUM + r" total instantiations of user-level quantifiers")
QUANT = re.compile(r"^Cost \* Instantiations: " + NUM + r" \(Instantiated " + NUM + r" times - [0-9]+% of the total, cost "
                   + NUM + r"\) top ([0-9]+) of ([0-9]+) user-level quantifiers")
QUANT_LABEL = "triggers selected for this quantifier"
FN = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z_0-9]*)")
PIECE = re.compile(r"^(body|body_until_[0-9]+|stretch_[0-9]+|copy16__)$")


def kind_of(function):
    """The kind of a function of an expansion (see above); a name not known as a piece of the
    body is held to the smaller budget of a generated function."""
    if "::" not in function:
        return "author"
    return "body" if PIECE.match(function.split("::")[-1]) else "generated"


def number(s):
    return int(s.replace(",", ""))


def origin_of(file_name):
    """Whose quantifier a span is of, and the name of its file for a reader."""
    parts = file_name.replace("\\", "/").split("/")
    if parts[-1] == EXPANSION:
        return "expansion", "expansion"
    if os.path.abspath(file_name) == harness.GPU:
        return "model", "gpu/lib/gpu.rs"
    if "vstd" in parts:
        return "vstd", "/".join(parts[parts.index("vstd"):])
    return "other", parts[-1]


def text_of(span):
    """The text that a span of a diagnostic covers, on one line."""
    parts = []
    for t in span.get("text", []):
        parts.append(t["text"][max(0, t["highlight_start"] - 1):max(0, t["highlight_end"] - 1)])
    if not parts:
        # Verus has the place of a quantifier of vstd, not its text: the line, from this tree
        path = os.path.join(REPO, "source", span["file_name"])
        if os.path.isfile(path):
            with open(path) as f:
                lines = f.read().split("\n")
            parts = lines[span["line_start"] - 1:span["line_start"]]
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def short_fn(path):
    return path.replace(harness.CRATE + "::kernel::", "").replace(harness.CRATE + "::gpu::", "")


def enclosing_fn(lines, line):
    """The name of the function that line `line` (from 1) of the expansion is in."""
    for i in range(min(line, len(lines)) - 1, -1, -1):
        m = FN.search(lines[i])
        if m:
            return m.group(1)
    return None


def read_report(text, lines):
    """What Verus printed -> (queries, errors).

    A query is {"function", "total", "quantifiers", "listed": [{"count", "cost", "origin", "file",
    "line", "text"}], "failed"}; an error is (message, name of the function it is in or None).
    """
    queries, errors = [], []
    for l in text.split("\n"):
        l = l.strip()
        if not l.startswith("{"):
            continue
        try:
            d = json.loads(l)
        except ValueError:
            continue
        msg = d.get("message", "")
        if d.get("level") == "error":
            if msg.startswith("aborting due to"):
                continue
            prim = next((s for s in d.get("spans", []) if s.get("is_primary")), None)
            where = None
            if prim is not None and origin_of(prim["file_name"])[0] == "expansion":
                where = enclosing_fn(lines, prim["line_start"])
            errors.append((msg, where))
            continue
        m = STATS.match(msg)
        if m:
            queries.append({"function": short_fn(m.group(1)), "total": None, "quantifiers": 0, "listed": []})
            continue
        m = TOTAL.match(msg)
        if m:
            queries[-1]["total"] = number(m.group(1))
            continue
        m = QUANT.match(msg)
        if m:
            span = next((s for s in d.get("spans", []) if s.get("label") == QUANT_LABEL), None)
            q = {"count": number(m.group(2)), "cost": number(m.group(3)), "origin": "other", "file": "?", "line": 0,
                 "text": ""}
            if span is not None:
                origin, file = origin_of(span["file_name"])
                q.update(origin=origin, file=file, line=span["line_start"], text=text_of(span))
                if origin == "expansion" and len(q["text"]) < 20:
                    # (of an `assert forall` Verus gives the place of its first word)
                    rest = [l for l in lines[span["line_start"] - 1:span["line_start"] + 5]]
                    if rest:
                        rest[0] = rest[0][span.get("column_start", 1) - 1:]
                    q["text"] = re.sub(r"\s+", " ", " ".join(rest)).strip()[:200]
            queries[-1]["quantifiers"] = int(m.group(5))
            queries[-1]["listed"].append(q)
    failed = set(w for _, w in errors if w)
    for q in queries:
        if q["total"] is None:
            raise ValueError("a profile of %s without its total" % q["function"])
        q["failed"] = q["function"].split("::")[-1] in failed
    return queries, errors


def rest_of(query):
    """The instantiations of the quantifiers of a query that Verus did not list, together."""
    return query["total"] - sum(q["count"] for q in query["listed"])


def profile(expansion, work):
    """Profile the text of an expansion in the directory `work` -> (queries, errors, raw output)."""
    path = os.path.join(work, EXPANSION)
    with open(path, "w") as f:
        f.write(expansion)
    root = harness.make_root(path, work)
    p = subprocess.run([harness.VERUS] + PROFILE_FLAGS + [root], cwd=work, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    text = p.stdout + "\n" + p.stderr
    queries, errors = read_report(text, expansion.split("\n"))
    return queries, errors, text


def expand(file):
    p = subprocess.run([GPU_KERNEL, "expand", os.path.join(KERNELS, file)], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    return p.stdout if p.returncode == 0 and p.stdout.strip() else None


def measure_case(item, base):
    _, ident, expected, file = item
    out = {"id": ident, "expected": expected, "file": file, "queries": [], "errors": 0, "status": "profiled"}
    start = time.time()
    text = expand(file)
    if text is None:
        out["status"] = "no expansion"
    else:
        work = os.path.join(base, ident)
        os.mkdir(work)
        try:
            queries, errors, _ = profile(text, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        out["queries"], out["errors"] = queries, len(errors)
        if not queries:
            out["status"] = "not profiled: " + (errors[0][0][:90] if errors else "Verus asked the solver nothing")
    out["seconds"] = round(time.time() - start, 1)
    return out


def measure(only, jobs):
    items = [i for i in run_items.read_items(os.path.join(KERNELS, "items.txt")) if i[0] == "item"]
    if only:
        unknown = set(only) - set(i[1] for i in items)
        if unknown:
            raise SystemExit("no such case: " + " ".join(sorted(unknown)))
        items = [i for i in items if i[1] in only]
    base = harness.tmp_dir("quant-")
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(lambda i: measure_case(i, base), items))
    finally:
        shutil.rmtree(base, ignore_errors=True)
        try:
            os.rmdir(os.path.join(HERE, ".tmp"))
        except OSError:
            pass


# ---- the budget ----------------------------------------------------------------------------

def where_of(q):
    place = "expansion line %d" % q["line"] if q["origin"] == "expansion" else "%s:%d" % (q["file"], q["line"])
    return "%s: %s" % (place, q["text"][:150] + ("..." if len(q["text"]) > 150 else ""))


def over_budget(queries, budget):
    """The findings of one case: (function, what is over, count, limit), queries with an error left out."""
    found = []
    for query in queries:
        if query["failed"]:
            continue
        fn = query["function"]
        per_query, per_quantifier = budget[kind_of(fn)]
        if query["total"] > per_query:
            found.append((fn, "all quantifiers of the query together", query["total"], per_query))
        for q in query["listed"]:
            if q["count"] > per_quantifier:
                found.append((fn, where_of(q), q["count"], per_quantifier))
        if rest_of(query) > per_quantifier:
            found.append((fn, "the %d quantifiers that the profile does not list, together"
                          % (query["quantifiers"] - len(query["listed"])), rest_of(query), per_quantifier))
    return found


def print_findings(case, found):
    for fn, what, count, limit in found:
        print("OVER  %s %s  fn %s  %d instantiations (limit %d for %s)" % (
            case["id"], case["file"], fn, count, limit, kind_of(fn)))
        print("      %s" % what)


def budget_text(budget):
    return "budget, per query/per quantifier: " + ", ".join("%s %d/%d" % ((k,) + tuple(budget[k])) for k in KINDS)


def parse_budget(text):
    budget = {}
    for part in text.split(","):
        m = re.match(r"^(%s)=([0-9]+)/([0-9]+)$" % "|".join(KINDS), part.strip())
        if not m:
            raise SystemExit("--budget: not `KIND=PER_QUERY/PER_QUANTIFIER`: " + part)
        budget[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    if set(budget) != set(KINDS):
        raise SystemExit("--budget: one entry for each of " + ", ".join(KINDS))
    return budget


def not_measured(case):
    """Why a case that is expected to verify was not measured as one that does, or None."""
    if case["expected"] != "verifies":
        return None
    if case["status"] != "profiled":
        return case["status"]
    return "Verus reports %d errors in the run with the profiler" % case["errors"] if case["errors"] else None


def check(cases, budget):
    bad, unmeasured = 0, 0
    for case in cases:
        found = over_budget(case["queries"], budget)
        print_findings(case, found)
        bad += len(found)
        why = not_measured(case)
        if why:
            print("NOT MEASURED  %s %s  %s" % (case["id"], case["file"], why))
            unmeasured += 1
    profiled = [c for c in cases if c["status"] == "profiled"]
    print("---- %d cases, %d profiled (%d queries), %d over the budget, %d not measured; %s" % (
        len(cases), len(profiled), sum(len(c["queries"]) for c in profiled), bad, unmeasured, budget_text(budget)))
    return 1 if bad or unmeasured else 0


# ---- the distribution ----------------------------------------------------------------------

def quantile(values, p):
    return values[min(len(values) - 1, int(p * len(values)))] if values else 0


def row(name, values):
    values = sorted(values)
    cells = [quantile(values, p) for p in (0.5, 0.9, 0.99)] + [values[-1] if values else 0]
    return "  %-38s n=%-6d median %-5d 90%% %-6d 99%% %-6d max %d" % ((name, len(values)) + tuple(cells))


def distribution(cases, top=6):
    """The counts of the queries without an error, by kind of function, as lines of text."""
    out = []
    every = [(c, q) for c in cases for q in c["queries"]]
    for kind in KINDS:
        queries = [(c, q) for c, q in every if kind_of(q["function"]) == kind and not q["failed"]]
        out.append("%s:" % kind)
        out.append(row("a query, all quantifiers together", [q["total"] for _, q in queries]))
        for origin in ("expansion", "model", "vstd", "other"):
            counts = [x["count"] for _, q in queries for x in q["listed"] if x["origin"] == origin]
            if counts:
                whose = {"expansion": "the expansion", "model": "the model", "vstd": "vstd", "other": "another file"}
                out.append(row("one quantifier of " + whose[origin], counts))
        out.append(row("the quantifiers not listed, together", [rest_of(q) for _, q in queries]))
        out.append("  the largest queries:")
        for c, q in sorted(queries, key=lambda cq: -cq[1]["total"])[:top]:
            out.append("  %8d  %-6s %-40s fn %s" % (q["total"], c["id"], c["file"], q["function"]))
        out.append("  the most instantiated quantifiers:")
        each = [(x["count"], c, q, x) for c, q in queries for x in q["listed"]]
        for count, c, q, x in sorted(each, key=lambda e: -e[0])[:top]:
            out.append("  %8d  %-6s fn %-22s %s" % (count, c["id"], q["function"], where_of(x)[:120]))
    failed = [q["total"] for _, q in every if q["failed"]]
    out.append("queries with an error (measured, held to no budget):")
    out.append(row("a query, all quantifiers together", failed))
    for status in sorted(set(c["status"] for c in cases) - {"profiled"}):
        out.append("%s: %s" % (status, " ".join(c["id"] for c in cases if c["status"] == status)))
    return out


# ---- self-test -----------------------------------------------------------------------------

# Three lines of a report as Verus prints it (shortened), and what is read from them.
SAMPLE = "\n".join(json.dumps(d) for d in [
    {"level": "note", "message": "profile statistics for kcrate::kernel::saxpy::launch", "spans": []},
    {"level": "note", "message": "Observed 1,063 total instantiations of user-level quantifiers", "spans": []},
    {"level": "note", "message": "Cost * Instantiations: 9542 (Instantiated 1,026 times - 96% of the total, cost 367) "
                                 "top 1 of 16 user-level quantifiers.\n",
     "spans": [{"file_name": "/w/expansion.rs", "line_start": 2, "is_primary": False, "label": QUANT_LABEL,
                "text": [{"text": "    forall|i: int| #[trigger] f(i) > 0", "highlight_start": 5, "highlight_end": 39}]},
               {"file_name": "/w/expansion.rs", "line_start": 2, "is_primary": True, "label": None, "text": []}]},
    {"level": "note", "message": "profile statistics for kcrate::kernel::host", "spans": []},
    {"level": "note", "message": "Observed 7 total instantiations of user-level quantifiers", "spans": []},
    {"level": "note", "message": "Cost * Instantiations: 25 (Instantiated 5 times - 71% of the total, cost 5) "
                                 "top 1 of 2 user-level quantifiers.\n",
     "spans": [{"file_name": "/w/expansion.rs", "line_start": 5, "column_start": 5, "is_primary": False,
                "label": QUANT_LABEL, "text": [{"text": "    assert forall|i: int| g(i) by {", "highlight_start": 5,
                                                "highlight_end": 11}]}]},
    {"level": "error", "message": "assertion failed",
     "spans": [{"file_name": "/w/expansion.rs", "line_start": 4, "is_primary": True, "label": None, "text": []}]},
])
SAMPLE_LINES = ["impl saxpy {", "    fn launch() {", "}", "fn host() { assert(false);",
                "    assert forall|i: int| g(i) by {", "    }", "}"]

# The matching loop that the launch contract once had (see `emit.rs`, where `BUF_other__` is
# made): its last clause named its threads by the name of the cells, `BUF_cell`. Put back into
# the expansion of this case, whose host showed it.
LOOP_CASE = "tensor/chained.rs"
LOOP_OLD = re.compile(r"\bSelf\s*::\s*([A-Za-z_0-9]+?)_other__\s*\(")
LOOP_NEW = r"Self::\1_cell("


def self_test(budget):
    queries, errors = read_report(SAMPLE, SAMPLE_LINES)
    assert errors == [("assertion failed", "host")], errors
    assert [(q["function"], q["total"], q["failed"]) for q in queries] == [
        ("saxpy::launch", 1063, False), ("host", 7, True)], queries
    assert queries[0]["listed"] == [
        {"count": 1026, "cost": 367, "origin": "expansion", "file": "expansion", "line": 2,
         "text": "forall|i: int| #[trigger] f(i) > 0"}]
    assert queries[1]["listed"][0]["text"] == "assert forall|i: int| g(i) by { } }" and rest_of(queries[1]) == 2
    assert rest_of(queries[0]) == 37 and queries[0]["quantifiers"] == 16
    assert [kind_of(f) for f in ("host", "saxpy::launch", "saxpy::race_free", "saxpy::body", "saxpy::stretch_12",
                                 "saxpy::body_until_0", "saxpy::copy16__", "saxpy::body_holds")] == [
        "author", "generated", "generated", "body", "body", "body", "body", "generated"]
    none = {"author": (0, 0), "body": (0, 0)}
    found = over_budget(queries, dict(none, generated=(1050, 1000)))
    assert [(f[0], f[2], f[3]) for f in found] == [("saxpy::launch", 1063, 1050), ("saxpy::launch", 1026, 1000)], found
    # what is not listed is held to the limit of one quantifier
    assert [f[2] for f in over_budget(queries, dict(none, generated=(1063, 30)))] == [1026, 37]
    # a query with an error is held to nothing (`host`, under a budget of none at all for it)
    assert over_budget(queries, dict(none, generated=(1063, 1026))) == []
    assert parse_budget("author=3/2, generated=5/4,body=7/6") == {"author": (3, 2), "generated": (5, 4), "body": (7, 6)}
    case = {"expected": "verifies", "status": "profiled", "errors": 0}
    assert not_measured(case) is None and not_measured(dict(case, expected="rejected", status="no expansion")) is None
    assert not_measured(dict(case, status="no expansion")) == "no expansion" and "1 errors" in not_measured(dict(case, errors=1))
    print("quant.py self-test: the reader of the report is ok")
    text = expand(LOOP_CASE)
    assert text is not None, "cannot expand " + LOOP_CASE
    edited, n = LOOP_OLD.subn(LOOP_NEW, text)
    assert n > 0, "the edit does not apply: no `Self::BUF_other__(` in the expansion of " + LOOP_CASE
    base = harness.tmp_dir("quant-")
    try:
        results = []
        for name, t in (("as-expanded", text), ("loop-put-back", edited)):
            work = os.path.join(base, name)
            os.mkdir(work)
            queries, errors, _ = profile(t, work)
            assert queries and not errors, "%s: %s" % (name, errors[:1] or "no profile")
            results.append(over_budget(queries, budget))
    finally:
        shutil.rmtree(base, ignore_errors=True)
        try:
            os.rmdir(os.path.join(HERE, ".tmp"))
        except OSError:
            pass
    assert results[0] == [], "the case as expanded is over the budget: %s" % results[0][:1]
    hosts = [f for f in results[1] if f[0] == "host"]
    assert hosts, "the matching loop put back into %s is NOT over the budget" % LOOP_CASE
    print("quant.py self-test: the matching loop put back into %s is over the budget, as it has to be:" % LOOP_CASE)
    print_findings({"id": "(self-test)", "file": LOOP_CASE}, hosts)
    return 0


def main(argv):
    jobs, only, out, budget = run_items.default_jobs(), [], None, BUDGET
    cmd, i = (argv[0] if argv else None), 1
    while i < len(argv):
        a = argv[i]
        if a == "-j" and i + 1 < len(argv):
            jobs, i = max(1, int(argv[i + 1])), i + 2
        elif a == "--json" and i + 1 < len(argv):
            out, i = argv[i + 1], i + 2
        elif a == "--budget" and i + 1 < len(argv):
            budget, i = parse_budget(argv[i + 1]), i + 2
        elif a == "--only":
            i += 1
            while i < len(argv) and not argv[i].startswith("-"):
                only.append(argv[i])
                i += 1
        else:
            cmd = None
            break
    if cmd == "--self-test":
        return self_test(budget)
    if cmd not in ("check", "measure"):
        sys.stderr.write(__doc__)
        return 2
    start = time.time()
    cases = measure(only, jobs)
    if cmd == "check":
        return check(cases, budget)
    if out:
        with open(out, "w") as f:
            json.dump(cases, f)
    for line in distribution(cases):
        print(line)
    profiled = [c for c in cases if c["status"] == "profiled"]
    print("---- %d cases, %d profiled, %d queries, %.0f s with %d cases at a time" % (
        len(cases), len(profiled), sum(len(c["queries"]) for c in profiled), time.time() - start, jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
