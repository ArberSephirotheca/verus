#!/usr/bin/env python3
"""What a proof would not notice: wrong results that it accepts.

usage: gpu/x unnoticed FILE.rs [--no-run] [-j N]     a program, or the draft of a specification
       gpu/x unnoticed NAME                          the specification gpu/spec/NAME.rs
       unnoticed.py --items ITEMS_FILE

A proof shows what is claimed, and says nothing of what is not. This looks for the second.

FILE.rs, a program. For every store of a kernel to a buffer it is given, the kernel is changed so that
some of its threads store a wrong value: thread 0, the thread in the middle of a block, the last thread of
a block, all threads of the last block. Verus then verifies the changed program. If it does, the proof does
not notice: what those threads store is claimed nowhere. If the program has a `pub fn host()` and there is
a device, both programs run on it, to show a difference in what they leave. Where Verus proves that a thread
never comes to the store, the change changes nothing, and that is not counted.

NAME, a specification: a file of gpu/spec, or any file with a trait and no kernel. No implementation is
needed. Verus is asked, for each buffer and for parts of it (the cells below an integer parameter or below
the product of two, the first cell, the last):
  fixed   two results that meet the contract agree in these cells;
  OPEN    a result that meets the contract still meets it with any other value in one of these cells.
Both answers are theorems. A part for which Verus shows neither is reported as UNCLEAR. It is also asked
whether the clauses contradict each other, which would make every other answer empty.

What is open may be meant to be (a buffer for intermediate results). For a specification of gpu/spec,
gpu/tests/unnoticed/items.txt says what is.

Exit status: 0 if nothing was found, 1 if something was (or one of the changed programs got no answer),
2 if there is no answer at all.

Not seen: whether a claim is what was meant; in a program also a claim that is too weak and not absent
(`y[i] <= 10`), a wrong value in one round of a loop only, and errors of the host. A store is called noticed
as soon as anything in the file fails, also a step of the proof that is stronger than what the program claims
in the end.
"""
import argparse
import concurrent.futures
import itertools
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check  # noqa: E402
import harness  # noqa: E402
import run_items  # noqa: E402

GPU_KERNEL = os.path.join(harness.REPO, "source", "target-verus", "release", "gpu-kernel")


class NoAnswer(Exception):
    pass


def gpu_kernel(command, path):
    p = subprocess.run([GPU_KERNEL, command, path], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise NoAnswer("gpu-kernel %s: %s" % (command, p.stderr.strip()))
    return p.stdout


# ---- a program

WHO = [
    ("thread 0", "thread_idx() == 0 && block_idx() == 0"),
    ("the middle thread", "thread_idx() == block_dim() / 2"),
    ("the last thread", "thread_idx() + 1 == block_dim()"),
    ("the last block", "block_idx() + 1 == grid_dim()"),
]
# The control: the same change of the text, and nobody stores a wrong value. It has to verify.
NOBODY = "(%s) && false" % " || ".join("(%s)" % cond for _, cond in WHO)


def wrong(data, store, who):
    """The file with one store changed: the threads for which `who` holds store another value."""
    part = lambda r: data[r[0]:r[1]].decode()  # noqa: E731
    name = "right_value"
    while name in data.decode():
        name += "_"
    other = "%s.wrapping_add(1)" % name
    if store["float"]:
        other = "uint_as_float(float_as_uint(%s).wrapping_add(1))" % name
    text = "let %s: %s = %s; %s = if %s { %s } else { %s }" % (
        name, "f32" if store["float"] else "u32", part(store["value"]), part(store["target"]), who, other, name)
    return data[:store["all"][0]] + text.encode() + data[store["all"][1]:]


def never(data, store, who):
    """The file with a claim before one store: no thread for which `who` holds comes here."""
    return data[:store["all"][0]] + ("assert(!(%s)); " % who).encode() + data[store["all"][0]:]


def with_its_modules(path, text, work):
    """Write `text` as the file of `path` into `work`, next to the files that `path` loads."""
    home = os.path.dirname(os.path.abspath(path))
    code = "\n".join(l.split("//")[0] for l in text.decode().split("\n"))
    loaded = re.findall(r'#\s*\[\s*path\s*=\s*"([^"/]+\.rs)"\s*\]', code)
    loaded += [m + ".rs" for m in re.findall(r"\bmod\s+(\w+)\s*;", code)]
    for f in loaded:
        if os.path.isfile(os.path.join(home, f)):
            shutil.copy(os.path.join(home, f), work)
    out = os.path.join(work, os.path.basename(path))
    with open(out, "wb") as f:
        f.write(text)
    return out


def verdict(path, text):
    """("accepts", summary) | ("rejects", where) | ("no answer", why): what the checker says of `text`."""
    work = harness.tmp_dir("unnoticed-")
    try:
        new = with_its_modules(path, text, work)
        ok, summary, found, _, raw, _ = check.run_verus(new, check.Sources(new))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if ok:
        return "accepts", summary
    stopped = [f for f in found if "rlimit" in f[3] or "esource limit" in f[3]]
    if stopped or not found:
        return "no answer", "the solver gave up" if stopped else raw.strip()[-300:]
    return "rejects", "%s at %s" % (re.sub("^msg:", "", found[0][3]), found[0][4])


def followed(path, text):
    """What the launch of each kernel says of its stores."""
    work = harness.tmp_dir("unnoticed-")
    try:
        lines = gpu_kernel("followed", with_its_modules(path, text, work)).strip().split("\n")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {l.split(" ")[0]: l.split(" ", 1)[1] for l in lines if " " in l}


def run_on_device(path, text):
    """What the program loads and what each launch leaves, as lines; None if it did not run."""
    work = harness.tmp_dir("unnoticed-")
    try:
        new = with_its_modules(path, text, work)
        p = subprocess.run([sys.executable, os.path.join(HERE, "device.py"), new, "--trace"], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    except subprocess.TimeoutExpired:
        return None
    finally:
        shutil.rmtree(work, ignore_errors=True)
    lines = p.stdout.strip().split("\n")
    at = [n for n, l in enumerate(lines) if l.startswith("verification results")]
    return lines[at[0] + 1:] if p.returncode == 0 and at else None


def difference(right, changed):
    """One line on how two runs differ."""
    if right is None or changed is None:
        return "not run"
    for a, b in zip(right, changed):
        if a != b:
            m = re.match(r"(after .*: buffer \d+) of", a)
            return "on the device: %s" % (m.group(1) + " differs" if m else "`%s` is now `%s`" % (a, b))
    return "on the device: no difference" if len(right) == len(changed) else "on the device: another number of loads"


def program(path, jobs, run):
    with open(path, "rb") as f:
        data = f.read()
    stores = json.loads(gpu_kernel("stores", path))
    if b"crate::spec::" in data:
        raise NoAnswer("%s is measured against a specification: ask what that one leaves open" % path)
    said, why = verdict(path, data)
    if said != "accepts":
        raise NoAnswer("%s does not verify as it is: %s" % (path, why))
    says = followed(path, data)
    found, unknown, unchanged = [], [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        tried = {(n, who): pool.submit(verdict, path, wrong(data, s, cond))
                 for n, s in enumerate(stores) for who, cond in WHO + [("nobody", NOBODY)]}
        for n, s in enumerate(stores):
            same = wrong(data, s, NOBODY)
            print("kernel `%s`, line %d: %s" % (s["kernel"], s["line"], " ".join(
                data[s["all"][0]:s["all"][1]].decode().split())[:110]))
            control, why = tried[n, "nobody"].result()
            if not re.search(rb"\b%s::launch\b" % s["kernel"].encode(), data):
                print("    nothing in this file launches this kernel: what it stores is claimed only if the kernel "
                      "itself has an `ensures`")
            elif not says.get(s["kernel"], "").startswith("followed"):
                print("    the launch does not say what this kernel stores (%s)" % says.get(s["kernel"], "?")[:90])
            elif control == "accepts" and says != followed(path, same):
                control, why = "no answer", "the launch does not follow the changed kernel"
            results = {who: tried[n, who].result() for who, _ in WHO}
            asked = {who: pool.submit(verdict, path, never(data, s, cond)) for who, cond in WHO
                     if results[who][0] == "accepts"}
            absent = {who for who, answer in asked.items() if answer.result()[0] == "accepts"}
            if len(absent) == len(WHO):  # everything can be proved here
                print("    Verus proves that no thread comes to this store: do clauses contradict each other?")
                absent = set()
            unchanged += len(absent)
            if all(said == "accepts" for said, _ in results.values()) and not absent:
                print("    nothing claims what it stores:")
            for who, (said, what) in results.items():
                if who in absent:
                    print("    %-37s stores nothing here" % who)
                elif said == "accepts":
                    found.append((n, who))
                    print("    a wrong value from %-18s UNNOTICED   %s" % (who, what))
                elif control != "accepts":  # it fails for the form of the change, not for the value
                    raise NoAnswer("line %d cannot be changed without breaking the proof: %s" % (s["line"], why))
                elif said == "rejects":
                    print("    a wrong value from %-18s noticed     %s" % (who, what[:100]))
                else:  # it is not accepted, and nothing shows that it is wrong
                    unknown.append((n, who))
                    print("    a wrong value from %-18s NO ANSWER   %s" % (who, what))
    if found and run and re.search(rb"\bpub\s+fn\s+host\s*\(\s*\)", data):
        right = run_on_device(path, data)
        for n, who in found if right is not None else []:
            changed = run_on_device(path, wrong(data, stores[n], dict(WHO)[who]))
            print("line %d, a wrong value from %s, %s" % (stores[n]["line"], who, difference(right, changed)))
    print("---- %d wrong programs, %d of them verify%s" % (
        len(stores) * len(WHO) - unchanged, len(found), ", %d without an answer" % len(unknown) if unknown else ""))
    return ["%d: %s%s" % (s["line"], ", ".join(w for k, w in which if k == n), more)
            for which, more in ((found, ""), (unknown, " (no answer)"))
            for n, s in enumerate(stores) if any(k == n for k, _ in which)]


# ---- a specification

LEMMA = """proof fn lemma_%d__(%s)
    requires
        %s,
    ensures
        %s,
{
%s}
"""
WHOLE = {"the result": "its value"}  # (a buffer: every cell)
INTEGERS = ("u8", "u16", "u32", "u64", "usize", "nat", "int", "i32", "i64")


class Contract:
    """The contract of one method, and the questions about it."""

    def __init__(self, m):
        self.name, self.result = "%s::%s" % (m["trait"], m["name"]), m["result"]
        plain = lambda t: t.replace(" ", "")  # noqa: E731
        self.buffers = [n for n, t in m["params"] if re.fullmatch(r"&Buf(<\w+>)?", plain(t))]
        self.numbers = [n for n, t in m["params"] if plain(t) in INTEGERS]
        self.devices = [n for n, t in m["params"] if plain(t) == "&mutDevice"]
        self.unread = [n for n, t in m["params"] if plain(t).startswith("&mut") and n not in self.devices]
        if len(self.devices) != 1:
            raise NoAnswer("`%s` has no `&mut Device`" % self.name)
        if not m["ensures"]:
            raise NoAnswer("`%s` has no `ensures`" % self.name)
        self.before = "before__" + self.devices[0]
        self.requires = [c.strip() for c in m["requires"]]
        self.ensures = [c.strip() for c in m["ensures"]]
        self.params = ["%s: Device" % self.before]
        self.params += ["%s: %s" % (n, t) for n, t in m["params"] if not plain(t).startswith("&mut")]
        for n, t in m["params"]:
            if n in self.unread:
                inner = plain(t)[4:]
                self.params += ["before__%s: %s" % (n, inner), "after__%s: %s" % (n, inner)]
        self.lemmas = []

    def met(self, state):
        """The `ensures` of a run that leaves the device `state` and returns `result_STATE`."""
        after = "after__" + self.devices[0]
        return [re.sub(r"\bresult__\b", "result_" + state, re.sub(r"\b%s\b" % after, state, c)) for c in self.ensures]

    def ask(self, tag, states, more, requires, ensures, proof=""):
        params = self.params + [p for s in states for p in (
            ["%s: Device" % s] + (["result_%s: %s" % (s, self.result)] if self.result else []))] + more
        text = LEMMA % (len(self.lemmas), ", ".join(params), ",\n        ".join(self.requires + requires),
                        ",\n        ".join(ensures), proof)
        self.lemmas.append((tag, text))

    def regions(self, b):
        """(what is said of it, condition on the cell j__): pairs that make up the buffer."""
        ends = self.numbers + ["%s * %s" % p for p in itertools.combinations(self.numbers, 2)]
        pairs = [(("below %s" % n, "j__ < %s" % n), ("from %s on" % n, "j__ >= %s" % n)) for n in ends]
        last = "j__ == %s.len() - 1" % b
        return pairs + [(("cell 0", "j__ == 0"), ("from cell 1 on", "j__ >= 1")),
                        (("the last cell", last), ("all but the last cell", "!(%s)" % last))]

    def questions(self):
        a, b = "a__", "b__"
        self.ask("no call", [], [], [], ["false"])
        self.ask("no result", [a], [], self.met(a), ["false"])
        for buf in self.buffers:
            cell = lambda s: "%s.mem(%s.id(), j__)" % (s, buf)  # noqa: E731
            self.ask((buf, "there"), [a], [], self.met(a), ["%s.allocated().contains(%s.id())" % (a, buf)])
            for region, cond in [("every cell", "true")] + [r for pair in self.regions(buf) for r in pair]:
                here = ["0 <= j__ < %s.len()" % buf, cond]
                self.ask((buf, region, "fixed"), [a, b], ["j__: int"], self.met(a) + self.met(b) + here,
                         ["%s == %s" % (cell(a), cell(b))],
                         "".join("    lemma_bits_of_f32(%s);\n" % cell(s) for s in (a, b)))
                same = ["%s.allocated() == %s.allocated()" % (b, a),
                        "forall|x__: nat, i__: int| !(x__ == %s.id() && i__ == j__) ==> "
                        "#[trigger] b__.mem(x__, i__) == a__.mem(x__, i__)" % buf]
                if self.result:
                    same.append("result_b__ == result_a__")
                self.ask((buf, region, "open"), [a, b], ["j__: int"], self.met(a) + same + here, self.met(b))
        if self.result:
            self.ask(("the result", WHOLE["the result"], "fixed"), [a, b], [], self.met(a) + self.met(b),
                     ["result_a__ == result_b__"])
            self.ask(("the result", WHOLE["the result"], "open"), [a], ["other__: %s" % self.result], self.met(a),
                     [re.sub(r"\bresult_a__\b", "other__", c) for c in self.met(a)])
        self.ask("others", [a], ["x__: nat", "i__: int"], self.met(a) + [
            "%s.allocated().contains(x__)" % self.before, "!is_shared(x__)"] + ["x__ != %s.id()" % b for b in self.buffers],
            ["a__.allocated().contains(x__)", "a__.mem(x__, i__) == %s.mem(x__, i__)" % self.before])


def root_of(questions, work, path):
    """The crate root of the gate with the specification `path` and without an implementation."""
    specs = os.path.join(work, "spec")
    shutil.copytree(harness.SPECS, specs)
    shutil.copy(path, specs)  # (a draft, or the file of gpu/spec itself)
    accepted, harness.SPECS = harness.SPECS, specs
    try:
        root = harness.make_root(questions, work, os.path.basename(path)[:-3])
    finally:
        harness.SPECS = accepted
    with open(root) as f:
        whole = f.read()
    with open(root, "w") as f:
        f.write(whole[:whole.index(harness.LOCKED + "mod gate")])
    return root


def proved(path, contract):
    """The questions that Verus answers with yes."""
    name = os.path.basename(path)[:-3]
    with open(path, encoding="utf-8") as f:
        uses = [l.rstrip("\n") for l in f if re.match(r"use [^;]*;\s*$", l)]
    head = uses + ["use crate::spec::%s::*;" % name, "", "verus! {", ""]
    text = "\n".join(head) + "\n"
    starts = []
    for _, lemma in contract.lemmas:
        starts.append(text.count("\n") + 1)
        text += lemma + "\n"
    work = harness.tmp_dir("unnoticed-")
    try:
        questions = os.path.join(work, "questions.rs")
        with open(questions, "w") as f:
            f.write(text + "} // verus!\n")
        root = root_of(questions, work, path)
        p = subprocess.run([harness.VERUS] + harness.BASE_FLAGS + ["--error-format=json", root], cwd=work, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if "verification results::" not in p.stdout:
        said = [json.loads(l).get("message", "") for l in p.stdout.split("\n") if l.startswith("{")]
        raise NoAnswer("Verus cannot read the questions about `%s`: %s" % (contract.name, "; ".join(said[:3])))
    failed = set()
    for l in p.stdout.split("\n"):
        d = json.loads(l) if l.startswith("{") else {}
        if d.get("level") != "error":
            continue
        lines = [s["line_start"] for s in d.get("spans", []) if os.path.basename(s["file_name"]) == "questions.rs"]
        if lines:
            failed.add(max(n for n, at in enumerate(starts) if at <= min(lines)))
        elif not d.get("message", "").startswith("aborting"):
            raise NoAnswer("`%s` is not verified: %s" % (name, d.get("message")))
    return {tag for n, (tag, _) in enumerate(contract.lemmas) if n not in failed}


def of_buffer(b, yes, regions):
    """[(region, "fixed" | "open" | "unclear")] for the buffer `b`: as few regions as say it all."""
    def answer(region):
        got = [a for a in ("fixed", "open") if (b, region, a) in yes]
        return "empty" if len(got) == 2 else got[0] if got else "unclear"
    all_of_it = WHOLE.get(b, "every cell")
    whole = answer(all_of_it)
    if whole != "unclear" or not regions:
        return [(all_of_it, whole)]
    halves = [[(r, answer(r)) for r, _ in pair] for pair in regions]
    best = min(halves, key=lambda h: sum(a == "unclear" for _, a in h))
    if all(a == "unclear" for _, a in best):
        return [(all_of_it, "unclear")]
    return [(r, a) for r, a in best if a != "empty"]


def specification(path):
    if not re.fullmatch(r"[a-z][a-z0-9_]*\.rs", os.path.basename(path)):
        raise NoAnswer("%s: the name of a specification is lowercase letters, digits and `_`" % path)
    methods = json.loads(gpu_kernel("contract", path))
    if not methods:
        raise NoAnswer("%s has no kernel that stores to a buffer it is given, and no trait" % path)
    return [("%s: %s" % (m["trait"], f) if len(methods) > 1 else f) for m in methods for f in method(path, m)]


def method(path, m):
    """What the contract of one method leaves open."""
    c = Contract(m)
    c.questions()
    yes = proved(path, c)
    print("`%s` of %s: what its contract says of the result" % (c.name, os.path.basename(path)))
    for tag, text in (("no call", "its `requires` cannot hold: nobody can call it"),
                      ("no result", "its clauses contradict each other: nothing can meet it")):
        if tag in yes:
            print("    CONTRADICTION: " + text)
            return ["contradiction"]
    found = []
    for b in c.buffers + (["the result"] if c.result else []):
        parts = of_buffer(b, yes, c.regions(b) if b in c.buffers else [])
        said = {"fixed": "%s is fixed", "open": "%s is OPEN: any value there meets it",
                "unclear": "%s is UNCLEAR: Verus shows neither that it is fixed nor that it is open",
                "empty": "%s: there is none"}
        print("    %-10s %s" % (b, "; ".join(said[a] % r for r, a in parts)))
        found += ["%s: %s %s" % (b, r, a) for r, a in parts if a != "fixed"]
        if b in c.buffers and (b, "there") not in yes:
            print("    %-10s is not said to be still a buffer of the device" % b)
            found.append("%s: gone" % b)
    if "others" in yes:
        print("    every other buffer of the device keeps what it holds")
    else:
        print("    the other buffers: nothing says that they keep what they hold")
        found.append("other buffers")
    for n in c.unread:
        print("    `%s` is not looked at: there is no question for its type" % n)
    return found


# ---- the command, and the items of gpu/tests/unnoticed

def looked_at(path, jobs, run):
    if json.loads(gpu_kernel("stores", path)):
        return program(path, jobs, run)
    return specification(path)


def items(path, jobs):
    """Lines `ID spec NAME  FOUND` and `ID file FILE  FOUND`: FOUND is what is to be found, the parts
    separated by ` | `, or `-`. Every specification of gpu/spec has a line."""
    bad, seen, count = 0, set(), 0
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        ident, kind, what, expected = line.split(None, 3)
        count += 1
        print("\n%s  %s" % (ident, what))
        try:
            if kind == "spec":
                seen.add(what)
                found = specification(os.path.join(harness.SPECS, what + ".rs"))
            else:
                found = looked_at(os.path.normpath(os.path.join(os.path.dirname(path), what)), jobs, False)
        except NoAnswer as e:
            found = ["no answer: %s" % e]
        got = " | ".join(found) or "-"
        if got != expected.strip():
            bad += 1
            print("MISMATCH %s: found    %s\n         %sexpected %s" % (ident, got, " " * len(ident), expected.strip()))
    for name in sorted(set(harness.spec_names()) - seen):
        bad += 1
        print("\nMISMATCH: gpu/spec/%s.rs has no line in %s" % (name, os.path.relpath(path, harness.REPO)))
    print("---- %d items, %d mismatches" % (count, bad))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser(prog="gpu/x unnoticed", usage=__doc__.split("\n\n")[1][7:])
    p.add_argument("what")
    p.add_argument("--no-run", action="store_true")
    p.add_argument("-j", type=int, default=run_items.default_jobs())
    p.add_argument("--items", action="store_true")
    a = p.parse_args()
    if a.items:
        return items(a.what, a.j)
    try:
        if a.what in harness.spec_names():
            return 1 if specification(os.path.join(harness.SPECS, a.what + ".rs")) else 0
        if not os.path.isfile(a.what):
            raise NoAnswer("no file and no specification `%s`; the specifications: %s" % (
                a.what, ", ".join(harness.spec_names())))
        return 1 if looked_at(a.what, a.j, not a.no_run) else 0
    except NoAnswer as e:
        print("NO ANSWER: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
