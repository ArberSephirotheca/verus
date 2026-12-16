#!/usr/bin/env python3
"""Static checks of this tree: rules that used to be prose, as checks. Seconds, no Verus.

usage: lint.py [--base REF] [--allow ID ...] [CHECK ...]        (no CHECK: all of them)
       lint.py --accept NOTE [FILE ...]     rewrite the lines of gpu/trusted.lock (see `trusted`)
       lint.py --self-test

Every message says what to do. Exit status 0 iff no check complains.

  items         every test file is an item: `gpu/tests/model`, `gpu/tests/kernels` and `gpu/ops`
                have no .rs file that is not in `items.txt` (or loaded by an item with
                `mod NAME;` or `#[path = "NAME.rs"]`), no item without its file, no ID twice.
                `gpu/tests/device` likewise, with its .ptx files, and `gpu/tests/unnoticed`,
                which also has a line for every specification of `gpu/spec`.
  obligations   every obligation that `gpu/lib/gpu.rs` names (`// OBL[name: ...]`) is the one a
                rejected item is marked to be rejected at (`//~ ERROR[name]`). By name: of
                several clauses with one name, one is enough.
  records       every kernel-syntax case has its CUDA twin and the reference's record, and all
                records are of one commit of the reference.
  trusted       the trusted files are what `gpu/trusted.lock` says. A change to one of them is
                the maintainer's to accept; after that, `--accept "RFC NNNN, DATE"` records it.
                The same holds for the files that say what is asked, which are verified and
                not trusted: every specification (`gpu/spec/*.rs`) and the definitions they
                are written with (`gpu/lib/host.rs`) have a line in the lock.
  specs         every implementation of `gpu/ops/items.txt` names a specification that
                exists; every specification has the function `client` that the gate calls,
                and an implementation that is rejected against it (a specification that
                rejects nothing has not been seen to ask for anything). A specification that
                no implementation meets yet is reported, and is not a complaint.
  upstream      the files of upstream Verus that this branch changes are those listed in
                `gpu/ci/upstream-files.txt`, and what it adds under `source/` is where that
                file allows it. (Needs git history; skipped without it.)
  expectations  compared with REF (default: `origin/gpu` if there is one, else `HEAD`): no item
                is gone, none changed its expected verdict or its file, no file of an item
                lost a `//~ ERROR` marker. `--allow ID` accepts a change of that item; say why
                in the commit. (Needs git; skipped without it.)
  publication   tracked text carries no path of somebody's machine. More words can be
                forbidden in the untracked `gpu/local.env` (`FORBIDDEN_WORDS=a,b,c`).
  docs          a path that a document under `gpu/` names in backquotes exists, relative to
                the document, to `gpu/`, to the root or to `source/` (not checked: the frozen
                `gpu/rfcs/`). A path of another repository is written with the
                repository in front, as in `faial-subgroup:examples/drf`.
"""
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
GPU = os.path.join(REPO, "gpu")
SUITES = ("gpu/tests/model", "gpu/tests/kernels")
OPS = "gpu/ops"  # implementations: items with one more column, the specification
ITEM_DIRS = SUITES + (OPS,)
DEVICE = "gpu/tests/device"
UNNOTICED = "gpu/tests/unnoticed"
SPECS = "gpu/spec"
HOST = "gpu/lib/host.rs"
LOCK = "gpu/trusted.lock"
UPSTREAM_FILES = "gpu/ci/upstream-files.txt"
PASS_FILE = "source/vir/src/warp_participation.rs"  # added by the first commit of this branch
MARKER = re.compile(r"//~ ERROR\??\[")


def git(*args):
    """Output of a git command in the repository, or None if it fails (no git, no such ref)."""
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", REPO] + list(args),
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    return p.stdout if p.returncode == 0 else None


def read(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_items(text):
    """[(id, expected, file)] of the text of an items file."""
    out = []
    for line in text.split("\n"):
        parts = line.split()
        if len(parts) >= 3 and not parts[0].startswith("#"):
            out.append((parts[0], parts[1], parts[2]))
    return out


# ---- items ---------------------------------------------------------------------------------

HELPER = re.compile(r'^\s*(?:pub\s+)?mod\s+([A-Za-z0-9_]+)\s*;|#\s*\[\s*path\s*=\s*"([^"]+)\.rs"\s*\]', re.M)


def check_items():
    msgs = []
    for suite in ITEM_DIRS:
        items = parse_items(read(suite + "/items.txt"))
        seen = {}
        for ident, expected, rel in items:
            if ident in seen:
                msgs.append("%s/items.txt: the ID %s is used twice (%s, %s): give one of them another ID"
                            % (suite, ident, seen[ident], rel))
            seen[ident] = rel
            if expected not in ("verifies", "rejected"):
                msgs.append("%s/items.txt: %s expects `%s`: write `verifies` or `rejected`" % (suite, ident, expected))
            if not os.path.exists(os.path.join(REPO, suite, rel)):
                msgs.append("%s/items.txt: %s names %s, which does not exist" % (suite, ident, rel))
        registered = {rel for _, _, rel in items}
        helpers = set()
        for rel in registered:
            path = os.path.join(REPO, suite, rel)
            if os.path.exists(path):
                for by_mod, by_path in HELPER.findall(open(path).read()):
                    helpers.add(os.path.normpath(os.path.join(os.path.dirname(rel), (by_mod or by_path) + ".rs")))
        for dirpath, _dirs, files in os.walk(os.path.join(REPO, suite)):
            for f in sorted(files):
                if not f.endswith(".rs"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, f), os.path.join(REPO, suite))
                if rel not in registered and rel not in helpers:
                    msgs.append("%s/%s is not an item: add `ID verifies|rejected %s` to %s/items.txt "
                                "(a file that no check runs goes stale), or delete it" % (suite, rel, rel, suite))
    return msgs + check_device_items() + check_unnoticed_items()


def check_device_items():
    """The same for gpu/tests/device, whose lines are `ID WANT FILE[+HOST] EXPECTED` (device_tests.py)."""
    msgs, seen, files = [], set(), set()
    for line in read(DEVICE + "/items.txt").split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        ident, want, names, expected = (line.split(None, 3) + [""] * 3)[:4]
        if ident in seen or want not in ("runs", "refused", "accepts", "refuses") or not expected:
            msgs.append("%s/items.txt: `%s`: write `ID runs|refused|accepts|refuses FILE[+HOST] EXPECTED`, "
                        "with an ID that no other line has" % (DEVICE, line))
        seen.add(ident)
        files.update(os.path.normpath(n) for n in names.split("+"))
    for n in sorted(files):
        if not os.path.exists(os.path.join(REPO, DEVICE, n)):
            msgs.append("%s/items.txt names %s, which does not exist" % (DEVICE, n))
    for folder in ("", "ptx"):
        for f in sorted(os.listdir(os.path.join(REPO, DEVICE, folder))):
            if f.endswith((".rs", ".ptx")) and os.path.join(folder, f) not in files:
                msgs.append("%s is not an item: add a line for it to %s/items.txt, or delete it"
                            % (os.path.join(DEVICE, folder, f), DEVICE))
    return msgs


def check_unnoticed_items():
    """The same for gpu/tests/unnoticed, whose lines are `ID spec|file WHAT FINDINGS` (unnoticed.py)."""
    msgs, seen, named = [], set(), {"spec": set(), "file": set()}
    for line in read(UNNOTICED + "/items.txt").split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        ident, kind, what, findings = (line.split(None, 3) + [""] * 3)[:4]
        if ident in seen or kind not in named or not findings:
            msgs.append("%s/items.txt: `%s`: write `ID spec NAME FINDINGS` or `ID file FILE FINDINGS` (no finding: "
                        "`-`), with an ID that no other line has" % (UNNOTICED, line))
            continue
        seen.add(ident)
        named[kind].add(os.path.normpath(what))
    there = {"spec": {f[:-3] for f in os.listdir(os.path.join(REPO, SPECS)) if f.endswith(".rs")},
             "file": {f for f in os.listdir(os.path.join(REPO, UNNOTICED)) if f.endswith(".rs")}}
    for kind, where in (("spec", SPECS), ("file", UNNOTICED)):
        for n in sorted(there[kind] - named[kind]):
            msgs.append("%s/%s has no line in %s/items.txt: add what `gpu/x unnoticed` finds in it" % (where, n, UNNOTICED))
    for n in sorted(named["spec"] - there["spec"]) + sorted(
            n for n in named["file"] if not os.path.exists(os.path.join(REPO, UNNOTICED, n))):
        msgs.append("%s/items.txt names %s, which does not exist" % (UNNOTICED, n))
    return msgs


# ---- obligations ---------------------------------------------------------------------------

OBLIGATION = re.compile(r"// OBL\[([a-z0-9-]+):")
BLAMED = re.compile(r"//~ ERROR\[([a-z0-9-]+)\]")


def check_obligations():
    blamed = set()
    for suite in SUITES:
        for _ident, expected, rel in parse_items(read(suite + "/items.txt")):
            if expected == "rejected" and os.path.exists(os.path.join(REPO, suite, rel)):
                blamed.update(BLAMED.findall(read(suite + "/" + rel)))
    return ["gpu/lib/gpu.rs: no item is rejected at the obligation `%s`: add a kernel to gpu/tests/model that breaks "
            "it, with `//~ ERROR[%s]` on the line to blame (a clause that no kernel breaks is not known to be checked)"
            % (name, name)
            for name in sorted(set(OBLIGATION.findall(read("gpu/lib/gpu.rs")))) if name not in blamed]


# ---- records -------------------------------------------------------------------------------

def check_records():
    import json
    msgs, commits = [], {}
    suite = "gpu/tests/kernels"
    for ident, _expected, rel in parse_items(read(suite + "/items.txt")):
        base = os.path.join(REPO, suite, rel[:-3])
        if not os.path.exists(base + ".expect.json"):
            msgs.append("%s (%s) has no record of the reference: run `python3 gpu/tools/conform.py record %s` "
                        "(it writes the twin and the record; expected results come from running the "
                        "reference, never from guessing)" % (ident, rel, ident))
            continue
        try:
            with open(base + ".expect.json") as f:
                rec = json.load(f)
        except ValueError as e:
            msgs.append("%s: %s.expect.json is not JSON (%s): record it again" % (ident, rel[:-3], e))
            continue
        if rec.get("twin", "") is None:
            continue  # recorded as a case without a twin
        if not os.path.exists(base + ".cu"):
            msgs.append("%s (%s) has a record and no twin %s.cu: run `python3 gpu/tools/conform.py record %s`"
                        % (ident, rel, rel[:-3], ident))
        commit = (rec.get("reference") or {}).get("commit")
        commits.setdefault(commit, []).append(ident)
    if len(commits) > 1:
        most = max(commits, key=lambda c: len(commits[c]))
        for c, ids in sorted(commits.items(), key=lambda kv: str(kv[0])):
            if c != most:
                msgs.append("the records of %s are of the reference at %s, the others at %s: record all "
                            "cases with one commit of the reference" % (", ".join(ids[:8]), c, most))
    return msgs


# ---- trusted -------------------------------------------------------------------------------

def sha256(rel):
    with open(os.path.join(REPO, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_lock():
    """[(sha, path, note)] and the comment lines of the lock file."""
    entries, comments = [], []
    for line in read(LOCK).split("\n"):
        if not line.strip():
            continue
        if line.startswith("#"):
            comments.append(line)
            continue
        sha, path, note = (line.split(None, 2) + [""])[:3]
        entries.append((sha, path, note))
    return entries, comments


def asked():
    """The files that say what is asked: the definitions for host code and every specification.
    Verified, not trusted; pinned by rule, whether or not the lock has their line yet."""
    out = [HOST] if os.path.exists(os.path.join(REPO, HOST)) else []
    d = os.path.join(REPO, SPECS)
    if os.path.isdir(d):
        out += sorted("%s/%s" % (SPECS, f) for f in os.listdir(d) if f.endswith(".rs"))
    return out


ASKED = ("%s says what is asked (a specification, or the definitions specifications are written with) and %s. "
         "What is asked is the maintainer's to decide: an implementation is changed until it meets its "
         "specification, never the other way round. Leave the file as it was; if what it asks is wrong, propose "
         "the change to the maintainer. After the maintainer accepted it: `gpu/x trusted --accept \"WHY, DATE\" %s`")


def check_trusted():
    msgs = []
    by_rule = asked()
    listed = set()
    for sha, path, note in read_lock()[0]:
        listed.add(path)
        if not os.path.exists(os.path.join(REPO, path)):
            msgs.append("%s names %s, which does not exist" % (LOCK, path))
        elif sha256(path) != sha and path in by_rule:
            msgs.append(ASKED % (path, "differs from what was accepted (%s)" % (note or "no note"), path))
        elif sha256(path) != sha:
            msgs.append("%s is TRUSTED and differs from what was accepted (%s). A change to it is the "
                        "maintainer's to accept: propose it in an RFC under gpu/rfcs/ with a copy of the "
                        "file under gpu/proto/ and the items that check it, and leave the file as it is. "
                        "After the maintainer accepted it: `gpu/x trusted --accept \"RFC NNNN, DATE\" %s`"
                        % (path, note or "no note", path))
    for path in by_rule:
        if path not in listed:
            msgs.append(ASKED % (path, "has no line in %s" % LOCK, path))
    return msgs


def accept(note, files):
    entries, comments = read_lock()
    known = {path for _, path, _ in entries}
    by_rule = asked()
    for f in files:
        if f not in known and f not in by_rule:
            raise SystemExit("%s is not in %s, and is not a file that is pinned by rule (%s, %s/*.rs)"
                             % (f, LOCK, HOST, SPECS))
    out = []
    for sha, path, old in entries:
        new = sha256(path)
        if (not files or path in files) and new != sha:
            out.append((new, path, note))
            print("accepted: %s (%s)" % (path, note))
        else:
            out.append((sha, path, old))
    for f in files:  # a file pinned by rule gets its line when it is first accepted
        if f not in known:
            out.append((sha256(f), f, note))
            print("accepted: %s (%s)" % (f, note))
    with open(os.path.join(REPO, LOCK), "w") as f:
        f.write("\n".join(comments) + "\n" + "".join("%s  %s  %s\n" % e for e in out))


# ---- specs ---------------------------------------------------------------------------------

CLIENT = re.compile(r"\bpub\s+fn\s+client\s*<")


def check_specs():
    if not os.path.exists(os.path.join(REPO, OPS, "items.txt")):
        return []
    msgs = []
    names = [os.path.basename(p)[:-3] for p in asked() if p.startswith(SPECS + "/")]
    passing, rejecting = set(), set()
    for line in read(OPS + "/items.txt").split("\n"):
        parts = line.split()
        if len(parts) < 3 or parts[0].startswith("#"):
            continue
        if len(parts) < 4:
            msgs.append("%s/items.txt: %s names no specification: write `%s %s %s NAME`, with NAME a file of %s "
                        "(without .rs)" % (OPS, parts[0], parts[0], parts[1], parts[2], SPECS))
            continue
        if parts[3] not in names:
            msgs.append("%s/items.txt: %s is against the specification `%s`, and there is no %s/%s.rs"
                        % (OPS, parts[0], parts[3], SPECS, parts[3]))
        (passing if parts[1] == "verifies" else rejecting).add(parts[3])
    for name in names:
        rel = "%s/%s.rs" % (SPECS, name)
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            msgs.append("%s: the gate loads a specification as a module of its name: lower-case letters, digits "
                        "and `_`, a letter first. Rename the file" % rel)
            continue
        if not CLIENT.search(read(rel)):
            msgs.append("%s declares no `pub fn client<T: TRAIT>()`. The gate calls it with the implementation: "
                        "write there the host that knows the operator by the trait alone, with what it may "
                        "conclude as assertions (see %s/scale.rs)" % (rel, SPECS))
        if name not in rejecting:
            msgs.append("no implementation of %s/items.txt is rejected against the specification `%s`. A "
                        "specification that rejects nothing has not been seen to ask for anything: add an "
                        "implementation with one thing wrong, expected `rejected`, with `//~ ERROR[...]` on the "
                        "line to blame" % (OPS, name))
        if name not in passing:
            msgs.append("OPEN: no implementation of %s/items.txt meets the specification `%s` yet "
                        "(`gpu/x gate %s FILE.rs` says whether one does)" % (OPS, name, name))
    return msgs


# ---- upstream ------------------------------------------------------------------------------

def upstream_base():
    """The commit of upstream Verus this branch sits on: the parent of the commit that added the pass."""
    first = git("log", "--format=%H", "--diff-filter=A", "--", PASS_FILE)
    if not first or not first.strip():
        return None
    base = git("rev-parse", first.strip().split("\n")[-1] + "^")
    return base.strip() if base else None


def check_upstream():
    base = upstream_base()
    if base is None:
        return ["SKIPPED upstream: no git history here"]
    allowed_changed, allowed_added = set(), []
    for line in read(UPSTREAM_FILES).split("\n"):
        line = line.split("#")[0].strip()
        if not line:
            continue
        kind, path = line.split(None, 1)
        if kind == "changes":
            allowed_changed.add(path)
        elif kind == "adds":
            allowed_added.append(path)
    msgs = []
    for line in (git("diff", "--name-status", "--no-renames", base, "HEAD", "--", "source", "dependencies",
                     "tools", "examples", ".github") or "").split("\n"):
        if not line.strip():
            continue
        status, path = line.split(None, 1)
        if status == "A":
            if not any(path == a or path.startswith(a.rstrip("/") + "/") for a in allowed_added):
                msgs.append("this branch adds %s, outside the places %s allows: move it, or add an `adds` "
                            "line there (it is then one more thing to keep through every rebase)"
                            % (path, UPSTREAM_FILES))
        elif path not in allowed_changed:
            msgs.append("this branch changes the upstream file %s, which %s does not list: every such "
                        "file costs at each rebase on a new Verus. Do without the change, or add a "
                        "`changes` line there" % (path, UPSTREAM_FILES))
    return msgs


# ---- expectations --------------------------------------------------------------------------

def check_expectations(base, allow):
    if git("rev-parse", "--git-dir") is None:
        return ["SKIPPED expectations: not a git repository"]
    if base is None:
        base = "origin/gpu" if git("rev-parse", "--verify", "-q", "origin/gpu") else "HEAD"
    if git("rev-parse", "--verify", "-q", base + "^{commit}") is None:
        return ["SKIPPED expectations: no commit `%s` here" % base]
    msgs = []
    for suite in ITEM_DIRS:
        old_text = git("show", "%s:%s/items.txt" % (base, suite))
        if old_text is None:
            continue
        new = {ident: (expected, rel) for ident, expected, rel in parse_items(read(suite + "/items.txt"))}
        for ident, expected, rel in parse_items(old_text):
            if ident in allow:
                continue
            what = None
            if ident not in new:
                what = "is gone"
            elif new[ident][0] != expected:
                what = "expected `%s` and now expects `%s`" % (expected, new[ident][0])
            elif new[ident][1] != rel:
                what = "was %s and is now %s" % (rel, new[ident][1])
            else:
                old_file = git("show", "%s:%s/%s" % (base, suite, rel))
                path = os.path.join(REPO, suite, rel)
                if old_file is not None and os.path.exists(path):
                    lost = len(MARKER.findall(old_file)) - len(MARKER.findall(open(path).read()))
                    if lost > 0:
                        what = "lost %d `//~ ERROR` marker%s" % (lost, "" if lost == 1 else "s")
            if what:
                msgs.append("%s item %s %s since %s. A test is not weakened, deleted or rewritten to make "
                            "a check pass: fix the code under test. If the expectation itself was wrong, "
                            "say why in the commit and run lint with `--allow %s`"
                            % (suite, ident, what, base, ident))
    return msgs


# ---- publication ---------------------------------------------------------------------------

# (written in pieces so that this file does not name such a path itself)
MACHINE = re.compile(r"/home" r"/[A-Za-z0-9_.-]+/|/Users" r"/[A-Za-z0-9_.-]+/|/tmp" r"/claude|\.claude" r"/projects|[A-Z]:\\\\Users\\\\")
TEXT_SUFFIXES = (".md", ".rs", ".py", ".sh", ".txt", ".json", ".cu", ".toml", ".lock", "")


def own_files():
    """The files of this branch that are text: tracked ones if there is git, else what is on disk."""
    listed = git("ls-files", "gpu", "source/gpu_kernel", PASS_FILE)
    if listed is not None:
        files = [l for l in listed.split("\n") if l]
    else:
        files = []
        for top in ("gpu", "source/gpu_kernel"):
            for dirpath, dirs, names in os.walk(os.path.join(REPO, top)):
                dirs[:] = [d for d in dirs if d not in (".tmp", "target", "notes-local", "__pycache__")]
                files += [os.path.relpath(os.path.join(dirpath, n), REPO) for n in names if n != "local.env"]
    return [f for f in files if os.path.splitext(f)[1] in TEXT_SUFFIXES and os.path.isfile(os.path.join(REPO, f))]


def forbidden_words():
    path = os.path.join(GPU, "local.env")
    if os.path.exists(path):
        for line in open(path):
            if line.startswith("FORBIDDEN_WORDS="):
                return [w.strip() for w in line.split("=", 1)[1].split(",") if w.strip()]
    return []


def check_publication():
    msgs = []
    words = forbidden_words()
    word_re = re.compile("|".join(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(w) for w in words), re.I) if words else None
    for rel in own_files():
        text = read(rel)
        for n, line in enumerate(text.split("\n"), 1):
            m = MACHINE.search(line)
            if m:
                msgs.append("%s:%d names a path of one machine (`%s`): this tree is public. Use a path "
                            "relative to the repository, or an environment variable" % (rel, n, m.group(0)))
            elif word_re and word_re.search(line):
                msgs.append("%s:%d has a word that gpu/local.env forbids in published files" % (rel, n))
    return msgs


# ---- docs ----------------------------------------------------------------------------------

# a backquoted word with a slash in it: a path, relative to the document, to `gpu/` or to the root
DOC_PATH = re.compile(r"`((?:\.\.?/)*[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.*{},<>-]+)+/?)`")


def doc_files():
    out = []
    for dirpath, dirs, names in os.walk(GPU):
        dirs[:] = [d for d in dirs if not (dirpath == GPU and d in ("rfcs", "notes-local"))]
        out += [os.path.join(dirpath, n) for n in names if n.endswith(".md")]
    return sorted(out)


def path_exists(doc, token):
    token = token.rstrip(".,")
    if "*" in token or "{" in token or "NAME" in token or "FILE" in token or "<" in token:
        return True  # a pattern, not one path
    if re.search(r"[A-Z]{2}|^[0-9./-]+$", token.replace("README", "").replace("AGENTS", "").replace("ASSUMPTIONS", "")
                 .replace("DISAGREEMENTS", "").replace("BENCHMARK", "").replace("REGRESSION", "")):
        return True  # `A/B` in capitals, `1/2`: not a path
    import glob
    roots = [os.path.dirname(doc), GPU, REPO, os.path.join(REPO, "source")]
    for r in roots:  # the path itself, or the beginning of a file name (a case without `.rs`)
        full = os.path.normpath(os.path.join(r, token))
        if os.path.exists(full) or (not token.endswith("/") and glob.glob(full + "[-.]*")):
            return True
    return False


def check_docs():
    msgs = []
    for doc in doc_files():
        for n, line in enumerate(open(doc, encoding="utf-8").read().split("\n"), 1):
            for token in DOC_PATH.findall(line):
                if not path_exists(doc, token):
                    msgs.append("%s:%d names `%s`, which does not exist: fix the path, or delete the "
                                "sentence if it is about something that is gone"
                                % (os.path.relpath(doc, REPO), n, token))
    return msgs


# ---- driver --------------------------------------------------------------------------------

def self_test():
    items = parse_items("# c\nA1 verifies a/x.rs\n\nA2   rejected  a/y.rs   trailing\n")
    assert items == [("A1", "verifies", "a/x.rs"), ("A2", "rejected", "a/y.rs")], items
    assert MACHINE.search("see /home" + "/someone/x") and MACHINE.search("/tmp" + "/claude-1/x")
    assert not MACHINE.search("the home directory, /homework/ and /usr/share")
    assert DOC_PATH.findall("see `gpu/lib/gpu.rs` and `../tools/lint.py`, not `launch_v` or `gpu.rs`") == [
        "gpu/lib/gpu.rs", "../tools/lint.py"]
    # (the paths below are this tool's own: the self-test must not depend on what else is in the tree)
    assert path_exists(os.path.join(GPU, "x.md"), "tools/lint.py") and path_exists(os.path.join(GPU, "x.md"), "tools/")
    assert path_exists(os.path.join(GPU, "x.md"), "tools/lint")  # the beginning of a file name
    assert not path_exists(os.path.join(GPU, "x.md"), "tools/no-such.md")
    assert path_exists(os.path.join(GPU, "x.md"), "gpu/tools/lint.py")
    assert not path_exists(os.path.join(GPU, "x.md"), "gpu/tools/no_such_file.py")
    assert path_exists(os.path.join(GPU, "x.md"), "gpu/tests/kernels/<capability>/")
    assert len(MARKER.findall("a //~ ERROR[x]\nb //~ ERROR?[y]\nc // ERROR")) == 2
    assert OBLIGATION.findall("a,  // OBL[bounds: out of bounds]\nb, // OBL [x: y]") == ["bounds"]
    assert BLAMED.findall("f(); //~ ERROR[bounds]\ng(); //~ ERROR?[values]\nh(); //~ ERROR[msg:assertion failed]") == ["bounds"]
    assert HELPER.findall('mod a;\n  pub mod b;\n#[path = "c_d.rs"]\nmod e;\n// mod f;') == [
        ("a", ""), ("b", ""), ("", "c_d"), ("e", "")]
    assert CLIENT.search("pub fn client<T: Scale>() {") and not CLIENT.search("fn client<T>() {")
    print("lint.py self-test: ok")
    return 0


def main(argv):
    base, allow, names = None, set(), []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--self-test":
            return self_test()
        if a == "--accept":
            accept(argv[i + 1], argv[i + 2:])
            return 0
        if a == "--base":
            base = argv[i + 1]
            i += 2
        elif a == "--allow":
            i += 1
            while i < len(argv) and not argv[i].startswith("-"):
                allow.add(argv[i])
                i += 1
        elif a in ("-h", "--help"):
            sys.stdout.write(__doc__)
            return 0
        else:
            names.append(a)
            i += 1
    checks = [
        ("items", check_items), ("obligations", check_obligations), ("records", check_records),
        ("trusted", check_trusted), ("specs", check_specs),
        ("upstream", check_upstream), ("expectations", lambda: check_expectations(base, allow)),
        ("publication", check_publication), ("docs", check_docs),
    ]
    unknown = [n for n in names if n not in dict(checks)]
    if unknown:
        raise SystemExit("no such check: %s (there are: %s)" % (", ".join(unknown), ", ".join(n for n, _ in checks)))
    bad = 0
    for name, fn in checks:
        if names and name not in names:
            continue
        msgs = fn()
        real = [m for m in msgs if not m.startswith(("SKIPPED", "OPEN"))]
        for m in msgs:
            print(m if m.startswith(("SKIPPED", "OPEN")) else "lint[%s]: %s" % (name, m))
        bad += len(real)
    print("---- lint: %s" % ("ok" if bad == 0 else "%d complaint%s" % (bad, "" if bad == 1 else "s")))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
