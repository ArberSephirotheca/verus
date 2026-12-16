#!/usr/bin/env python3
"""Full participation, on the PTX that a compiler made.

usage: ptx.py FILE.ptx      (gpu/tools/device.py runs it on every program)

Verus proves for the source that every lane of a warp reaches the same warp operation, and every
thread of a block the same barrier. A compiler may undo that: it may copy the operation into the
two arms of a branch on the lane. This looks at each entry of the PTX and refuses it unless every
collective operation is at a place where no branch that can go two ways in one warp (in one block,
for a barrier) decides whether it is reached.

The analysis runs forward along the control flow. At each place it knows of a register whether it has
one value in the block, one in each warp, or neither (SAME, WARPS, LANES). What is set under a branch
that can go two ways is at least as varying as that branch, since after it some threads have the value
and some have not. It is conservative, and it refuses what it does not know: an instruction that is not
listed below, a statement that it cannot read, a call, a loop without an end.
"""
import re
import sys

BLOCK = re.compile(r"bar\.sync$")
WARP = re.compile(r"(bar\.warp\.sync|shfl\.sync\.(idx|bfly)\.b32|mma\.sync\.[\w.]+)$")
END = re.compile(r"(bra|ret|exit|trap)\b")
SILENT = re.compile(r"(st|cp)\.")  # sets no register
# sets a register, to a function of the operands that are written
PLAIN = re.compile(r"(abs|add|and|bfe|bfi|clz|cvt|cvta|div|ex2|fma|lg2|mad|max|min|mov|mul|neg|not|or|popc|rem|selp"
                   r"|setp|shf|shl|shr|sqrt|sub|xor)\.")
# memory that all threads of a block see: of a program without races, threads that load one cell at
# one place get one value. Any other load may be from the memory of the thread.
SEEN = re.compile(r"ld\.(volatile\.)?(global|shared|param|const)\.")
LOAD = re.compile(r"ld\.")
REGISTER = re.compile(r"%((p|rs|r|rd|rq|h|f|fd)\d+|SPL?)$")
SPECIAL = re.compile(r"%(ntid|ctaid|nctaid)\.[xyz]$")  # one value in the block
SAME, WARPS, LANES = 0, 1, 2  # one value in the block; one in each warp; any


class Refused(Exception):
    pass


def split(s):
    """(the register that the statement is under or None, the rest)"""
    m = re.fullmatch(r"(?:@!?(%\w+) )?(.*)", s)
    return m.groups()


def functions(text):
    """(is an entry, name, statements) of every function with a body; a statement is (label) or text."""
    text = re.sub(r"//[^\n]*", "", text)
    for m in re.finditer(r"\.(entry|func)\b([^;{]*?)\{", text):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        head = re.sub(r"^\s*\([^)]*\)", "", m.group(2))
        name = re.match(r"\s*([\w$.]+)", head).group(1)
        yield m.group(1) == "entry", name, statements(text[m.end():i - 1])


def statements(body):
    out = []
    for part in re.split(r"(?<=;)|(?<=:)(?=\s)", re.sub(r"^\s*\.(reg|local|param)[^;]*;", "", body, flags=re.M)):
        part = " ".join(part.split()).rstrip(";").strip()
        while part.startswith(("{", "}")):
            part = part[1:].strip()
        if part:
            out.append(part)
    return out


class Entry:
    def __init__(self, name, code):
        self.name, self.blocks, self.label = name, [[]], {}
        for s in code:
            m = re.fullmatch(r"([$\w]+):", s)
            if m:
                if self.blocks[-1]:
                    self.blocks.append([])
                self.label[m.group(1)] = len(self.blocks) - 1
            elif s.startswith("."):
                if not s.startswith(".pragma "):
                    raise Refused("`%s`: not known to this check" % s[:80])
            else:
                guard, op = split(s)
                if END.match(op):
                    if guard and not re.match(r"bra ", op):
                        raise Refused("`%s` under a predicate" % op)
                elif not any(k.match(op.split()[0]) for k in (BLOCK, WARP, SILENT, PLAIN, SEEN, LOAD)):
                    raise Refused("`%s`: not known to this check" % op[:80])
                self.blocks[-1].append(s)
                if END.match(op):
                    self.blocks.append([])
        if not self.blocks[-1]:
            self.blocks[-1].append("ret")
        self.next = [self.successors(i) for i in range(len(self.blocks))]
        ends = {i for i, to in enumerate(self.next) if not to}
        while True:
            more = {i for i, to in enumerate(self.next) if i not in ends and ends & set(to)}
            if not more:
                break
            ends |= more
        if len(ends) < len(self.blocks):
            raise Refused("a loop without an end")
        self.depends = self.control_dependence()

    def successors(self, i):
        after = [i + 1] if i + 1 < len(self.blocks) else []
        guard, op = split(self.blocks[i][-1]) if self.blocks[i] else (None, "")
        if not END.match(op):
            return after
        if not op.startswith("bra"):
            return []
        to = re.fullmatch(r"bra(?:\.uni)? ([$\w]+)", op)
        if not to:
            raise Refused("`%s`: not known to this check" % op)
        return [self.label[to.group(1)]] + (after if guard else [])

    def control_dependence(self):
        """For each block the set of blocks whose branch decides whether it is reached."""
        n, full = len(self.blocks), set(range(len(self.blocks)))
        post = [{i} if not self.next[i] else set(full) for i in range(n)]
        changed = True
        while changed:
            changed = False
            for i in reversed(range(n)):
                if self.next[i]:
                    new = {i} | set.intersection(*(post[j] for j in self.next[i]))
                    if new != post[i]:
                        post[i], changed = new, True
        direct = [set() for _ in range(n)]
        for a in range(n):
            if len(self.next[a]) > 1:
                for s in self.next[a]:
                    for b in post[s]:
                        if b == a or b not in post[a]:
                            direct[b].add(a)
        changed = True
        while changed:
            changed = False
            for b in range(n):
                more = direct[b].union(*(direct[a] for a in direct[b]))
                if more != direct[b]:
                    direct[b], changed = more, True
        return direct

    def branch_level(self, i):
        guard, _ = split(self.blocks[i][-1])
        return self.value(guard, self.out[i]) if guard else SAME

    def around(self, i):
        """How varying the conditions are that decide whether block `i` is reached."""
        return max([self.branch_level(a) for a in self.depends[i]], default=SAME)

    def check(self):
        """The number of collective operations, if each is reached by all that it needs."""
        n = len(self.blocks)
        before = [[a for a in range(n) if b in self.next[a]] for b in range(n)]
        self.out, changed = [{} for _ in range(n)], True  # register -> (level, is it the thread index)
        while changed:
            changed = False
            for i, block in enumerate(self.blocks):
                reg = {}
                for a in before[i]:
                    for r, (level, tid) in self.out[a].items():
                        known = reg.get(r)
                        reg[r] = (max(level, known[0]), tid and known[1]) if known else (level, tid)
                around = self.around(i)
                for s in block:
                    for r, level, tid in list(self.transfer(s, reg)):
                        reg[r] = (max(level, around), tid)
                for r, (level, tid) in self.out[i].items():  # levels only rise, so this ends
                    new = reg.get(r, (SAME, tid))
                    reg[r] = (max(level, new[0]), tid and new[1])
                if reg != self.out[i]:
                    self.out[i], changed = reg, True
        count = 0
        for i, block in enumerate(self.blocks):
            if len(self.next[i]) > 1 and split(block[-1])[0] not in self.out[i]:
                raise Refused("a branch on a register that nothing sets: `%s`" % block[-1])
            for s in block:
                guard, op = split(s)
                name = op.split()[0]
                need = SAME if BLOCK.match(name) else WARPS if WARP.match(name) else None
                if need is None:
                    continue
                count += 1
                if guard:
                    raise Refused("`%s` under a predicate" % op.split()[0])
                if self.around(i) > need:
                    raise Refused("`%s` is reached under a condition that can differ between the threads that "
                                  "have to reach it together" % op)
        return count

    def transfer(self, s, reg):
        """(register, level, is it the thread index) for each register that the statement sets."""
        guard, s = split(s)
        op, _, rest = s.partition(" ")
        if END.match(op) or SILENT.match(op) or op in ("bar.sync", "bar.warp.sync"):
            return
        m = re.fullmatch(r"(?:\{([^{}]*)\}|(%\w+)(?:\|(%\w+))?)\s*,(.*)", rest)
        to = m and ([r.strip() for r in m.group(1).split(",")] if m.group(1) else [r for r in m.group(2, 3) if r])
        if not m or not all(r == "_" or REGISTER.match(r) for r in to):
            raise Refused("`%s`: not known to this check" % s)
        args = [a.strip() for a in m.group(4).split(",")]
        level = max([self.value(r, reg) for r in re.findall(r"%[\w.]+", m.group(4))], default=SAME)
        if op == "shfl.sync.idx.b32":  # one value in the warp, if all lanes ask the same lane
            level = WARPS if args[1].isdigit() or self.value(args[1], reg) < LANES else LANES
        elif WARP.match(op) or (LOAD.match(op) and not SEEN.match(op)):
            level = LANES
        elif self.is_tid(args[0], reg) and len(args) == 2 and args[1].isdigit():
            k = int(args[1])
            if (op in ("shr.u32", "shr.s32") and k >= 5  # tid / 32
                    or re.fullmatch(r"setp\.(lt|ge)\.[us]32", op) and k % 32 == 0  # tid < 32 * n
                    or re.fullmatch(r"setp\.(gt|le)\.[us]32", op) and k % 32 == 31):  # tid > 32 * n - 1
                level = WARPS
        tid = op in ("mov.u32", "mov.b32") and self.is_tid(m.group(4).strip(), reg)
        for r in to:
            if r != "_":
                if guard:  # the old value may stay
                    yield r, max(LANES, level), False
                else:
                    yield r, level, tid

    @staticmethod
    def is_tid(r, reg):
        return r == "%tid.x" or reg.get(r, (SAME, False))[1]

    @staticmethod
    def value(r, reg):
        if REGISTER.match(r):
            return reg.get(r, (SAME, False))[0]
        return SAME if SPECIAL.match(r) else LANES


def check(text):
    """{entry: number of collective operations}; raises Refused with the entry's name."""
    missing = re.findall(r"no_device_code_for_(\w+)", text)
    if missing:
        raise Refused("the program needs device code that does not exist yet: " + ", ".join(sorted(set(missing))))
    found = {}
    for entry, name, code in functions(text):
        if entry:
            try:
                found[name] = Entry(name, code).check()
            except Refused as e:
                raise Refused("kernel `%s`: %s" % (name, e)) from None
    return found


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        try:
            for n, c in check(f.read()).items():
                print("%s: %d collective operations, each reached by all" % (n, c))
        except Refused as e:
            print("REFUSED: %s" % e)
            sys.exit(1)
