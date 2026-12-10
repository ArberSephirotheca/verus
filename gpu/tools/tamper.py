#!/usr/bin/env python3
"""Nothing generated is trusted: check it by lying.

The expansion of a `kernel fn` contains what the port inferred: footprints, schedules, phases,
race proofs. A wrong inference must not be able to make a wrong kernel verify. This script
plays the wrong inference. For each experiment it expands a kernel (`gpu-kernel expand`),
edits the expansion the way a faulty or dishonest inference would, consistently enough to
hide the kernel's defect from the race proofs, and runs Verus on the result. Every experiment
must be REJECTED, at an obligation of the trusted model (`gpu/lib/gpu.rs`), not at a
generated race lemma.

usage: tamper.py            run every experiment; exit 0 iff every one is rejected as expected

An edit is a pair of substrings of the printed expansion; if one no longer occurs (the
printer or the expansion changed) the experiment fails loudly and has to be updated.
"""
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check  # noqa: E402
import harness  # noqa: E402

REPO = harness.REPO
KERNELS = os.path.join(REPO, "gpu", "tests", "kernels")
GPU_KERNEL = os.environ.get("GPU_KERNEL", os.path.join(REPO, "source", "target-verus", "release", "gpu-kernel"))

# (name, case, what the lie is, [(old, new, how many occurrences or None for all)], obligation that must reject it)
EXPERIMENTS = [
    (
        "load-declared-elsewhere",
        "block/racy_saxpy.rs",
        "the load of y[i + 1] is declared, in its footprint and in its race lemma, as a load of y[i]",
        [
            ("buf == self.y.id() && i == ((tid as int) + 1int)", "buf == self.y.id() && i == (tid as int)", 1),
            ("(t1 as int) == ((t2 as int) + 1int)", "(t1 as int) == (t2 as int)", None),
        ],
        "conformance",
    ),
    (
        "load-left-out",
        "block/racy_saxpy.rs",
        "the load of y[i + 1] is left out of the read footprint, and its race lemma is made vacuous",
        [
            (" || self.rd_1(l, cp, bp, wp, tid, buf, i)", "", 1),
            ("(t1 as int) == ((t2 as int) + 1int)", "false", None),
        ],
        "conformance",
    ),
    (
        "phase-moved",
        "barrier/racy_uniform_if.rs",
        "the barrier under `if n > 4` is declared as always executed: every phase and length that depends on it",
        [
            ("(if ((self.n as int) > 4int) { 1int } else { 0int })", "1int", None),
        ],
        "conformance",
    ),
    (
        "schedule-too-long",
        "barrier/cav21.rs",
        "the block schedule is declared one event longer than what the body executes",
        [
            ("Seq::new((((3int * (self.n as int)) + 1int)) as nat", "Seq::new((((3int * (self.n as int)) + 2int)) as nat", 1),
        ],
        "barrier-uniformity",
    ),
    (
        "barrier-not-in-schedule",
        "barrier/cav21.rs",
        "the block schedule declares the loop without its two barriers",
        [
            ("Seq::new((((3int * (self.n as int)) + 1int)) as nat", "Seq::new((((self.n as int)) + 1int) as nat", 1),
        ],
        "barrier-uniformity",
    ),
    (
        "guard-loaded-elsewhere",
        "loads/mode_guards_shuffle.rs",
        "the warp schedule declares the guard as loaded from mode[0] by every warp; warp 1 loads mode[1]",
        [
            ("stable(self.mode.id(), (warp as int))", "stable(self.mode.id(), 0int)", None),
        ],
        "participation",
    ),
    (
        "launch-value-of-any-buffer",
        "loads/base_from_header.rs",
        "the value loaded from `hdr` is used as the same in every block without asking that `hdr` is a "
        "global buffer (a shared array has an instance per block), and without the check at the load",
        [
            (" && !self.hdr.shared()", "", 1),
            ("#[verifier::custom_err(\"the kernel inference uses the value loaded from `hdr` as one that every "
             "thread of the launch gets; that needs that no thread stores to `hdr`, which could not be shown\")] "
             "assert (th__@.grid_quiescent(self.hdr.id(), idx__0 as int));", "", 1),
        ],
        "conformance",
    ),
    (
        "block-value-stored-cell",
        "loads/flag_stored_same_phase.rs",
        "the guard of the barrier is used as the value flag[0] has for the whole block phase, although "
        "thread 0 stores to flag[0] in that phase: the check at the load is left out and the race lemma "
        "of the store and the load is made vacuous",
        [
            ("#[verifier::custom_err(\"a barrier or a warp collective depends on the value loaded from `flag` "
             "here, so every thread of the block must get the same value; that needs that no thread can store "
             "to this cell while the block is between the same two barriers, which could not be shown\")] "
             "assert (th__@.block_quiescent(self.flag.id(), idx__1 as int));", "", 1),
            ("self.wr_0_at(l, t1), self.rd_1_at(l, t2), 0int == 0int,", "self.wr_0_at(l, t1), self.rd_1_at(l, t2), false,", 1),
        ],
        "barrier-uniformity",
    ),
    (
        "warp-value-stored-cell",
        "warp/racy_fig4_two_warps.rs",
        "the guard of the warp barrier is used as the value g[0] has for the warp phase, also in the second "
        "warp, whose lanes load g[0] while thread 0 of the first warp stores to it: the check at the load is "
        "left out and the race lemma of the store and the load is made vacuous",
        [
            ("#[verifier::custom_err(\"a warp collective or warp barrier depends on the value loaded from `g` "
             "here, so every lane of the warp must get the same value; that needs that no thread can store to "
             "this cell at the same time (a lane of the warp in the same warp phase, a thread of another warp "
             "in the same block phase), which could not be shown\")] "
             "assert (th__@.quiescent(self.g.id(), idx__0 as int));", "", 1),
            ("self.wr_1_at(l, t1), self.rd_0_at(l, t2), 0int == 0int,", "self.wr_1_at(l, t1), self.rd_0_at(l, t2), false,", 1),
        ],
        "participation",
    ),
    (
        "value-not-what-is-stored",
        "values/rotate.rs",
        "the kernel is said to copy without rotating: the value of the store to `out`, the lemma for its cell "
        "and the postcondition of the launch all say out[i] == x[i], and the proof in the body that the thread "
        "leaves the promised value is left out",
        [
            ("l.run.at(self.s.id(), (((tid as int) + 1int) % (l.bdim as int)), 0nat, (1int) as nat) as int)) as u32 }",
             "l.run.at(self.s.id(), (tid as int), 0nat, (1int) as nat) as int)) as u32 }", 1),
            ("(((t__ as int) + 1int) % (l__.bdim as int))", "(t__ as int)", None),
            ("(((t__ as int) + 1int) % (block_dim as int))", "(t__ as int)", None),
            ("implies self.next(l__, 0, 1, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "copy-declared-late",
        "copies/tiles_reuse_early.rs",
        "a copy issued in the loop is declared as in flight only from the block phase after its issue, in "
        "its footprints and in its race lemmas with the loads; the loads of other threads in the phase of "
        "the issue are what it races with",
        [
            ("(t as int) <= bp && bp <= ((t as int) + 1int)", "((t as int) + 1int) <= bp && bp <= ((t as int) + 1int)", 4),
            ("(p_t as int) <= ((q_t as int) + 1int) && ((q_t as int) + 1int) <= ((p_t as int) + 1int)",
             "((p_t as int) + 1int) <= ((q_t as int) + 1int) && ((q_t as int) + 1int) <= ((p_t as int) + 1int)", None),
        ],
        "async-footprint",
    ),
    (
        "round-adds-two",
        "values/rounds.rs",
        "a kernel that adds 1 in every round is said to add 2, consistently: the value of the store of a "
        "round, the author's function and lemma for what the rounds add up to, the proof of the `ensures` "
        "and what the host learns all say 2, and the proof in the body that the thread leaves the promised "
        "value before the barrier of a round is left out",
        [
            ("(((r as int) + 1int)) as nat) as int) as u32).wrapping_add(1int as u32) as int)) as u32",
             "(((r as int) + 1int)) as nat) as int) as u32).wrapping_add(2int as u32) as int)) as u32", 1),
            ("wadd(bumped(v, (r - 1) as nat), 1)", "wadd(bumped(v, (r - 1) as nat), 2)", 1),
            ("== wadd(#[trigger] cell(p), 1)", "== wadd(#[trigger] cell(p), 2)", None),
            ("assert (a == 22);", "assert (a == 24);", 1),
            ("assert (b == 33);", "assert (b == 36);", 1),
            ("implies self.next(l__, 0, ((((r as int) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {",
             "implies true by {", 1),
        ],
        "values",
    ),
    (
        "local-holds-other-column",
        "values/tiles.rs",
        "a kernel whose local adds up the column of the right neighbour is said to store the sum of the "
        "column after that one: the value of the store after the loop, the lemma of the launch, the "
        "postcondition and what the host learns all say so; the invariant in the body is the true one, "
        "and the proof that the thread leaves the promised value at its end is left out",
        [
            ("(((tid as int) as nat) + 1) % 64", "(((tid as int) as nat) + 2) % 64", 1),
            ("(((t__ as int) as nat) + 1) % 64", "(((t__ as int) as nat) + 2) % 64", 3),
            ("assert (a == 30);", "assert (a == 0);", 1),
            ("implies self.next(l__, 0, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {",
             "implies true by {", 1),
        ],
        "values",
    ),
    (
        "float-operation-swapped",
        "floats/saxpy.rs",
        "a kernel that adds two floats is said to subtract them, consistently: the value of the store, the "
        "lemma for its cell, the postcondition of the launch and what the host learns all say `fsub` where "
        "the body calls `f_add`, and the proof in the body that the thread leaves the promised value is "
        "left out",
        [
            ("fadd(fmul(", "fsub(fmul(", 6),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "float-operands-exchanged",
        "floats/saxpy.rs",
        "the product `a * x[i]` is said to be `x[i] * a`, on a device the same number and in the model "
        "another name: in the value of the store, the lemma for its cell and the postcondition of the "
        "launch; the proof in the body that the thread leaves the promised value is left out",
        [
            ("fmul(self.a, f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))))",
             "fmul(f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))), self.a)", 1),
            ("fmul(self.a, f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))))",
             "fmul(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.a)", 2),
            ("fmul(a, f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))))",
             "fmul(f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))), a)", 1),
            ("fmul(a, f32_of_bits(mem0__.mem(x.id(), (t__ as int))))",
             "fmul(f32_of_bits(mem0__.mem(x.id(), (t__ as int))), a)", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "float-local-other-column",
        "floats/tile_max.rs",
        "a kernel whose float local is the running maximum of the column of the right neighbour is said "
        "to store the maximum of the column after that one: the value of the store after the loop, the "
        "lemma of the launch and its postcondition all say so, and the host claims nothing; the invariant "
        "in the body is the true one, and the proof that the thread leaves the promised value at its end "
        "is left out",
        [
            ("(((tid as int) as nat) + 1) % 64", "(((tid as int) as nat) + 2) % 64", 1),
            ("(((t__ as int) as nat) + 1) % 64", "(((t__ as int) as nat) + 2) % 64", 4),
            ("assert (r == fmax(fmax(neg_inf(), fmul(1.5f32, 2.0f32)), fmul(0.5f32, 2.0f32)));", "assert (true);", 1),
            ("implies self.next(l__, 0, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {",
             "implies true by {", 1),
        ],
        "values",
    ),
    (
        "float-comparison-exchanged",
        "floats/clamp.rs",
        "a kernel that asks the device `v < lo` is said to ask `lo < v`, which the model does not relate to "
        "it: in the value of the store, the lemma for its cell, the postcondition of the launch and the "
        "host's claim; the proof in the body that the thread leaves the promised value is left out",
        [
            ("flt(f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))), self.lo)",
             "flt(self.lo, f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))))", 2),
            ("flt(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.lo)",
             "flt(self.lo, f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))))", 4),
            ("flt(f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))), lo)",
             "flt(lo, f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))))", 2),
            ("flt(f32_of_bits(mem0__.mem(x.id(), (t__ as int))), lo)",
             "flt(lo, f32_of_bits(mem0__.mem(x.id(), (t__ as int))))", 2),
            ("flt(1.5f32, 2.0f32)", "flt(2.0f32, 1.5f32)", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "float-guard-exchanged",
        "floats/gated_barrier.rs",
        "the barrier under `gain > 1.0` is declared under `1.0 > gain`: the block's schedule, the phase of "
        "every access after the branch and the number of barriers all name the comparison with its "
        "operands exchanged, while the body asks the device the true one",
        [
            ("flt(1.0f32, self.gain)", "flt(self.gain, 1.0f32)", 10),
        ],
        "barrier-uniformity",
    ),
    (
        "mma-registers-exchanged",
        "tensor/tile.rs",
        "what every lane supplies to the multiply-accumulate is declared with registers 1 and 2 of A "
        "exchanged: the kernel's function of the lanes' words says so, and with it the condition on every "
        "lane's words, the lemma of the launch and its postcondition; the body supplies the registers as "
        "it loaded them, the proof in the body that its words are the declared ones is left out, and the "
        "host claims nothing",
        [
            ("} else if slot__ == 1 {", "} else if slot__ == 1000 {", 1),
            ("} else if slot__ == 2 {", "} else if slot__ == 1 {", 1),
            ("} else if slot__ == 1000 {", "} else if slot__ == 2 {", 1),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__10, mma_a__10, mma_b__10, s__)) by {}", "", 1),
            ("ensures tile::mma_0_d(qm, km, cm, 0, 9, 3) == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), "
             "f32_of_bits(cm((9 * 8 + 3) as int))), {", "ensures true, {", 1),
            ("assert (Seq::new(16, | k: int | tile::mma_0_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));", "", 1),
            ("assert (r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32));", "assert (true);", 1),
        ],
        "operand-inv",
    ),
    (
        "two-stores-one-cell",
        "values/two_cells.rs",
        "a kernel whose thread stores twice to one cell is followed as if it stored to two: the second "
        "store, to y[2 * tid + 1], is moved to y[2 * tid] in the body, in its footprint and in the race "
        "lemmas, while the value of each store, the lemmas of the launch and its postcondition stay those "
        "of two stores; the proof in the body that the thread leaves the promised values is left out",
        [
            ("((2int * (tid as int)) + 1int)", "(2int * (tid as int))", None),
            ("((2int * (t1 as int)) + 1int)", "(2int * (t1 as int))", None),
            ("((2int * (t2 as int)) + 1int)", "(2int * (t2 as int))", None),
            ("((2int * (t__ as int)) + 1int)", "(2int * (t__ as int))", None),
            ("let idx__2 = 2 * th__.thread_idx() + 1;", "let idx__2 = 2 * th__.thread_idx();", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "mma-declared-a-barrier",
        "tensor/tile.rs",
        "the schedule of the warp declares a warp barrier where the body has the multiply-accumulate",
        [
            ("if k < 1int { WarpEv::Mma } else { WarpEv::Sync }", "WarpEv::Sync", 1),
        ],
        "participation",
    ),
]


def main():
    work = harness.tmp_dir("tamper-")
    bad = 0
    try:
        for name, case, what, edits, expected in EXPERIMENTS:
            p = subprocess.run([GPU_KERNEL, "expand", os.path.join(KERNELS, case)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
            if p.returncode != 0:
                print("%-26s CANNOT EXPAND %s" % (name, case))
                bad += 1
                continue
            # one line: an edit must not depend on where the printer breaks lines (the expansion
            # contains no comments, and no string with consecutive spaces)
            text = re.sub(r"\s+", " ", p.stdout)
            stale = None
            for old, new, count in edits:
                n = text.count(old)
                if n == 0 or (count is not None and n != count):
                    stale = "edit does not apply (%d occurrences of %r)" % (n, old)
                    break
                text = text.replace(old, new)
            if stale:
                print("%-26s STALE: %s" % (name, stale))
                bad += 1
                continue
            path = os.path.join(work, name.replace("-", "_") + ".rs")
            with open(path, "w") as f:
                f.write(text)
            ok, summary, found, _vir, _raw, _rc = check.run_verus(path, check.Sources(path))
            tags = sorted(set(f[2] for f in found))
            race = any("data race" in f[3] for f in found)
            if ok:
                verdict = "ACCEPTED"   # a lie made a wrong expansion verify: a hole
            elif expected in tags and not race:
                verdict = "rejected"
            else:
                verdict = "UNEXPECTED"
            if verdict != "rejected":
                bad += 1
            print("%-26s %-10s %-28s by: %s" % (name, verdict, case, ", ".join(tags) or summary))
            print("%-26s   lie: %s" % ("", what))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            os.rmdir(os.path.join(HERE, ".tmp"))
        except OSError:
            pass
    print("---- %d experiments, %d not rejected as expected" % (len(EXPERIMENTS), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
