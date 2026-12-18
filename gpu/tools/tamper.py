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

# tensor/looped.rs: what the loop keeps of element %d of the register of its accumulator.
INV = ("d@ [%d] == (Self::mma_0_acc(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), "
       "| i__: int | (th__@.launch.run.grid().stable(self.kt.id(), i__)), (i as int), (((th__@.tid as int)) as nat), %d)), ")
# tensor/looped.rs: the proof in the body that the thread leaves, in the cells it stores to, the values the
# kernel promises.
LEAVES = ("assert forall | buf__: nat, i__: int, q__: nat | #[trigger] self.wr(l__, 0, 0, q__, t__, buf__, i__) implies "
          "self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by { assert forall | t2__: nat, q2__: nat | t2__ < "
          "l__.bdim && #[trigger] self.wr(l__, 0, 0, q2__, t2__, buf__, i__) implies self.mine(l__, t2__, 0, buf__, i__, "
          "th__.leaves(buf__, i__),) by { if t2__ != t__ { self.race_free(l__, t__, 0, 0, q__, t2__, 0, 0, q2__, buf__, i__); } } }")

# The same proof for a block phase that is not the first.
LEAVES_IN = ("assert forall | buf__: nat, i__: int, q__: nat | #[trigger] self.wr(l__, 0, PHASE, q__, t__, buf__, i__) implies "
             "self.next(l__, 0, PHASE, buf__, i__, th__.leaves(buf__, i__),) by { assert forall | t2__: nat, q2__: nat | t2__ < "
             "l__.bdim && #[trigger] self.wr(l__, 0, PHASE, q2__, t2__, buf__, i__) implies self.mine(l__, t2__, PHASE, buf__, i__, "
             "th__.leaves(buf__, i__),) by { if t2__ != t__ { self.race_free(l__, t__, 0, PHASE, q__, t2__, 0, PHASE, q2__, buf__, i__); } } }")
assert LEAVES_IN.replace("PHASE", "0") == LEAVES

# bf16/, tensor/two_products.rs: a pair of two 16-bit elements with its elements exchanged, defined
# next to the host, and the element that shares a cell with element `k`.
PACK16X = "pub open spec fn pack16x(lo: u32, hi: u32) -> u32 { pack16(hi, lo) } pub fn host() {"
OTHER_OF_PAIR = "k + 1 - 2 * (k % 2)"

# (name, case, what the lie is, [(old, new, how many occurrences or None for all)], obligation that must reject it)
def tile_cell(tid, off, tile):
    """tensor/tile_rounds_same_tile.rs: a cell of `q` in the fragment of thread `tid`, of tile 0 or of tile `tile`."""
    base = "(8int * ((%s as int) / 4int))" % tid
    if tile:
        base = "((128int * (%s as int)) + %s)" % (tile, base)
    text = "(%s + ((%s as int) %% 4int))" % (base, tid)
    return "(%s + %dint)" % (text, off) if off else text


def copied_cell(tid, k):
    """tensor/tile_rounds_same_tile.rs: cell `k` of the four that the copy of thread `tid` fills, and takes."""
    return "(4int * (%s as int))" % tid if k == 0 else "((4int * (%s as int)) + %dint)" % (tid, k)


# What the local `m1` of thread `tid__` holds at the head of round `v__`, as an expansion says it.
RUNNING_MAX = "(Self::m1_at(q, kt, vt, (v__ as int), (((tid__ as int)) as nat)))"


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
            ("l.run.at(self.s.id(), (((tid as int) + 1int) % (l.bdim as int)), 0nat, (1int) as nat) }",
             "l.run.at(self.s.id(), (tid as int), 0nat, (1int) as nat) }", 1),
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
        "zero-fill-leaves-a-one",
        "copies/zero_fill.rs",
        "a copy that takes nothing is said to leave a one where the model has a zero, consistently: the value "
        "of the copy, the lemma for the cell of `out` and the postcondition of the launch all say 1, and the "
        "proofs in the body of what the copy carries and that the thread leaves the promised value are left out",
        [
            ("as int) } else { 0int })) as u32", "as int) } else { 1int })) as u32", None),
            ("assert ((c__0@ as int) == (if", "assert (true || (c__0@ as int) == (if", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "sixteen-bytes-one-cell",
        "copies/sixteen.rs",
        "a copy of 16 bytes is declared as a copy of its first cell, four times: the footprints of its four "
        "stores and its four loads, and their race lemmas, all name the cell at the multiple of four",
        [
            ("((4int * (tid as int)) + 1int)", "(4int * (tid as int))", None),
            ("((4int * (tid as int)) + 2int)", "(4int * (tid as int))", None),
            ("((4int * (tid as int)) + 3int)", "(4int * (tid as int))", None),
            ("((4int * (t1 as int)) + 1int)", "(4int * (t1 as int))", None),
            ("((4int * (t1 as int)) + 2int)", "(4int * (t1 as int))", None),
            ("((4int * (t1 as int)) + 3int)", "(4int * (t1 as int))", None),
            ("((4int * (t2 as int)) + 1int)", "(4int * (t2 as int))", None),
            ("((4int * (t2 as int)) + 2int)", "(4int * (t2 as int))", None),
            ("((4int * (t2 as int)) + 3int)", "(4int * (t2 as int))", None),
        ],
        "async-footprint",
    ),
    (
        "fetch-loop-second-round-left-out",
        "copies/fetch_loop_shared_rows.rs",
        "of a loop that issues two copies per thread, to the rows t and t + 1 of thread t, only the copies "
        "of the first iteration are declared: the footprints of the eight sites take the loop to have one "
        "iteration, so no two threads are declared at one cell, and the body no longer claims that each "
        "copy it issues is one of its site",
        [
            ("0int <= r && r < 2int", "0int <= r && r < 1int", 8),
        ] + [
            ("assert (self.%s_%d_at(th__@.launch, th__@.tid, r as int));" % (("wr", "rd")[k % 2], k), "assert (true);", 1)
            for k in range(8)
        ],
        "async-footprint",
    ),
    (
        "nested-copy-asks-nothing",
        "copies/fetch_nested_same_group.rs",
        "in two nested loops a copy of 16 bytes is issued through a function of the expansion that repeats "
        "the model's preconditions; the function no longer asks that the four cells are clear of the "
        "thread's copies in flight, so the second copy to the same cells passes at its call, and the "
        "function's own call of the model's rule does not",
        [
            ("old(th__).clear_of_flights(dst.id(), i + %d, src.id(), j + %d)," % (k, k), "true,", 1)
            for k in range(4)
        ],
        "async-in-flight",
    ),
    (
        "ahead-copy-declared-late",
        "copies/fetch_ahead_refill_early.rs",
        "in a fetch that runs ahead of the work, the keys of the next tile are issued one barrier too "
        "early, while other threads still load the keys of this tile; the copies are declared as in "
        "flight only from the block phase after their issue, in their footprints and in their race "
        "lemmas, and the function of the expansion through which the stretch of the iteration issues "
        "them no longer asks that the phase of the issue declares them",
        [
            ("&& ((4int * (t as int)) + 1int) <= bp && bp <= (if (((t as int) + 1int) < (self.n as int)) "
             "{ ((4int * (t as int)) + 4int) }",
             "&& ((4int * (t as int)) + 2int) <= bp && bp <= (if (((t as int) + 1int) < (self.n as int)) "
             "{ ((4int * (t as int)) + 4int) }", 8),
            ("((4int * (p_t as int)) + 1int) <= ", "((4int * (p_t as int)) + 2int) <= ", None),
            ("}) && ((4int * (q_t as int)) + 1int) <= (if (((p_t as int) + 1int) < (self.n as int)) "
             "{ ((4int * (p_t as int)) + 4int) }",
             "}) && ((4int * (q_t as int)) + 2int) <= (if (((p_t as int) + 1int) < (self.n as int)) "
             "{ ((4int * (p_t as int)) + 4int) }", None),
        ] + [
            ("old(th__).declares(old(th__)@.bphase, dst.id(), i + %d, src.id(), j + %d)," % (k, k), "true,", 1)
            for k in range(4)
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
    (
        "mma-register-misplaced",
        "tensor/looped.rs",
        "the register of an accumulator in a loop is declared to hold, after an iteration, the lane's "
        "elements of the result in the reverse order: the kernel's function of the register says so, and "
        "with it what every lane supplies as C in the next iteration and what the launch stores; the "
        "invariant of the loop on the register and the proofs in the body are left out, and the host "
        "claims nothing",
        [
            ("mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__))",
             "mma_row(tid__ % 32, (3 - e__) as nat), mma_col(tid__ % 32, (3 - e__) as nat))", 1),
            (INV % (0, 0), "", 1),
            (INV % (1, 1), "", 1),
            (INV % (2, 2), "", 1),
            (INV % (3, 3), "", 1),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__7, mma_a__7, mma_b__7, s__)) by {}", "", 1),
            (LEAVES, "", 1),
            ("ensures rounds::mma_0_acc(qm, km, n as int, 5, 3) == after(qm, km, n),", "ensures true,", 1),
            ("assert (r == after(qm, km, 4));", "assert (true);", 1),
        ],
        "operand-inv",
    ),
    (
        "mma-rounds-miscounted",
        "tensor/looped.rs",
        "a loop of four multiply-accumulates is followed as one of five: what the launch stores, its "
        "lemmas and its postcondition are the register after five rounds, and the host claims five; the "
        "body no longer claims that the thread leaves the promised values",
        [
            ("4int, (((", "5int, (((", 20),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
            ("element_9_3(qm, km, 4);", "element_9_3(qm, km, 5);", 1),
            ("assert (r == after(qm, km, 4));", "assert (r == after(qm, km, 5));", 1),
        ],
        "values",
    ),
    (
        "mma-staged-by-another",
        "tensor/staged.rs",
        "the register that a lane loads from shared memory is declared as what the lane itself stored "
        "there in the phase before, not what the thread of that cell stored: the kernel's function of "
        "the lanes' words says so, and with it the condition on every lane's words, the lemma of the "
        "launch and its postcondition; the proofs in the body (that the cell has its value from that "
        "store, that the lane's words are the declared ones) are left out, and the host claims nothing",
        [
            ("if slot__ == 0 { q(((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int))) }",
             "if slot__ == 0 { q(((8int * ((31int - (tid__ as int)) / 4int)) + ((31int - (tid__ as int)) % 4int))) }",
             1),
            ("assert (0 <= (31int - (th__@.tid as int)) && self.wr_1(mma_l__12, 0, (0int) as nat, 0, ((31int - (th__@.tid "
             "as int))) as nat, self.sq.id(), (31int - (th__@.tid as int))));", "assert (true);", 1),
            ("self.held_1(mma_l__12, ((31int - (th__@.tid as int))) as nat, (0int) as nat, (31int - (th__@.tid as int)));",
             "", 1),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__12, mma_a__12, mma_b__12, s__)) by {}", "", 1),
            ("ensures staged::mma_0_d(qm, km, cm, 0, 1, 3) == mma_bf16_elem(1, 3, row(qm, 0, 1), row(km, 0, 3), "
             "f32_of_bits(cm((1 * 8 + 3) as int)),), {", "ensures true, {", 1),
            ("assert (Seq::new(16, | k: int | staged::mma_0_a(qm, km, cm, 0, 1, k)) =~= row(qm, 0, 1));", "", 1),
            ("assert (r == mma_bf16_elem(1, 3, row(qm, 0, 1), row(km, 0, 3), 3.0f32));", "assert (true);", 1),
        ],
        "operand-inv",
    ),
    (
        "mma-tile-zeros-as-ones",
        "tensor/tile_copied.rs",
        "a row of the tile that the copies did not read (source size 0) is declared to hold ones, not "
        "zeros, in the second register of A: the kernel's function of the lanes' words says so, and with it "
        "the condition on every lane's words, the lemma of the launch and its postcondition; the proof in "
        "the body that the lane's words are the declared ones is left out, and the host claims nothing "
        "of a row of zeros",
        [
            ("{ ((8int * ((tid__ as int) / 4int)) + 64int) } else { 0int }))) as int) } else { 0int })) as u32 } "
             "else if slot__ == 2 {",
             "{ ((8int * ((tid__ as int) / 4int)) + 64int) } else { 0int }))) as int) } else { 1int })) as u32 } "
             "else if slot__ == 2 {", 1),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__11, mma_a__11, mma_b__11, s__)) by {}", "", 1),
            ("ensures tile::mma_0_d(qm, km, cm, 9, 0, 12, 3) == mma_bf16_elem(12, 3, zeros(), row(km, 0, 3), "
             "f32_of_bits(cm((12 * 8 + 3) as int)),), {", "ensures true, {", 1),
            ("assert (Seq::new(16, | k: int | tile::mma_0_a(qm, km, cm, 9, 0, 12, k)) =~= zeros());", "", 1),
            ("assert (z == mma_bf16_elem(12, 3, zeros(), row(km, 0, 3), 5.0f32));", "assert (true);", 1),
        ],
        "operand-inv",
    ),
    (
        "bf16-pair-exchanged",
        "bf16/packed_output.rs",
        "the word that a thread stores is said to hold its two BF16 elements the other way round, in what "
        "the store stores, the launch's postcondition and the host's claim; the body packs them as the "
        "kernel does, and its proof that the thread leaves the promised value is left out",
        [
            ("pack16(bf16_of_f32(fadd(", "pack16x(bf16_of_f32(fadd(", 4),
            ("pub fn host() {", PACK16X, 1),
            ("lemma_bf16_is_16_bits(upper); lemma_half_of_pack16(bf16_of_f32(lower), bf16_of_f32(upper));",
             "lemma_bf16_is_16_bits(lower); lemma_half_of_pack16(bf16_of_f32(upper), bf16_of_f32(lower));", 1),
            ("assert (half(w, 1) == ", "assert (half(w, 0) == ", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "bf16-half-misdeclared",
        "bf16/input.rs",
        "the float that a thread converts is said to come from the other half of the cell, in what the "
        "store stores, the launch's postcondition and the host's claim; the body takes the half the "
        "kernel takes, and its proof that the thread leaves the promised value is left out",
        [
            ("% 2int) == 0int) { half(", "% 2int) != 0int) { half(", 5),
            ("assert (half(0x4000_3f80u32, 1) == 0x4000) by (compute);",
             "assert (half(0x4000_3f80u32, 0) == 0x3f80) by (compute);", 1),
            ("f32_of_bf16(0x4000)));", "f32_of_bf16(0x3f80)));", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "mma-pair-exchanged",
        "tensor/two_products.rs",
        "the lanes are said to hand the second product their weights packed the other way round, in what "
        "every lane supplies and, through it, in the launch's postcondition and the host's proof; the "
        "body packs them as the kernel does, and its proof that its words are the declared ones is left out",
        [
            ("pack16(bf16_of_f32(fexp2(", "pack16x(bf16_of_f32(fexp2(", 4),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__19, mma_a__19, mma_b__19, s__)) by {}", "", 1),
            ("pub fn host() {", PACK16X, 1),
            ("bf16_of_f32(fexp2(score(qm, km, r, k)))", "bf16_of_f32(fexp2(score(qm, km, r, %s)))" % OTHER_OF_PAIR, 1),
            ("== bf16_of_f32(fexp2(score(qm, km, 9, k))) by { score_9(qm, km, k); }",
             "== bf16_of_f32(fexp2(score(qm, km, 9, %s))) by { score_9(qm, km, %s); }"
             % (OTHER_OF_PAIR, OTHER_OF_PAIR), 1),
        ],
        "operand-inv",
    ),
    (
        "contents-not-asked",
        "contents/entry_out_of_range.rs",
        "the launch does not ask the host for the clause of the contract about what `pt` holds, so a host "
        "whose table names a page that `kv` does not have passes the precondition of `launch`",
        [
            ("forall | l__: Launch | #![trigger Self::contract_5(l__, pt, kv, out)] !(l__.gdim == grid_dim && "
             "l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev))) || "
             "Self::contract_5(l__, pt, kv, out),", "true,", 1),
        ],
        "launch-contract",
    ),
    (
        "contents-clause-weakened",
        "contents/entry_out_of_range.rs",
        "the clause of the contract about what `pt` holds is written one page weaker than the kernel says "
        "it (`< 5`), in the contract and so in what the launch asks, so a host whose table names page 4 "
        "passes the launch; the body loads through `pt` as the kernel does",
        [
            ("0 <= i < 8 ==> (launch.run.grid().stable(pt.id(), (i) as int)) < 4",
             "0 <= i < 8 ==> (launch.run.grid().stable(pt.id(), (i) as int)) < 5", 1),
        ],
        "bounds",
    ),
    (
        "gather-through-another-row",
        "contents/gather_from_another_page.rs",
        "a gather through a page table is said to take the page of its row from the entry two rows on: "
        "the value of the store to `out`, the lemma for its cell and the postcondition of the launch all "
        "name that entry of the table, so the host's claim of the value in the other page follows; the "
        "body loads through the entry of its row, and its proof that the thread leaves the promised value "
        "is left out",
        [
            ("pub open spec fn val_2(&self, l: Launch, tid: nat) -> u32 { l.run.grid().stable(self.kv.id(), ((8int * "
             "(l.run.grid().stable(self.pt.id(), ((tid as int) / 8int)) as int))",
             "pub open spec fn val_2(&self, l: Launch, tid: nat) -> u32 { l.run.grid().stable(self.kv.id(), ((8int * "
             "(l.run.grid().stable(self.pt.id(), ((((tid as int) / 8int) + 2int) % 8int)) as int))", 1),
            ("mem0__.mem(self.pt.id(), ((t__ as int) / 8int))",
             "mem0__.mem(self.pt.id(), ((((t__ as int) / 8int) + 2int) % 8int))", 1),
            ("(*old(dev)).mem(pt.id(), ((t__ as int) / 8int))",
             "(*old(dev)).mem(pt.id(), ((((t__ as int) / 8int) + 2int) % 8int))", 1),
            ("mem0__.mem(pt.id(), ((t__ as int) / 8int))",
             "mem0__.mem(pt.id(), ((((t__ as int) / 8int) + 2int) % 8int))", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "page-of-another-block",
        "contents/shared_page_of_another_block.rs",
        "a block that loads from the page of a cache that its entry of a table names, in a kernel that "
        "stores to the cache, is said to load from the page of block 0: the value of the store to `cache`, "
        "the lemma for its cell and the postcondition of the launch all name entry 0 of the table, so the "
        "host's claim of what page 7 held follows; the body loads through the entry of its block, and its "
        "proof that the thread leaves the promised value is left out",
        [
            ("pub open spec fn val_3(&self, l: Launch, tid: nat) -> u32 { ((((l.run.at(self.cache.id(), ((tid as int) + "
             "(16int * (l.run.grid().stable(self.prompt.id(), (l.bidx as int)) as int)))",
             "pub open spec fn val_3(&self, l: Launch, tid: nat) -> u32 { ((((l.run.at(self.cache.id(), ((tid as int) + "
             "(16int * (l.run.grid().stable(self.prompt.id(), 0int) as int)))", 1),
            ("mem0__.mem(self.prompt.id(), (l__.bidx as int))", "mem0__.mem(self.prompt.id(), 0int)", 1),
            ("(*old(dev)).mem(prompt.id(), (b__ as int))", "(*old(dev)).mem(prompt.id(), 0int)", 1),
            ("mem0__.mem(prompt.id(), (b__ as int))", "mem0__.mem(prompt.id(), 0int)", 1),
            ("implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {", "implies true by {", 1),
        ],
        "values",
    ),
    (
        "copy-carries-another-tile",
        "copies/tile_sum_ahead_same_tile.rs",
        "a loop over tiles fetches tile t again where it should fetch tile t + 1; the kernel's function of "
        "what the copy of an iteration carries says a cell of tile t + 1, so that the load of the next "
        "iteration is what the author's invariant needs; what the expansion states of the copy in flight "
        "is left out, and so are the proofs that the thread leaves what the kernel promises after the "
        "waits that complete such a copy",
        [
            ("(l.run.grid().stable(self.x.id(), (if (((t as int) + 1int) < (self.n as int)) { ((tid as int) + "
             "(64int * (t as int))) } else { 0int })) as int)",
             "(l.run.grid().stable(self.x.id(), (if (((t as int) + 1int) < (self.n as int)) { (((tid as int) + "
             "(64int * (t as int))) + 64int) } else { 0int })) as int)", 1),
        ] + [
            (" && th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_3(th__@.launch, th__@.tid, %s)"
             % arg, "", count)
            for arg, count in (("((t as int) - 1int)", 1), ("(t as int)", 2), ("(((t + 1) as int) - 1int)", 1),
                               ("((self.n as int) - 1int)", 1))
        ] + [
            (LEAVES_IN.replace("PHASE", phase), "", 1)
            for phase in ("(((2int * (t as int))) as nat)", "(((2int * (self.n as int))) as nat)")
        ],
        "values",
    ),
    (
        "product-on-another-tile",
        "tensor/tile_rounds_same_tile.rs",
        "every round of a loop fetches tile 0 again and multiplies it; the kernel's function of what the copy "
        "of round r carries says a cell of tile r, and so do the kernel's lemma about any cell of the tile, the "
        "statement at each load and the words that a lane supplies to the product, so that the launch says "
        "the product on tile 0, then on tile 1; what the expansion states of the copy in flight is left out, "
        "and so is the proof that the thread leaves what the kernel promises after the wait of the round",
        [
            ("spec fn val_%d(&self, l: Launch, tid: nat, r: int) -> u32 { l.run.grid().stable(self.q.id(), %s) }"
             % (6 + 2 * k, copied_cell("tid", k)),
             "spec fn val_%d(&self, l: Launch, tid: nat, r: int) -> u32 { l.run.grid().stable(self.q.id(), "
             "((128int * r) + %s)) }" % (6 + 2 * k, copied_cell("tid", k)), 1)
            for k in range(4)
        ] + [
            ("== (l.run.grid().stable(self.q.id(), i) as int)",
             "== (l.run.grid().stable(self.q.id(), ((128int * (r as int)) + i)) as int)", 1),
        ] + [
            ("stable(self.q.id(), %s)" % tile_cell("th__@.tid", off, None),
             "stable(self.q.id(), %s)" % tile_cell("th__@.tid", off, "r"), 1)
            for off in (0, 64, 4, 68)
        ] + [
            ("q(%s)" % tile_cell("tid__", off, None), "q(%s)" % tile_cell("tid__", off, "v__"), 1)
            for off in (0, 64, 4, 68)
        ] + [
            (" && %s.flights()[(self.sq.id(), %s)].value == self.val_%d(%s@.launch, %s@.tid, (r as int))"
             % (th, copied_cell(th + "@.tid", k), 6 + 2 * k, th, th), "", count)
            for th, count in (("final(th__)", 1), ("old(th__)", 1), ("th__", 2)) for k in range(4)
        ] + [
            (LEAVES_IN.replace("PHASE", "(((2int * (r as int))) as nat)"), "", 1),
        ],
        "values",
    ),
    (
        "shuffle-states-another-lane",
        "floats/rounds_max_other_lane.rs",
        "a loop takes the maximum of a thread's value and its neighbour's by a shuffle, and the host claims "
        "the lane two away for round 0; the kernel's function of what a lane supplies to the shuffle says, of "
        "an even thread in round 0, the cell three further, so that a thread which reads its neighbour gets "
        "the cell of the lane two away from itself, as the host claims; the proofs in the body that the "
        "thread supplies what the kernel says every lane supplies are left out",
        [
            ("f32_of_bits(x(((tid__ as int) + (64int * (v__ as int)))))",
             "f32_of_bits(x(((if tid__ % 2 == 1 || v__ != 0 { tid__ as int } else { (tid__ as int) + 3 }) + (64int * (v__ as int)))))", 2),
            ("assert (shf_x__0 == (Self::shfl_0(| i__: int | (th__@.launch.run.grid().stable(self.x.id(), i__)), "
             "(r as int), (((th__@.tid as int)) as nat))));", "assert (true);", 1),
            ("assert (shf_s__0.operand_ok(shf_s__0.lane(), shf_v__0));", "assert (true);", 1),
        ],
        "operand-inv",
    ),
    (
        "weights-of-another-round",
        "tensor/head_rounds_wrong_claim.rs",
        "every round of a loop makes the weights from the scores of its own tile, and the host claims the "
        "weights on tile 0 for both rounds; the kernel's function of what a lane supplies to the product that "
        "accumulates says, of every round, the weights made of the scores of round 0, and the host's own "
        "definitions and lemma follow it; the body's proof that the lane supplies what the kernel says is "
        "left out",
        [
            ("Self::mma_0_d(q, kt, (v__ as int), ", "Self::mma_0_d(q, kt, 0int, ", 4),
            ("Self::mma_1_d(q, kt, (v__ as int), ", "Self::mma_1_d(q, kt, 0int, ", 4),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__21, mma_a__21, mma_b__21, s__)) by {}", "", 1),
            ("weights(qm, km, n - 1, 9)", "weights(qm, km, 0, 9)", 2),
            ("== bf16_of_f32(fexp2(score(qm, km, n - 1, 9, k))) by { score_9(qm, km, n - 1, k); }",
             "== bf16_of_f32(fexp2(score(qm, km, 0, 9, k))) by { score_9(qm, km, 0, k); }", 1),
        ],
        "operand-inv",
    ),
    (
        "weights-of-the-new-maximum",
        "tensor/head_normalised_old_maximum.rs",
        "the kernel makes the weights of a round relative to the running maximum before the round, and the "
        "host states them relative to the maximum after it; the kernel's function of what a lane supplies to "
        "the product that accumulates, which is defined by recursion with the maximum, says the maximum after "
        "the round, and the lemmas follow it; the body's proof that the lane supplies what the kernel says is "
        "left out",
        [
            *(
                (f"mma_col((((tid__ as int)) as nat) % 32, {e}))), {RUNNING_MAX}",
                 f"mma_col((((tid__ as int)) as nat) % 32, {e}))), fmax({RUNNING_MAX}, fmax("
                 "(Self::shfl_3(q, kt, vt, (v__ as int), (((tid__ as int)) as nat))), "
                 "(Self::shfl_3(q, kt, vt, (v__ as int), ((((tid__ as int)) as nat) / 32) * 32 "
                 "+ xor_lane((((tid__ as int)) as nat) % 32, 2u32)))))", 4)
                for e in (2, 3)
            ),
            ("reveal(attend::mma_2_ab); reveal(attend::m0_at);",
             "reveal(attend::mma_2_ab); reveal(attend::m0_at); reveal(attend::shfl_3);", 1),
            ("attend::mma_2_ab_is(qm, km, vm, n as int, 4 + t);",
             "attend::mma_2_ab_is(qm, km, vm, n as int, 4 + t); "
             "attend::m_at_is(qm, km, vm, n as int + 1, 4 + t);", 1),
            ("assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] "
             "mma_word(mma_c__21, mma_a__21, mma_b__21, s__)) by {}", "", 1),
        ],
        "operand-inv",
    ),
    (
        "launch-leaves-what-it-stores",
        "host/stored_buffer_claimed_as_uploaded.rs",
        "the launch says of the buffer the kernel stores to what it says of the buffers the kernel does not "
        "have: that it holds what it held, which is what the host claims; the proof of the clause, which asks "
        "the model whether any thread may write the cell, is left out",
        [
            ("old(dev).allocated().contains(buf__) && !is_shared(buf__) && buf__ != y.id() ==>",
             "old(dev).allocated().contains(buf__) && !is_shared(buf__) ==>", 1),
            ("{ assert forall | buf__: nat, i__: int | mem0__.allocated().contains(buf__) && !is_shared(buf__) && "
             "buf__ != y.id() implies #[trigger] dev.mem(buf__, i__) == mem0__.mem(buf__, i__) by { assert forall | "
             "b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger] block_of(run__@, grid_dim as nat, b__, "
             "block_dim as nat), buf__, i__) by {} } }", "{ }", 1),
        ],
        "postcondition",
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
