// J2  the two rules for values, proved on an explicit model of one block phase (no kernel).
//
// The model: as far as memory goes, one block phase of the reference execution is a sequence
// of stores, `evs[k]` being the k-th store of the phase (thread `t`, cell `c`, value `v`), in
// the order in which they take effect. A load of cell `c` after the first `k` stores returns
// `after(m, evs.take(k), c)`, where `m` is the memory at the entry of the phase. Nothing is
// assumed about the order: every interleaving of the threads is a sequence of this kind.
//
// What is proved, for every such sequence whose stores are inside the declared footprint
// (`covered`, which the model enforces at every store):
//   load_rule           a cell that no other thread may store to holds, at a load, the
//                       thread's own last store before the load, or the value at the entry;
//   guard_needed        without "no other thread may store to it" that is false;
//   phase_composition   if every thread leaves a promised value in every cell of its write
//                       footprint, then at the end of the phase a cell with one possible
//                       writer holds a promised value and a cell with none is unchanged.
//
// What is NOT proved here and stays an assumption of the model: that the machine's memory in
// a block phase is such a sequence for a kernel that satisfies both WarpDRF conditions (the
// WarpDRF theorem for the target), and that `Thread::stores` is the thread's part of it.
use vstd::prelude::*;

verus! {

pub struct Store {
    pub t: nat,
    pub c: int,
    pub v: u32,
}

/// The value of cell `c` after the stores `evs`, from memory `m`.
pub open spec fn after(m: spec_fn(int) -> u32, evs: Seq<Store>, c: int) -> u32
    decreases evs.len(),
{
    if evs.len() == 0 {
        m(c)
    } else if evs.last().c == c {
        evs.last().v
    } else {
        after(m, evs.drop_last(), c)
    }
}

/// What thread `t` leaves in cell `c`: its last store to it among `evs`, or the old value.
pub open spec fn leaves(m: spec_fn(int) -> u32, evs: Seq<Store>, t: nat, c: int) -> u32
    decreases evs.len(),
{
    if evs.len() == 0 {
        m(c)
    } else if evs.last().t == t && evs.last().c == c {
        evs.last().v
    } else {
        leaves(m, evs.drop_last(), t, c)
    }
}

/// Footprint coverage: every store is one that its thread may make.
pub open spec fn covered(evs: Seq<Store>, wr: Set<(nat, int)>) -> bool {
    forall|k: int| 0 <= k < evs.len() ==> wr.contains(((#[trigger] evs[k]).t, evs[k].c))
}

proof fn covered_prefix(evs: Seq<Store>, wr: Set<(nat, int)>, k: int)
    requires
        covered(evs, wr),
        0 <= k <= evs.len(),
    ensures
        covered(evs.take(k), wr),
{
    assert forall|j: int| 0 <= j < evs.take(k).len() implies wr.contains(((#[trigger] evs.take(k)[j]).t, evs.take(k)[j].c)) by {
        assert(evs.take(k)[j] == evs[j]);
    }
}

/// Only `t` may store to `c`: the cell holds what `t` leaves.
pub proof fn only_writer(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, t: nat, c: int)
    requires
        covered(evs, wr),
        forall|u: nat| u != t ==> !wr.contains((u, c)),
    ensures
        after(m, evs, c) == leaves(m, evs, t, c),
    decreases evs.len(),
{
    if evs.len() > 0 {
        assert(evs[evs.len() - 1] == evs.last());
        assert(evs.drop_last() == evs.take(evs.len() - 1));
        covered_prefix(evs, wr, evs.len() - 1);
        only_writer(m, evs.drop_last(), wr, t, c);
    }
}

/// Nobody may store to `c`: the cell holds what it held.
pub proof fn no_writer(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, c: int)
    requires
        covered(evs, wr),
        forall|u: nat| !wr.contains((u, c)),
    ensures
        after(m, evs, c) == m(c),
    decreases evs.len(),
{
    if evs.len() > 0 {
        assert(evs[evs.len() - 1] == evs.last());
        assert(evs.drop_last() == evs.take(evs.len() - 1));
        covered_prefix(evs, wr, evs.len() - 1);
        no_writer(m, evs.drop_last(), wr, c);
    }
}

/// The rule for loads (`Buf::read`), at a load by `t` after the first `k` stores.
pub proof fn load_rule(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, t: nat, c: int, k: int)
    requires
        covered(evs, wr),
        0 <= k <= evs.len(),
        forall|u: nat| u != t ==> !wr.contains((u, c)),
    ensures
        after(m, evs.take(k), c) == leaves(m, evs.take(k), t, c),
{
    covered_prefix(evs, wr, k);
    only_writer(m, evs.take(k), wr, t, c);
}

/// The guard is needed, also for a thread that has stored to the cell itself: thread 0 stores
/// 1, thread 1 stores 2, and the cell holds 2 while thread 0's own last store is 1.
pub proof fn guard_needed()
    ensures
        ({
            let evs = seq![Store { t: 0, c: 0, v: 1 }, Store { t: 1, c: 0, v: 2 }];
            let m = |c: int| 0u32;
            after(m, evs, 0) == 2 && leaves(m, evs, 0, 0) == 1
        }),
{
    let e0 = Store { t: 0, c: 0, v: 1 };
    let e1 = Store { t: 1, c: 0, v: 2 };
    let evs = seq![e0, e1];
    let m = |c: int| 0u32;
    assert(evs.last() == e1);
    assert(evs.drop_last() == seq![e0]);
    assert(seq![e0].last() == e0);
    reveal_with_fuel(leaves, 3);
    reveal_with_fuel(after, 3);
}

/// The rule for phases (`step`). `next(c, v)`: the kernel promises that cell `c` may hold `v`
/// at the end of the phase. The hypothesis is what every thread proves when it leaves the
/// phase (`Thread::keeps_promise`).
pub proof fn phase_composition(
    m: spec_fn(int) -> u32,
    evs: Seq<Store>,
    wr: Set<(nat, int)>,
    next: spec_fn(int, u32) -> bool,
    c: int,
)
    requires
        covered(evs, wr),
        forall|t: nat, c2: int| #[trigger] wr.contains((t, c2)) ==> next(c2, leaves(m, evs, t, c2)),
    ensures
        (forall|u: nat| !wr.contains((u, c))) ==> after(m, evs, c) == m(c),
        forall|t: nat| #[trigger] wr.contains((t, c)) && (forall|u: nat| u != t ==> !wr.contains((u, c))) ==> next(c, after(m, evs, c)),
{
    if forall|u: nat| !wr.contains((u, c)) {
        no_writer(m, evs, wr, c);
    }
    assert forall|t: nat| #[trigger] wr.contains((t, c)) && (forall|u: nat| u != t ==> !wr.contains((u, c))) implies next(c, after(m, evs, c)) by {
        only_writer(m, evs, wr, t, c);
    }
}

} // verus!
