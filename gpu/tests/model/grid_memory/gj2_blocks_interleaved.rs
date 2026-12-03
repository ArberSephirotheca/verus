// GJ2  a block's own view and the device's memory, proved on an explicit model (no kernel).
//
// The model: as far as global memory goes, a launch is a sequence of stores, `evs[k]` being
// the k-th store (block `b`, cell `c`, value `v`), in the order in which they take effect.
// Nothing is assumed about the order: every interleaving of the blocks is such a sequence.
// `after(m, evs, c)` is what memory holds in `c` after the stores, starting from `m`;
// `view(m, evs, b, c)` is what block `b`'s OWN VIEW holds: `m` with the stores of block `b`
// only. (Inside one block the view is the memory of gpu/tests/model/phase_memory/
// j2_phase_composition.rs, whose `m` is the memory at the start of the launch here.)
//
// What is proved, for every sequence whose stores are inside the footprints of their blocks
// (`covered`, which the model enforces at every store):
//   view_is_memory     in a cell that no other block may store to, the view of a block and
//                      memory agree, at every moment (so: what a thread loads is its block's
//                      view, and what the device holds in the end is the block's last view);
//   guard_needed       in a cell that another block stores to, they need not agree;
//   untouched          a cell that no block may store to is as it was;
//   others_invisible   a store of another block does not change the view.
//
// What is NOT proved here and stays an assumption of the model: that the machine's memory
// during a launch is such a sequence for a kernel that satisfies both WarpDRF conditions.
use vstd::prelude::*;

verus! {

pub struct Store {
    pub b: nat,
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

/// Block `b`'s own view of cell `c`: `m` with the stores of block `b` only.
pub open spec fn view(m: spec_fn(int) -> u32, evs: Seq<Store>, b: nat, c: int) -> u32
    decreases evs.len(),
{
    if evs.len() == 0 {
        m(c)
    } else if evs.last().b == b && evs.last().c == c {
        evs.last().v
    } else {
        view(m, evs.drop_last(), b, c)
    }
}

/// Footprint coverage: every store is to a cell that its block may store to.
pub open spec fn covered(evs: Seq<Store>, wr: Set<(nat, int)>) -> bool {
    forall|k: int| 0 <= k < evs.len() ==> wr.contains(((#[trigger] evs[k]).b, evs[k].c))
}

proof fn covered_prefix(evs: Seq<Store>, wr: Set<(nat, int)>, k: int)
    requires
        covered(evs, wr),
        0 <= k <= evs.len(),
    ensures
        covered(evs.take(k), wr),
{
    assert forall|j: int| 0 <= j < evs.take(k).len() implies wr.contains(((#[trigger] evs.take(k)[j]).b, evs.take(k)[j].c)) by {
        assert(evs.take(k)[j] == evs[j]);
    }
}

proof fn view_is_memory_at_end(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, b: nat, c: int)
    requires
        covered(evs, wr),
        forall|b2: nat| b2 != b ==> !wr.contains((b2, c)),
    ensures
        after(m, evs, c) == view(m, evs, b, c),
    decreases evs.len(),
{
    if evs.len() > 0 {
        assert(evs[evs.len() - 1] == evs.last());
        assert(evs.drop_last() == evs.take(evs.len() - 1));
        covered_prefix(evs, wr, evs.len() - 1);
        view_is_memory_at_end(m, evs.drop_last(), wr, b, c);
    }
}

/// No other block may store to `c`: after any number `k` of the stores, memory holds in `c`
/// what block `b`'s view holds.
pub proof fn view_is_memory(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, b: nat, c: int, k: int)
    requires
        covered(evs, wr),
        0 <= k <= evs.len(),
        forall|b2: nat| b2 != b ==> !wr.contains((b2, c)),
    ensures
        after(m, evs.take(k), c) == view(m, evs.take(k), b, c),
{
    covered_prefix(evs, wr, k);
    view_is_memory_at_end(m, evs.take(k), wr, b, c);
}

/// The hypothesis is needed: block 0 stores 1, block 1 stores 2; memory holds 2, the view of
/// block 0 holds 1.
pub proof fn guard_needed()
    ensures
        ({
            let evs = seq![Store { b: 0, c: 0, v: 1 }, Store { b: 1, c: 0, v: 2 }];
            let m = |c: int| 0u32;
            after(m, evs, 0) == 2 && view(m, evs, 0, 0) == 1
        }),
{
    let e0 = Store { b: 0, c: 0, v: 1 };
    let e1 = Store { b: 1, c: 0, v: 2 };
    let evs = seq![e0, e1];
    assert(evs.last() == e1);
    assert(evs.drop_last() == seq![e0]);
    assert(seq![e0].last() == e0);
    reveal_with_fuel(view, 3);
    reveal_with_fuel(after, 3);
}

/// No block may store to `c`: it holds what it held.
pub proof fn untouched(m: spec_fn(int) -> u32, evs: Seq<Store>, wr: Set<(nat, int)>, c: int)
    requires
        covered(evs, wr),
        forall|b: nat| !wr.contains((b, c)),
    ensures
        after(m, evs, c) == m(c),
    decreases evs.len(),
{
    if evs.len() > 0 {
        assert(evs[evs.len() - 1] == evs.last());
        assert(evs.drop_last() == evs.take(evs.len() - 1));
        covered_prefix(evs, wr, evs.len() - 1);
        untouched(m, evs.drop_last(), wr, c);
    }
}

/// A store of another block does not change a block's view. So the view is a function of the
/// memory at the start and of the block's own stores: the steps of a block can be stated,
/// and proved, without the other blocks.
pub proof fn others_invisible(m: spec_fn(int) -> u32, evs: Seq<Store>, e: Store, b: nat, c: int)
    requires
        e.b != b,
    ensures
        view(m, evs.push(e), b, c) == view(m, evs, b, c),
{
    assert(evs.push(e).last() == e);
    assert(evs.push(e).drop_last() == evs);
}

} // verus!
