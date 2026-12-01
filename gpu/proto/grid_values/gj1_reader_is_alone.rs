// GJ1  why a block's view is memory wherever the block can look (a proof, no kernel).
//
// `Run::at` is the block's own view: the cell as it was at the start of the launch, with the
// stores of this block and without those of the others. The load rule and the steps hand a
// thread values of that view. They are values of memory because a block that may access a
// global cell shares it with no store of another block: that is the kernel's own proof of
// Condition 1 between blocks (`grid_free`), used here in both directions. (For a cell the
// block may STORE to, the model has the lemma itself: `lemma_owner_alone`.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub proof fn reader_is_alone<K: GridProtocol>(k: K, l: Launch, cp: nat, bp: nat, wp: nat, t: nat, buf: nat, i: int)
    requires
        l.wf(),
        k.pre(l),
        t < l.bdim,
        k.rd(l, cp, bp, wp, t, buf, i) || k.wr(l, cp, bp, wp, t, buf, i),
        !is_shared(buf),
    ensures
        others_quiet(k, l, buf, i),
{
    assert forall|l2: Launch, c: nat, p: nat, q: nat, t2: nat|
        l.other_block(l2) && k.pre(l2) && t2 < l2.bdim implies !#[trigger] k.wr(l2, c, p, q, t2, buf, i) by {
        if k.wr(l2, c, p, q, t2, buf, i) {
            // the store of the other block and the access of this one: on a shared array only
            k.grid_free(l2, t2, c, p, q, l, t, cp, bp, wp, buf, i);
        }
    }
}

} // verus!
