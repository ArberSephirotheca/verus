// V7n  PROBES: do the facts about loaded values prove too much?  -> rejected
//
// Every assertion below must FAIL.
//  - `p_read`: a load under its precondition, then `false` (is the postcondition of `read`
//    contradictory?).
//  - `p_two_cells`: two cells of a buffer nobody writes need not hold the same value.
//  - the kernel: a thread loads a cell, stores to it, and loads it again, all in one block
//    phase. The two loads need not agree: the cell is in the thread's own write footprint,
//    so neither load is given a value.
//  - `p_two_blocks`: the block-level values of two blocks are unrelated, also for one launch.
//
// PROPOSAL (asynchronous copies): a copy of gpu/tests/model/values/v7n_no_contradiction_from_values.rs with one more hypothesis in
// each function that loads, stores or executes a block barrier for a kernel it does not
// know: the kernel issues no copies, or the cell is not one of a copy in flight.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn p_read<K: Protocol>(b: &Buf, i: u32, th: &Thread<K>)
    requires
        i < b.len(),
        th@.kernel.async_copies() ==> !th.lands_in(b.id(), i as int),
        th@.may_read(b.id(), i as int),
        th@.grid_quiescent(b.id(), i as int),
    opens_invariants none
{
    let r = b.read(i, th);
    assert(r == th@.launch.run.grid().stable(b.id(), i as int));  // holds
    assert(r == th@.launch.run.block_stable(b.id(), i as int, th@.cphase, th@.bphase));  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

pub fn p_two_cells<K: Protocol>(b: &Buf, th: &Thread<K>)
    requires
        2 <= b.len(),
        th@.kernel.async_copies() ==> !th.lands_in(b.id(), 0) && !th.lands_in(b.id(), 1),
        th@.may_read(b.id(), 0),
        th@.may_read(b.id(), 1),
        th@.grid_quiescent(b.id(), 0),
        th@.grid_quiescent(b.id(), 1),
    opens_invariants none
{
    let r0 = b.read(0, th);
    let r1 = b.read(1, th);
    assert(r0 == r1); //~ ERROR[msg:assertion failed]
}

pub proof fn p_two_blocks(l1: Launch, l2: Launch, buf: nat)
    requires
        l1.wf(),
        l1.other_block(l2),
{
    assert(l1.run.grid().stable(buf, 0) == l2.run.grid().stable(buf, 0));  // holds: one launch
    assert(l1.run.block_stable(buf, 0, 0, 0) == l2.run.block_stable(buf, 0, 0, 0)); //~ ERROR[msg:assertion failed]
}

pub struct Bump {
    pub g: Buf,
}

impl Protocol for Bump {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= self.g.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.g.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Bump {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let r1 = self.g.read(tid, th);
        self.g.write(tid, r1.wrapping_add(1), th);
        let r2 = self.g.read(tid, th);
        assert(r1 == r2); //~ ERROR[msg:assertion failed]
    }
}

pub fn host() {
    let mut dev = Device::new();
    let g = dev.alloc(64);
    let k = Bump { g };
    launch(&mut dev, &k, 64);
}

} // verus!
