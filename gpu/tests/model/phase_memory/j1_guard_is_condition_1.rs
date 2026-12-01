// J1  why the guard of the load rule is the right one (a proof, no kernel).
//
// The load rule gives a value for a cell that is `undisturbed`: no OTHER lane of the thread's
// warp may store to it in ANOTHER warp phase of the block phase. That looks like a small part
// of "nobody else stores to the cell in this block phase". It is all of it: a thread that may
// access the cell now is in a race, by the kernel's own proof of Condition 1 (`race_free`),
// with every store that is concurrent with the access, and those are the stores of the other
// warps in any warp phase and of the other lanes of its warp in the same warp phase.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub proof fn no_peer_writer<K: Protocol>(s: State<K>, buf: nat, i: int)
    requires
        s.launch.wf(),
        s.kernel.pre(s.launch),
        s.tid < s.launch.bdim,
        s.may_read(buf, i),
        s.undisturbed(buf, i),
    ensures
        forall|u: nat, q: nat|
            u < s.launch.bdim && u != s.tid ==> !#[trigger] s.kernel.wr(s.launch, s.cphase, s.bphase, q, u, buf, i),
{
    assert forall|u: nat, q: nat| u < s.launch.bdim && u != s.tid implies !#[trigger] s.kernel.wr(
        s.launch,
        s.cphase,
        s.bphase,
        q,
        u,
        buf,
        i,
    ) by {
        if s.kernel.wr(s.launch, s.cphase, s.bphase, q, u, buf, i) {
            // Condition 1 for the store of `u` and the access of this thread: not concurrent,
            // so `u` is a lane of this thread's warp and `q` is another warp phase ...
            s.kernel.race_free(s.launch, u, s.cphase, s.bphase, q, s.tid, s.cphase, s.bphase, s.wphase, buf, i);
            assert(u / 32 == s.warp() && q != s.wphase);
            // ... which is the one case `undisturbed` excludes.
            assert(false);
        }
    }
}

} // verus!
