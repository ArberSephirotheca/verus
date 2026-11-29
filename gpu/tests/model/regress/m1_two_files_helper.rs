// second source file of M1: a helper that performs an event
use super::TwoFiles;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[verifier::block(convergent)]
pub fn phase(k: &TwoFiles, th: &mut Thread<TwoFiles>)
    requires
        old(th)@.at_entry(*k),
    ensures
        final(th)@ == (State { bphase: 1, bpc: 1, ..old(th)@ }),
    opens_invariants none
{
    let tid = th.thread_idx();
    k.a.write(tid, tid, th);
    th.sync_threads();
}

} // verus!
