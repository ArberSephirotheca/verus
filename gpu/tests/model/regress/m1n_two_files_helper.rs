// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// second source file of M1n: the barrier is tail-duplicated under a lane-dependent branch (the
// shape of gap exhibit G3). Verus verifies it; the lint must flag both calls, in THIS file.
use super::TwoFiles;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn phase(k: &TwoFiles, th: &mut Thread<TwoFiles>)
    requires
        old(th)@.at_entry(*k),
    ensures
        final(th)@ == (State { bphase: 1, bpc: 1, ..old(th)@ }),
    opens_invariants none
{
    let tid = th.thread_idx();
    k.a.write(tid, tid, th);
    if tid < 17 {
        th.sync_threads(); //~ ERROR[pass]
    } else {
        th.sync_threads(); //~ ERROR[pass]
    }
}

} // verus!
