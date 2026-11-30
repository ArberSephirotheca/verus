// A barrier under a condition that depends on a value loaded from memory. The kernel never
// stores to `flag`, so every thread loads the same value and takes the branch the same way.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        1 <= flag.len(),
{
    if flag[0] > 0 {
        sync_threads();
    }
}

} // verus!
