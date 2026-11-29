// A barrier under a condition that depends on a value loaded from memory.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(flag: &Buf)
    requires
        grid_dim() == 1,
        1 <= flag.len(),
{
    if flag[0] > 0 { //~ ERROR[msg:the value of its condition is not known to the kernel inference]
        sync_threads();
    }
}

} // verus!
