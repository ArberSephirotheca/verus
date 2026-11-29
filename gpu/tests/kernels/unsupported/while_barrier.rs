// A barrier in a general loop: the kernel syntax asks for a counted loop.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32)
    requires
        grid_dim() == 1,
{
    let mut i: u32 = 0;
    while i < n //~ ERROR[msg:capability `while-barrier`]
        invariant
            i <= n,
        decreases n - i,
    {
        sync_threads();
        i = i + 1;
    }
}

} // verus!
