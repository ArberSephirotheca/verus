// A barrier loop inside a barrier loop, with a bound that is not a literal: the number of
// barriers of one outer iteration is not a literal.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn k(n: u32, m: u32)
    requires
        grid_dim() == 1,
{
    for r in 0..n { //~ ERROR[msg:capability `nested-barrier-loops`]
        for j in 0..m {
            sync_threads();
        }
    }
}

} // verus!
