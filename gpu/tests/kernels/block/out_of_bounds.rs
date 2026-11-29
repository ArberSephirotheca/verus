// A store the launch contract does not keep inside the buffer.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(y: &Buf)
    requires
        grid_dim() == 1,
{
    y[thread_idx()] = 1; //~ ERROR[bounds]
}

} // verus!
