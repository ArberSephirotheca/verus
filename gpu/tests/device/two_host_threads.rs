// The kernel of `two_host_threads_host.rs`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(o: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        o.len() == 32,
{
    o[thread_idx()] = thread_idx() + 7;
}

} // verus!
