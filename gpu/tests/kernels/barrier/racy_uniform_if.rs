// The barrier is executed only when n > 4; the load of the neighbour's cell always. When
// n <= 4 the load is in the phase of the store.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn relax(n: u32, x: &Buf, out: &Buf) //~ ERROR[race-free]
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= out.len(),
{
    x[thread_idx()] = 1;
    if n > 4 {
        sync_threads();
    }
    let neighbour = (thread_idx() + 1) % block_dim();
    out[thread_idx()] = x[neighbour];
}

} // verus!
