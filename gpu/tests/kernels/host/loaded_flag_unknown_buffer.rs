// The same kernel, launched with a buffer of which the host does not know that it is global.
// The kernel takes the value it loads from `flag` as the same for every thread of the
// launch. A shared array has an instance per block, so that would be wrong for one.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gated(flag: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        1 <= flag.len(),
        block_dim() <= y.len(),
{
    if flag[0] > 0 {
        sync_threads();
    }
    y[thread_idx()] = thread_idx();
}

pub fn host(dev: &mut Device, flag: &Buf, y: &Buf)
    requires
        old(dev).allocated().contains(flag.id()),
        old(dev).allocated().contains(y.id()),
        flag.id() != y.id(),
        1 <= flag.len(),
        64 <= y.len(),
{
    gated::launch(dev, 1, 64, flag, y); //~ ERROR[msg:so `flag` must be a global buffer, not a shared array]
}

} // verus!
