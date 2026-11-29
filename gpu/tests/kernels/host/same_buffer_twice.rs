// The kernel is race free when x and y are different buffers. The host passes one buffer for
// both: the loads of x would then be loads of the cells the other threads store to.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn shift(n: u32, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= n,
        n + 1 <= x.len(),
        n <= y.len(),
{
    y[thread_idx()] = x[thread_idx() + 1];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(65);
    shift::launch(&mut dev, 1, 64, 64, &x, &x); //~ ERROR[msg:launch of `shift`: `x` and `y` must be distinct buffers]
}

} // verus!
