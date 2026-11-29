// The kernel is fine; the host launches it with more threads than the buffer has cells.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    y[thread_idx()] = 1;
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(64);
    fill::launch(&mut dev, 1, 128, &y); //~ ERROR[msg:launch of `fill`: the kernel requires `block_dim() <= y.len()`, and this launch does n]
}

} // verus!
