// The host launches a kernel on one device with a buffer that another device allocated.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    y[thread_idx()] = thread_idx();
}

pub fn host() {
    let mut dev = Device::new();
    let mut other = Device::new();
    let y = other.alloc(64);
    fill::launch(&mut dev, 1, 64, &y); //~ ERROR[msg:launch of `fill`: the buffer `y` does not belong to this device]
}

} // verus!
