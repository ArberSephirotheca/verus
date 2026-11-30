// A host function that passes on a buffer it was given, without knowing what kind it is.
// Every buffer argument of a launch must be a global buffer (`Device::alloc`), as a pointer
// argument of a CUDA kernel is; a kernel's shared arrays are its own (`shared_buf`). The
// kernel below uses no value it loads, and the rule is the same.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(v: u32, y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    y[block_idx() * block_dim() + thread_idx()] = v;
}

pub fn host(dev: &mut Device, y: &Buf)
    requires
        old(dev).allocated().contains(y.id()),
        512 <= y.len(),
{
    fill::launch(dev, 2, 256, 7, y); //~ ERROR[msg:launch of `fill`: `y` must be a global buffer (`Device::alloc`), not a shared array]
}

} // verus!
