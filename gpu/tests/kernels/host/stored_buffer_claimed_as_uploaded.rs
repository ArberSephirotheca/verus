// What a launch leaves alone is not what the kernel stores to. The host uploads 9 to y[5],
// launches a kernel that stores to every cell of `y`, and claims the 9 is still there.
// CUDA:
//   __global__ void fill(unsigned *y) { y[blockIdx.x * blockDim.x + threadIdx.x] = 7; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    y[block_idx() * block_dim() + thread_idx()] = 7;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    dev.upload(&x, 5, 9);
    dev.upload(&y, 5, 9);
    fill::launch(&mut dev, 2, 4, &y);
    let a = dev.download(&x, 5);
    assert(a == 9);  // `fill` does not have `x`
    let b = dev.download(&y, 5);
    assert(b == 9);  //~ ERROR[msg:assertion failed]
}

} // verus!
