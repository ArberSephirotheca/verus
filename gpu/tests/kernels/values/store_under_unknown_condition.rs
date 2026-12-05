// A store under a condition on a variable assigned in a loop: a value the kernel inference
// does not know. The launch says nothing about what the buffer holds (the documentation of
// `launch` says why); the kernel is checked as before.
// CUDA:
//   unsigned c = 0; for (unsigned i = 0; i < n; i++) c = i;
//   if (c > 2) y[threadIdx.x] = 1;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn under_a_condition(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    let mut c: u32 = 0;
    for i in 0..n {
        c = i;
    }
    if c > 2 {
        y[thread_idx()] = 1;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(8);
    under_a_condition::launch(&mut dev, 1, 8, 3, &y);
}

} // verus!
