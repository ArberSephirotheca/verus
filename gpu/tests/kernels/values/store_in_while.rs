// A store inside a `while` loop. Whether the loop runs is not something the kernel inference
// knows, so the launch says nothing about what the buffer holds (the documentation of
// `launch` says why); the kernel is checked as before.
// CUDA:
//   unsigned i = 0; while (i < n) { y[threadIdx.x] = 7; i++; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn in_a_loop(n: u32, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= y.len(),
{
    let mut i: u32 = 0;
    while i < n
        invariant
            i <= n,
        decreases n - i,
    {
        y[thread_idx()] = 7;
        i = i + 1;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(8);
    in_a_loop::launch(&mut dev, 1, 8, 3, &y);
}

} // verus!
