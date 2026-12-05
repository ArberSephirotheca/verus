// A store after a `while` loop without a barrier. The store happens, and the launch says what
// the cell holds.
// CUDA:
//   unsigned i = 0; while (i < n) i++;
//   y[threadIdx.x] = 1;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn after_a_loop(n: u32, y: &Buf)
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
        i = i + 1;
    }
    y[thread_idx()] = 1;
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(8);
    after_a_loop::launch(&mut dev, 1, 8, 3, &y);
    assert(after_a_loop::y_cell(0, 5));
    let a = dev.download(&y, 5);
    assert(a == 1);
}

} // verus!
