// An early exit with an `else`. What the `else` block binds ends with the block: the store
// after the conditional names the `i` of the kernel's first line, which is the thread's own
// cell, and not the `i` that the block bound for its own store to the next cell of `z`.
// CUDA:
//   unsigned i = threadIdx.x;
//   if (i >= n) { return; } else { unsigned i = threadIdx.x + 1; z[i] = 1; }
//   y[i] = i;
// The host reads back cell 0 of `y`. Thread 0 alone stores to it, and only where the name
// after the conditional is the outer one.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fill(n: u32, y: &Buf, z: &Buf)
    requires
        grid_dim() == 1,
        n <= y.len(),
        n < z.len(),
{
    let i = thread_idx();
    if i >= n {
        return;
    } else {
        let i = thread_idx() + 1;
        z[i] = 1;
    }
    y[i] = i;
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(8);
    let z = dev.alloc(16);
    dev.upload(&y, 0, 9);
    fill::launch(&mut dev, 1, 8, 8, &y, &z);
    assert(fill::y_cell(0, 0));
    let first = dev.download(&y, 0);
    assert(first == 0);
    assert(fill::z_cell(0, 0));
    let next = dev.download(&z, 1);
    assert(next == 1);
}

} // verus!
