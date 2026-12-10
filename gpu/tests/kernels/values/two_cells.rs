// Two stores of a thread to one buffer in one block phase (gpu/rfcs/0012): followed when
// they are outside every loop and their indices differ by a constant, for then they are
// stores to two cells. One name, `pairs::y_cell(b, t)`, asks `launch` about both cells of a
// thread, and a cell that no thread stores to holds what it held.
// CUDA:
//   unsigned v = x[threadIdx.x];
//   y[2 * threadIdx.x] = v;
//   y[2 * threadIdx.x + 1] = v + 1;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pairs(x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        2 * block_dim() <= y.len(),
{
    let v = x[thread_idx()];
    y[2 * thread_idx()] = v;
    y[2 * thread_idx() + 1] = v.wrapping_add(1);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(5);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 20);
    dev.upload(&y, 4, 99);
    pairs::launch(&mut dev, 1, 2, &x, &y);
    assert(pairs::y_cell(0, 1));  // thread 1: y[2] and y[3]
    let a = dev.download(&y, 2);
    let b = dev.download(&y, 3);
    let c = dev.download(&y, 4);
    assert(a == 20);
    assert(b == 21);
    assert(c == 99);  // no thread stores to y[4]
}

} // verus!
