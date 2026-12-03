// A buffer that the kernel loads and stores to, on a grid. The host knows `y` afterwards in
// terms of the `y` and the `x` it uploaded.
// CUDA:
//   unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//   y[i] = y[i] + x[i];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn add(x: &Buf, y: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    y[i] = y[i].wrapping_add(x[i]);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    dev.upload(&y, 0, 10);
    dev.upload(&y, 1, 20);
    dev.upload(&y, 2, 30);
    dev.upload(&y, 3, 40);
    add::launch(&mut dev, 2, 2, &x, &y);
    assert(add::y_cell(0, 1));  // block 0, thread 1: y[1]
    assert(add::y_cell(1, 0));  // block 1, thread 0: y[2]
    let a = dev.download(&y, 1);
    let b = dev.download(&y, 2);
    assert(a == 22);
    assert(b == 33);
}

} // verus!
