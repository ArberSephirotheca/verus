// What the contract says of a buffer is a fact about every load of it (gpu/rfcs/0013).
// CUDA:
//   __global__ void k(unsigned n, unsigned *x, unsigned *y) {
//     unsigned acc = 0;
//     for (unsigned j = 0; j < n; j++) acc += x[j] + 1;
//     y[threadIdx.x] = acc;
//   }
// `x[j] + 1` does not wrap because the contract says that every cell of `x` is below 1000.
// The sum is computed in a loop, so the inference has no name for the loaded value and the
// launch says nothing about `y`: the fact reaches the load all the same.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn sums(n: u32, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        n <= x.len(),
        block_dim() <= y.len(),
        forall|i: int| 0 <= i < x.len() ==> x[i] < 1000,
{
    let mut acc: u32 = 0;
    for j in 0..n {
        acc = acc.wrapping_add(x[j] + 1);
    }
    y[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(4);
    dev.upload(&x, 0, 999);
    dev.upload(&x, 1, 5);
    sums::launch(&mut dev, 1, 4, 2, &x, &y);
}

} // verus!
