// CUDA:
//   __global__ void saxpy(int n, float a, float *x, float *y) {
//     int i = blockIdx.x*blockDim.x + threadIdx.x;
//     if (i < n) y[i] = a*x[i] + y[i];
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy(n: u32, a: u32, x: &Buf, y: &Buf)
    requires
        n <= x.len(),
        n <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        y[i] = a.wrapping_mul(x[i]).wrapping_add(y[i]);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(1000);
    let y = dev.alloc(1000);
    saxpy::launch(&mut dev, 4, 256, 1000, 3, &x, &y);
}

} // verus!
