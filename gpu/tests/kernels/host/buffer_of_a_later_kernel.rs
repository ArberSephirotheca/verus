// What a launch leaves alone: a global buffer that is not an argument of the kernel holds
// what it held. The host uploads the input of the second kernel BEFORE it launches the
// first, which does not have that buffer.
// CUDA:
//   __global__ void reverse(unsigned *y) {
//     __shared__ unsigned tile[64];
//     unsigned base = blockIdx.x * blockDim.x;
//     tile[threadIdx.x] = y[base + threadIdx.x];
//     __syncthreads();
//     y[base + threadIdx.x] = tile[blockDim.x - 1 - threadIdx.x];
//   }
//   __global__ void add(unsigned *x, unsigned *y, unsigned *z) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     z[i] = x[i] + y[i];
//   }
// The host puts 35 in x[5] and 7 in y[6]. `reverse` has `y` alone (and a shared array, which
// its launch allocates): block 1 moves the 7 to y[5], and x[5] is still 35. `add` then
// leaves 42 in z[5].
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn reverse(y: &Buf)
    requires
        block_dim() <= 64,
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let tile = shared_buf(64);
    let base = block_idx() * block_dim();
    tile[thread_idx()] = y[base + thread_idx()];
    sync_threads();
    y[base + thread_idx()] = tile[block_dim() - 1 - thread_idx()];
}

kernel fn add(x: &Buf, y: &Buf, z: &Buf)
    requires
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= y.len(),
        block_idx() * block_dim() + block_dim() <= z.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    z[i] = x[i].wrapping_add(y[i]);
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    let z = dev.alloc(8);
    dev.upload(&x, 5, 35);
    dev.upload(&y, 6, 7);
    reverse::launch(&mut dev, 2, 4, &y);
    assert(reverse::y_cell(1, 1));  // block 1, thread 1: y[5] is what y[6] was
    add::launch(&mut dev, 2, 4, &x, &y, &z);
    assert(add::z_cell(1, 1));  // block 1, thread 1: z[5]
    let v = dev.download(&z, 5);
    assert(v == 42);
}

} // verus!
