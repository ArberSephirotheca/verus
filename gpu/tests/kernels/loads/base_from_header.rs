// Every thread of every block loads the same cell and stores at an offset from it.
// CUDA:
//   __global__ void k(unsigned *hdr, unsigned *out) {
//     unsigned base = hdr[0];
//     if (base < 1000) out[base + blockIdx.x * blockDim.x + threadIdx.x] = threadIdx.x;
//   }
// Race free on any grid: the kernel never stores to hdr, so the base is one value for the
// whole launch, and the cells of two threads differ by their place in the grid.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn based(hdr: &Buf, out: &Buf)
    requires
        1 <= hdr.len(),
        1000 + block_idx() * block_dim() + block_dim() <= out.len(),
        1000 + block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let base = hdr[0];
    if base < 1000 {
        out[base + block_idx() * block_dim() + thread_idx()] = thread_idx();
    }
}

pub fn host() {
    let mut dev = Device::new();
    let hdr = dev.alloc(1);
    let out = dev.alloc(4096);
    based::launch(&mut dev, 3, 64, &hdr, &out);
}

} // verus!
