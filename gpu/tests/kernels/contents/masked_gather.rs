// A gather under a test of the loaded index (gpu/rfcs/0013): the condition of the store is a
// fact about what `idx` holds, and the launch states it of the device before the launch.
// CUDA:
//   __global__ void k(unsigned n, unsigned *idx, unsigned *x, unsigned *out) {
//     unsigned j = idx[threadIdx.x];
//     if (j < n) out[threadIdx.x] = x[j];
//   }
// The host gives thread 0 the index 6 and thread 1 the index 8, which `x` does not have.
// Thread 0 copied cell 6. Thread 1 stored nothing: its cell holds what the host put there.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pick(n: u32, idx: &Buf, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= idx.len(),
        block_dim() <= out.len(),
        n == x.len(),
{
    let j = idx[thread_idx()];
    if j < n {
        out[thread_idx()] = x[j];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(4);
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    dev.upload(&idx, 0, 6);
    dev.upload(&idx, 1, 8);
    dev.upload(&x, 6, 41);
    dev.upload(&out, 1, 13);
    pick::launch(&mut dev, 1, 4, 8, &idx, &x, &out);
    assert(pick::out_cell(0, 0));
    let v = dev.download(&out, 0);
    assert(v == 41);
    let w = dev.download(&out, 1);
    assert(w == 13);
}

} // verus!
