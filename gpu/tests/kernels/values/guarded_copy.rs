// A store under a condition. The postcondition speaks about the threads that store.
// CUDA:
//   if (threadIdx.x < n) out[threadIdx.x] = x[threadIdx.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn copy_some(x: &Buf, out: &Buf, n: u32)
    requires
        grid_dim() == 1,
        n <= x.len(),
        n <= out.len(),
{
    if thread_idx() < n {
        out[thread_idx()] = x[thread_idx()];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 5);
    dev.upload(&x, 1, 6);
    dev.upload(&x, 2, 7);
    dev.upload(&x, 3, 8);
    copy_some::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(copy_some::out_cell(0, 1));  // thread 1 stores: 1 < 2
    let a = dev.download(&out, 1);
    assert(a == 6);
}

} // verus!
