// A cell of a buffer that no thread stores to holds what it held: threads 0 and 1 store,
// out[3] is as the host left it.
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
    dev.upload(&out, 3, 99);
    copy_some::launch(&mut dev, 1, 4, &x, &out, 2);
    let a = dev.download(&out, 3);
    assert(a == 99);
    let b = dev.download(&x, 1);
    assert(b == 6);
}

} // verus!
