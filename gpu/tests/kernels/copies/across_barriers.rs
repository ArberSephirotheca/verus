// A copy that is in flight across a barrier and across a loop without copies: the thread
// issues it, works on other memory through `n` barriers, and waits for it afterwards. The
// two cells of the copy are declared in every block phase from the issue to the wait.
// CUDA:
//   __shared__ unsigned s[64];
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   for (unsigned r = 0; r < n; r++) {
//     y[threadIdx.x] = r;
//     __syncthreads();
//   }
//   cp_async_wait(0);
//   __syncthreads();
//   out[threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn late_wait(n: u32, x: &Buf, y: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 64,
        block_dim() <= x.len(),
        block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(64);
    cp_async(&s[thread_idx()], &x[thread_idx()]);
    cp_async_commit();
    for r in 0..n {
        y[thread_idx()] = r;
        sync_threads();
    }
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[(thread_idx() + 1) % block_dim()];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let y = dev.alloc(8);
    let out = dev.alloc(8);
    late_wait::launch(&mut dev, 1, 8, 3, &x, &y, &out);
}

} // verus!
