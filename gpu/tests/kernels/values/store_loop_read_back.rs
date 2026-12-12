// A store in a loop, read back after the barrier by another thread: the load names the
// thread and the iteration that stored to its cell, so the host learns the value. (The same
// step follows a load back to one copy of a fetch loop: `copies/fetch_loop.rs`.)
// CUDA:
//   for (unsigned j = 0; j < 4; ++j) s[4 * threadIdx.x + j] = 10 * threadIdx.x + j;
//   __syncthreads();
//   y[threadIdx.x] = s[4 * ((threadIdx.x + 1) % blockDim.x) + 2];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn spread(y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 8,
        block_dim() <= y.len(),
{
    let s = shared_buf(64);
    for j in 0..4 {
        s[4 * thread_idx() + j] = 10 * thread_idx() + j;
    }
    sync_threads();
    y[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 2];
}

pub fn host() {
    let mut dev = Device::new();
    let y = dev.alloc(4);
    spread::launch(&mut dev, 1, 4, &y);
    assert(spread::y_cell(0, 0));
    assert(spread::y_cell(0, 3));
    let a = dev.download(&y, 0);
    let b = dev.download(&y, 3);
    assert(a == 12);  // y[0] == s[6]: thread 1, iteration 2
    assert(b == 2);  // y[3] == s[2]: thread 0, iteration 2
}

} // verus!
