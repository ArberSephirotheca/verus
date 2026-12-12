// Between the wait that ends the copies of a loop and the barrier, the thread loads a cell
// that the block staged in the phase before. It gets what the phase before left there: the
// copies are stores of the thread now, and the thread has stored nothing else. The body is
// cut after the wait, and the part after the cut is told exactly that.
// CUDA:
//   s2[threadIdx.x] = y[threadIdx.x];
//   __syncthreads();
//   for (unsigned r = 0; r < 2; ++r)
//     cp_async16(&s[8 * threadIdx.x + 4 * r], &x[8 * threadIdx.x + 4 * r]);
//   cp_async_commit();
//   cp_async_wait(0);
//   out[threadIdx.x] = s2[(threadIdx.x + 1) % blockDim.x];
//   __syncthreads();
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn staged(x: &Buf, y: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        1 <= block_dim(),
        block_dim() <= 4,
        16 * block_dim() <= x.len(),
        block_dim() <= y.len(),
        block_dim() <= out.len(),
{
    let s = shared_buf(64);
    let s2 = shared_buf(8);
    s2[thread_idx()] = y[thread_idx()];
    sync_threads();
    for r in 0..2 {
        cp_async16(&s[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    cp_async_wait(0);
    out[thread_idx()] = s2[(thread_idx() + 1) % block_dim()];
    sync_threads();
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let y = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&y, 3, 70);
    staged::launch(&mut dev, 1, 4, &x, &y, &out);
    assert(staged::out_cell(0, 2));
    let a = dev.download(&out, 2);
    assert(a == 70);  // out[2] == s2[3] == y[3]
}

} // verus!
