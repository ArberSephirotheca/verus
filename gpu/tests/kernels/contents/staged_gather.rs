// A gather from a row that the block staged in shared memory, through a table (RFC 0013):
// thread t stores `x[t]` to cell t of a shared array, and after a barrier loads the cell that
// `idx[t]` names. The stores name their cells by the thread alone, so the cell that the table
// names is the store of the thread that the table names: the launch says that thread t left
// `x[idx[t]]`, as the device held `x` and `idx` before the launch.
// CUDA:
//   __global__ void gather(unsigned *idx, unsigned *x, unsigned *y) {
//     __shared__ unsigned s[16];
//     s[threadIdx.x] = x[threadIdx.x];
//     __syncthreads();
//     y[threadIdx.x] = s[idx[threadIdx.x]];
//   }
// The host reverses a row: `idx[t]` is 15 - t, and thread 2 left what `x[13]` held.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gather(idx: &Buf, x: &Buf, y: &Buf)
    requires
        block_dim() == 16,
        grid_dim() == 1,
        16 <= idx.len(),
        16 <= x.len(),
        16 <= y.len(),
        forall|i: int| 0 <= i < idx.len() ==> idx[i] < 16,
{
    let s = shared_buf(16);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    y[thread_idx()] = s[idx[thread_idx()]];
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(16);
    let x = dev.alloc(16);
    let y = dev.alloc(16);
    let mut i: u32 = 0;
    while i < 16
        invariant
            i <= 16,
            idx.len() == 16 && x.len() == 16 && y.len() == 16,
            !idx.shared() && !x.shared() && !y.shared(),
            dev.allocated().contains(idx.id()),
            dev.allocated().contains(x.id()),
            dev.allocated().contains(y.id()),
            idx.id() != x.id() && idx.id() != y.id() && x.id() != y.id(),
            forall|j: int| 0 <= j < i ==> dev.mem(idx.id(), j) == 15 - j,
            forall|j: int| 0 <= j < i ==> dev.mem(x.id(), j) == 100 + j,
        decreases 16 - i,
    {
        dev.upload(&idx, i, 15 - i);
        dev.upload(&x, i, 100 + i);
        i = i + 1;
    }
    gather::launch(&mut dev, 1, 16, &idx, &x, &y);
    assert(gather::y_cell(0, 2));
    let v = dev.download(&y, 2);
    assert(v == 113);
}

} // verus!
