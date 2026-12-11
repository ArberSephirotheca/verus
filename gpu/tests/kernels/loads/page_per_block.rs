// A page table: block b stores into the page that table[b] names.
// CUDA:
//   __global__ void k(unsigned *table, unsigned *out) {
//     unsigned page = table[blockIdx.x];
//     if (page < 256) out[page * 16 + threadIdx.x] = threadIdx.x;
//   }
// Inside a block every thread loads the same entry, so the threads of a block stay apart.
// Two blocks load two entries, and nothing says the entries differ: race free only for a
// table without repeated entries, which is a fact about the contents of memory. With a
// contract that says so the kernel is accepted: ../contents/distinct_pages.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn paged(table: &Buf, out: &Buf)
    requires
        block_dim() <= 16,
        grid_dim() <= table.len(),
        4096 <= out.len(),
{
    let page = table[block_idx()];
    if page < 256 {
        out[page * 16 + thread_idx()] = thread_idx(); //~ ERROR[msg:can touch the same cell of `out` from two blocks]
    }
}

} // verus!
