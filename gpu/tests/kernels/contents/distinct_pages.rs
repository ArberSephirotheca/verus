// Block b stores into the page that table[b] names, and the table has no page twice
// (gpu/rfcs/0013).
// CUDA:
//   __global__ void k(unsigned *table, unsigned *out) {
//     unsigned page = table[blockIdx.x];
//     out[page * 16 + threadIdx.x] = threadIdx.x;
//   }
// The kernel of ../loads/page_per_block.rs, which is rejected: two blocks load two entries,
// and nothing there says that the entries differ. Here the contract says it, and that every
// entry is a page of `out`, so the kernel has no test of the page either. The host uploads
// three pages and is asked for both clauses.
// The reference reports a race for the twin: it cannot be given a fact about what an array
// holds (the row KR4 of ../DISAGREEMENTS.md).
// The cell that a thread stores to is named through the table, so the launch says where the
// values are, and which cells are as they were, of the table that the device held before the
// launch. Thread 5 of block 1 stored 5 to its cell of page 7, and page 0 is no block's: the 9
// that the host put there is still there.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn paged(table: &Buf, out: &Buf)
    requires
        block_dim() <= 16,
        grid_dim() <= table.len(),
        4096 <= out.len(),
        forall|i: int| 0 <= i < table.len() ==> table[i] < 256,
        forall|i: int, j: int| 0 <= i < j < table.len() ==> table[i] != table[j],
{
    let page = table[block_idx()];
    out[page * 16 + thread_idx()] = thread_idx();
}

pub fn host() {
    let mut dev = Device::new();
    let table = dev.alloc(3);
    let out = dev.alloc(4096);
    dev.upload(&table, 0, 200);
    dev.upload(&table, 1, 7);
    dev.upload(&table, 2, 31);
    dev.upload(&out, 3, 9);
    paged::launch(&mut dev, 3, 16, &table, &out);
    assert(paged::out_cell(1, 5));
    let v = dev.download(&out, 7 * 16 + 5);
    assert(v == 5);
    let w = dev.download(&out, 3);
    assert(w == 9);
}

} // verus!
