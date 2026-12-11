// Sums of the rows of a matrix in compressed sparse rows (CSR): loop bounds loaded from memory.
// CUDA:
//   __global__ void k(unsigned n, unsigned nnz, unsigned *row, unsigned *val, unsigned *y) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) {
//       unsigned acc = 0;
//       for (unsigned j = row[i]; j < row[i + 1]; j++) if (j < nnz) acc += val[j];
//       y[i] = acc;
//     }
//   }
// The loads of val are at indices that depend on what row holds; the only store is y[i].
// (`j < nnz` is checked at run time: that the row pointers stay inside val is a fact about
// the contents of memory. With a contract that says so there is no check:
// ../contents/row_pointers.rs.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn row_sums(n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf)
    requires
        n < row.len(),
        n <= y.len(),
        nnz <= val.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        let mut acc: u32 = 0;
        for j in row[i]..row[i + 1] {
            if j < nnz {
                acc = acc.wrapping_add(val[j]);
            }
        }
        y[i] = acc;
    }
}

} // verus!
