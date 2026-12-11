// Sums of the rows of a matrix in compressed sparse rows (CSR), with row pointers that the
// contract keeps inside `val` (gpu/rfcs/0013).
// CUDA:
//   __global__ void k(unsigned n, unsigned nnz, unsigned *row, unsigned *val, unsigned *y) {
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i < n) {
//       unsigned acc = 0;
//       for (unsigned j = row[i]; j < row[i + 1]; j++) acc += val[j];
//       y[i] = acc;
//     }
//   }
// The kernel of ../loads/csr_row_sum.rs without its test `j < nnz` in every iteration: the
// last clause of the contract says that no row pointer is beyond `nnz`, so the load of `val`
// is in bounds. The host uploads the pointers of three rows.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn row_sums(n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf)
    requires
        n < row.len(),
        n <= y.len(),
        nnz <= val.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
        forall|i: int| 0 <= i <= n ==> row[i] <= nnz,
{
    let i = block_idx() * block_dim() + thread_idx();
    if i < n {
        let mut acc: u32 = 0;
        for j in row[i]..row[i + 1] {
            acc = acc.wrapping_add(val[j]);
        }
        y[i] = acc;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let row = dev.alloc(4);
    let val = dev.alloc(5);
    let y = dev.alloc(3);
    // three rows of 2, 0 and 3 entries
    dev.upload(&row, 0, 0);
    dev.upload(&row, 1, 2);
    dev.upload(&row, 2, 2);
    dev.upload(&row, 3, 5);
    row_sums::launch(&mut dev, 1, 4, 3, 5, &row, &val, &y);
}

} // verus!
