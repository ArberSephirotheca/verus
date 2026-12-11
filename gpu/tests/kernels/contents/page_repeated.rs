// The kernel of distinct_pages.rs with a host whose table names page 200 twice: two blocks
// would store to the same cells, and the launch is refused by the clause that says the
// entries differ.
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
    dev.upload(&table, 2, 200);
    paged::launch(&mut dev, 3, 16, &table, &out); //~ ERROR[msg:launch of `paged`: the kernel requires `forall | i: int, j: int | 0 <= i < j < table.len() ==> table]
}

} // verus!
