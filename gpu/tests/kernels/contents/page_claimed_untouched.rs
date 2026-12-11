// The kernel of distinct_pages.rs with a host that puts 9 in a cell of page 7 and claims that
// it is still there after the launch. Page 7 is the page of block 1, by the table that the
// host uploaded: a thread of that block stored to the cell.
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
    dev.upload(&out, 7 * 16 + 3, 9);
    paged::launch(&mut dev, 3, 16, &table, &out);
    let w = dev.download(&out, 7 * 16 + 3);
    assert(w == 9); //~ ERROR[msg:assertion failed]
}

} // verus!
