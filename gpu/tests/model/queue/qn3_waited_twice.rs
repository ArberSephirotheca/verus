// QN3  the host waits for one copy twice, and would own its buffer twice.
//      -> rejected: the ticket is gone.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn read_page(pt: &Buf, cache: &Buf, o: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        pt.len() == 1,
        cache.len() == 256,
        o.len() == 32,
        pt[0] < 8,
{
    o[thread_idx()] = cache[pt[0] * 32 + thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(1);
    let cache = dev.alloc(256);
    let o = dev.alloc(32);
    dev.upload(&cache, 3 * 32, 300);  // page 3: request A
    dev.upload(&cache, 5 * 32, 500);  // page 5: request B
    let staging = dev.alloc_host(1);
    let queued = dev.copy_in(staging, &pt, 0);
    let mut one = queued.wait();
    let mut other = queued.wait(); //~ ERROR[msg:use of moved value: `queued`]
}

} // verus!
