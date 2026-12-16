// QN1  the host writes the page of step 2 into the buffer whose copy for step 1 is still queued.
//      In CUDA this runs, and step 1 then reads the page of step 2.
//      -> rejected: the buffer is not the host's.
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
    let mut staging = dev.alloc_host(1);
    staging.set(0, 3);
    let queued = dev.copy_in(staging, &pt, 0);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    staging.set(0, 5); //~ ERROR[msg:borrow of moved value: `staging`]
}

} // verus!
