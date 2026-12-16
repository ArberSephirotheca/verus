// QN5  the host queues the copy of the result of step 1, then step 2, and claims that the copy has
//      the result of step 2.
//      -> rejected: a queued copy has what the device held when the copy was queued.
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
    dev.upload(&pt, 0, 3);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    assert(read_page::o_cell(0, 0));
    let out = dev.alloc_host(32);
    let queued = dev.copy_out(&o, 0, out);
    dev.upload(&pt, 0, 5);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    let now = dev.download(&o, 0);
    assert(now == 500);  // holds
    let r = queued.wait().get(0);
    assert(r == 300);  // holds
    assert(r == 500); //~ ERROR[msg:assertion failed]
}

} // verus!
