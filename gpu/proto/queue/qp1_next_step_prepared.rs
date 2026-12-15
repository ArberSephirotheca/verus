// QP1  two steps of a host that does not wait for the first before it prepares the second. Each
//      step names a page of the cache through a page table that the host fills in page-locked
//      memory. While step 1 may still be queued, the host fills a SECOND buffer for step 2.
//      -> verifies: step 1 read page 3 and step 2 page 5.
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
    let mut first = dev.alloc_host(1);
    let mut second = dev.alloc_host(1);
    let out1 = dev.alloc_host(32);
    let out2 = dev.alloc_host(32);

    first.set(0, 3);
    let in1 = dev.copy_in(first, &pt, 0);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    assert(read_page::o_cell(0, 0));
    let got1 = dev.copy_out(&o, 0, out1);

    second.set(0, 5);  // no wait: step 1 may not have begun
    let in2 = dev.copy_in(second, &pt, 0);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    let got2 = dev.copy_out(&o, 0, out2);

    let a = got1.wait().get(0);
    assert(a == 300);
    let b = got2.wait().get(0);
    assert(b == 500);
    // and a buffer that a copy gave back is the host's again, with what it held
    let mut first = in1.wait();
    assert(first@[0] == 3);
    first.set(0, 7);
    let last = dev.download(&pt, 0);  // waits for everything: the page table of step 2
    assert(last == 5);
}

} // verus!
