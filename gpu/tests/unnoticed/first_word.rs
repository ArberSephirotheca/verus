// A program that says what it found, about one word. The proof passes, and it passes as well if the
// threads from the middle of the block on store something else.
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
    dev.upload(&pt, 0, 5);
    dev.upload(&cache, 160, 105);
    read_page::launch(&mut dev, 1, 32, &pt, &cache, &o);
    assert(read_page::o_cell(0, 0));
    let first = dev.download(&o, 0);
    assert(first == 105);
}

} // verus!
