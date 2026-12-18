// The kernel of shared_page.rs with a host whose blocks load from two pages: block 0 from
// page 7, block 1 from page 8. The host claims that thread 5 of block 1 stored what page 7
// held, with its index added. It loaded from page 8, by the table that the host uploaded: the
// cell holds 51.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn step(prompt: &Buf, own: &Buf, cache: &Buf)
    requires
        block_dim() == 16,
        grid_dim() <= prompt.len(),
        prompt.len() == own.len(),
        4096 <= cache.len(),
        forall|i: int| 0 <= i < prompt.len() ==> prompt[i] < 256,
        forall|i: int| 0 <= i < own.len() ==> own[i] < 256,
        // the pages that are stored to: no two blocks have the same, and no block loads one
        forall|i: int, j: int| 0 <= i < j < own.len() ==> own[i] != own[j],
        forall|i: int, j: int| 0 <= i < prompt.len() && 0 <= j < own.len() ==> prompt[i] != own[j],
{
    let from = prompt[block_idx()];
    let to = own[block_idx()];
    cache[to * 16 + thread_idx()] = cache[from * 16 + thread_idx()].wrapping_add(block_idx());
}

pub fn host() {
    let mut dev = Device::new();
    let prompt = dev.alloc(2);
    let own = dev.alloc(2);
    let cache = dev.alloc(4096);
    dev.upload(&prompt, 0, 7);
    dev.upload(&prompt, 1, 8);
    dev.upload(&own, 0, 3);
    dev.upload(&own, 1, 9);
    dev.upload(&cache, 7 * 16 + 5, 40);
    dev.upload(&cache, 8 * 16 + 5, 50);
    step::launch(&mut dev, 2, 16, &prompt, &own, &cache);
    assert(step::cache_cell(1, 5));
    let v = dev.download(&cache, 9 * 16 + 5);
    assert(v == 41); //~ ERROR[msg:assertion failed]
}

} // verus!
