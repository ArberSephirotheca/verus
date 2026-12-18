// The kernel of page_after_own_store.rs with a host that puts 9 into the cell of page 9 that
// thread 5 of block 1 stores its new entry to, and claims that the thread added that 9 to the
// 40 of page 7. The load through `own` is of the cell that the thread stored to before the
// barrier: it holds the 2 of the new entry, and the sum is 42.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn step(prompt: &Buf, own: &Buf, entry: &Buf, cache: &Buf, out: &Buf)
    requires
        block_dim() == 16,
        grid_dim() <= 64,
        grid_dim() <= prompt.len(),
        prompt.len() == own.len(),
        grid_dim() * 16 <= entry.len(),
        grid_dim() * 16 <= out.len(),
        4096 <= cache.len(),
        forall|i: int| 0 <= i < prompt.len() ==> prompt[i] < 256,
        forall|i: int| 0 <= i < own.len() ==> own[i] < 256,
        forall|i: int, j: int| 0 <= i < j < own.len() ==> own[i] != own[j],
        forall|i: int, j: int| 0 <= i < prompt.len() && 0 <= j < own.len() ==> prompt[i] != own[j],
{
    let shared = prompt[block_idx()];
    let mine = own[block_idx()];
    cache[mine * 16 + thread_idx()] = entry[block_idx() * 16 + thread_idx()];
    sync_threads();
    let a = cache[shared * 16 + thread_idx()];
    let b = cache[mine * 16 + thread_idx()];
    out[block_idx() * 16 + thread_idx()] = a.wrapping_add(b);
}

pub fn host() {
    let mut dev = Device::new();
    let prompt = dev.alloc(2);
    let own = dev.alloc(2);
    let entry = dev.alloc(32);
    let cache = dev.alloc(4096);
    let out = dev.alloc(32);
    dev.upload(&prompt, 0, 7);
    dev.upload(&prompt, 1, 7);
    dev.upload(&own, 0, 3);
    dev.upload(&own, 1, 9);
    dev.upload(&cache, 7 * 16 + 5, 40);
    dev.upload(&cache, 9 * 16 + 5, 9);
    dev.upload(&entry, 16 + 5, 2);
    step::launch(&mut dev, 2, 16, &prompt, &own, &entry, &cache, &out);
    assert(step::out_cell(1, 5));
    let v = dev.download(&out, 16 + 5);
    assert(v == 49); //~ ERROR[msg:assertion failed]
}

} // verus!
