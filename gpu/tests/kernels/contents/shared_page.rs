// Two sequences that continue one prompt. Block b loads from the page of a cache that
// `prompt[b]` names and stores into the page that `own[b]` names, of the same cache: the
// kernel stores to the buffer it loads from, and two tables say where (RFC 0013).
// CUDA:
//   __global__ void step(unsigned *prompt, unsigned *own, unsigned *cache) {
//     unsigned from = prompt[blockIdx.x], to = own[blockIdx.x];
//     cache[to * 16 + threadIdx.x] = cache[from * 16 + threadIdx.x] + blockIdx.x;
//   }
// The contract says that no page is stored to by two blocks and that no page that a block
// loads from is stored to: so no two blocks race, and a thread loads what the device held
// before the launch, whichever block runs first. The launch says so to the host: the cell
// that a thread stored to holds the cell of the page that the table names, as the device held
// it before, with the block's index added.
// The reference reports a race for the twin: it cannot be given a fact about what an array
// holds (the row KR15 of ../DISAGREEMENTS.md).
// The host: both blocks load from page 7, block 0 stores into page 3 and block 1 into page 9.
// Thread 5 of block 1 loaded the 40 that the host put into page 7 and stored 41, and the 40
// is still in page 7.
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
    dev.upload(&prompt, 1, 7);
    dev.upload(&own, 0, 3);
    dev.upload(&own, 1, 9);
    dev.upload(&cache, 7 * 16 + 5, 40);
    step::launch(&mut dev, 2, 16, &prompt, &own, &cache);
    assert(step::cache_cell(1, 5));
    let v = dev.download(&cache, 9 * 16 + 5);
    assert(v == 41);
    let w = dev.download(&cache, 7 * 16 + 5);
    assert(w == 40);
}

} // verus!
