// The kernel of shared_page.rs without the clause that says that no block loads from a page
// that a block stores to. Block 1 may then load from the page that block 0 stores into, and
// what it loads depends on which of the two runs first: a race between blocks.
// CUDA:
//   __global__ void step(unsigned *prompt, unsigned *own, unsigned *cache) {
//     unsigned from = prompt[blockIdx.x], to = own[blockIdx.x];
//     cache[to * 16 + threadIdx.x] = cache[from * 16 + threadIdx.x] + blockIdx.x;
//   }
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
        forall|i: int, j: int| 0 <= i < j < own.len() ==> own[i] != own[j],
{
    let from = prompt[block_idx()];
    let to = own[block_idx()];
    cache[to * 16 + thread_idx()] = cache[from * 16 + thread_idx()].wrapping_add(block_idx()); //~ ERROR[msg:can touch the same cell of `cache` from two blocks]
}

} // verus!
