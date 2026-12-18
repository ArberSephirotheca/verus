// One step of two sequences that continue one prompt. Block b stores its new entry into the
// page of a cache that `own[b]` names, waits at a barrier, and then every thread adds its cell
// of the page that `prompt[b]` names, which both blocks load from, and its cell of the
// block's own page (RFC 0013).
// CUDA:
//   __global__ void step(unsigned *prompt, unsigned *own, unsigned *entry, unsigned *cache, unsigned *out) {
//     unsigned shared = prompt[blockIdx.x], mine = own[blockIdx.x];
//     cache[mine * 16 + threadIdx.x] = entry[blockIdx.x * 16 + threadIdx.x];
//     __syncthreads();
//     out[blockIdx.x * 16 + threadIdx.x] = cache[shared * 16 + threadIdx.x] + cache[mine * 16 + threadIdx.x];
//   }
// After the barrier a cell of the cache that a table names is one that the block has stored
// to, or one that it has not: which, depends on what the tables hold. The kernel inference
// gives each load one answer, by how the store of the phase before names its cells. The load
// through `own`, as the store does: what the thread stored. The load through `prompt`, another
// buffer: as it was when the block started, and Verus proves of the contract (the last clause)
// that no thread of the block stored to that cell. The launch then says both to the host.
// The reference reports a race for the twin: it cannot be given a fact about what an array
// holds (the row KR19 of ../DISAGREEMENTS.md).
// The host: both blocks load from page 7, block 1 stores into page 9. Thread 5 of block 1
// added the 40 that the host put into page 7 and the 2 of its new entry.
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
    dev.upload(&entry, 16 + 5, 2);
    step::launch(&mut dev, 2, 16, &prompt, &own, &entry, &cache, &out);
    assert(step::out_cell(1, 5));
    let v = dev.download(&out, 16 + 5);
    assert(v == 42);
}

} // verus!
