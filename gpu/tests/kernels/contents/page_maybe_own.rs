// The kernel of page_after_own_store.rs with a contract that leaves open whether the page a
// block loads from is the page it stores into: no block loads from the page of ANOTHER
// block, so no two blocks race, and `prompt[b]` may be `own[b]`. The cell that a thread
// loads through `prompt` after the barrier is then the block's store or as it was, by what
// the tables hold. The kernel inference takes it to be as it was, and that no thread of the
// block stored to it cannot be shown of this contract: the kernel is rejected, at the store
// whose value is at stake. (One answer for every launch is what it follows; a kernel for
// both has to say which, in its contract.)
// CUDA:
//   __global__ void step(unsigned *prompt, unsigned *own, unsigned *entry, unsigned *cache, unsigned *out) {
//     unsigned shared = prompt[blockIdx.x], mine = own[blockIdx.x];
//     cache[mine * 16 + threadIdx.x] = entry[blockIdx.x * 16 + threadIdx.x];
//     __syncthreads();
//     out[blockIdx.x * 16 + threadIdx.x] = cache[shared * 16 + threadIdx.x] + cache[mine * 16 + threadIdx.x];
//   }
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
        forall|i: int, j: int| 0 <= i < prompt.len() && 0 <= j < own.len() && i != j ==> prompt[i] != own[j],
{
    let shared = prompt[block_idx()];
    let mine = own[block_idx()];
    cache[mine * 16 + thread_idx()] = entry[block_idx() * 16 + thread_idx()];
    sync_threads();
    let a = cache[shared * 16 + thread_idx()];
    let b = cache[mine * 16 + thread_idx()];
    out[block_idx() * 16 + thread_idx()] = a.wrapping_add(b); //~ ERROR[msg:that no thread of the block stores to that cell could not be shown from what the kernel requires]
}

} // verus!
