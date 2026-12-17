// The clauses of the kernel contradict each other, so its proof is empty: Verus also proves that no
// thread comes to the store. That is no reason to call the store claimed.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn nobody(o: &Buf)
    requires
        block_dim() == 32,
        block_dim() <= 16,
        block_idx() * block_dim() + block_dim() <= o.len(),
        o.len() <= 4096,
{
    o[block_idx() * block_dim() + thread_idx()] = 1;
}

} // verus!
