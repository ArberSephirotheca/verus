// The kernel of rounds_max.rs in a block of 48 threads: its second warp is short. What a
// shuffle gives a lane is followed where the kernel itself says that the block is made of
// complete warps: a clause of the contract is `block_dim() == N` for a literal multiple of
// 32, or `block_dim() % 32 == 0`, or the loop has a multiply-accumulate (which the model
// accepts of a complete warp only). A lane of a short warp may name a lane that is no thread
// of the block, and what it then gets is anything. Here nothing says so: the kernel is
// checked for data races and for the participation of every lane, as before, and what it
// stores is not followed (`gpu/x followed`: `store-value`).
//@ oracle: --subgroup-size=32 --block-dim=48
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pair_max(x: &Buf<f32>, out: &Buf<f32>, rounds: u32)
    requires
        grid_dim() == 1,
        block_dim() == 48,
        rounds <= 4,
        64 * rounds <= x.len(),
        64 <= out.len(),
{
    let mut m: f32 = uint_as_float(0xff80_0000);
    for r in 0..rounds {
        let v = x[64 * r + thread_idx()];
        let w = v.max(shfl_xor(v, 1));
        m = m.max(w);
    }
    out[thread_idx()] = m;
}

} // verus!
