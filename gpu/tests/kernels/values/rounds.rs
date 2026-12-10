// The number of rounds of a block is loaded from memory and differs between blocks: every
// block has its own number of barriers. What `n` rounds add up to is an induction, which the
// author does in a lemma about a cell seen phase by phase (`after_rounds`) and uses for the
// cell of every thread: `|p: int| at(s, p)[t]`. The host learns what two blocks with two
// and three rounds leave.
// CUDA:
//   __shared__ unsigned s[64];
//   unsigned base = blockIdx.x * blockDim.x;
//   unsigned n = cnt[blockIdx.x];
//   s[threadIdx.x] = x[base + threadIdx.x];
//   __syncthreads();
//   for (unsigned r = 0; r < n; r++) {
//     s[threadIdx.x] = s[threadIdx.x] + 1;
//     __syncthreads();
//   }
//   out[base + threadIdx.x] = s[threadIdx.x];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

/// `v` after `r` rounds.
pub open spec fn bumped(v: u32, r: nat) -> u32
    decreases r,
{
    if r == 0 {
        v
    } else {
        wadd(bumped(v, (r - 1) as nat), 1)
    }
}

/// A cell that every round adds 1 to. `cell(p)` is the cell when the block enters block
/// phase `p`; the rounds are the phases 1 to `r`.
pub proof fn after_rounds(cell: spec_fn(int) -> u32, r: nat)
    requires
        forall|p: int| 1 <= p <= r ==> cell(p + 1) == wadd(#[trigger] cell(p), 1),
    ensures
        cell(1 + r as int) == bumped(cell(1), r),
    decreases r,
{
    if r > 0 {
        after_rounds(cell, (r - 1) as nat);
    }
}

kernel fn bump(cnt: &Buf, x: &Buf, out: &Buf)
    requires
        block_dim() <= 64,
        block_idx() < cnt.len(),
        block_idx() * block_dim() + block_dim() <= x.len(),
        block_idx() * block_dim() + block_dim() <= out.len(),
        block_idx() * block_dim() + block_dim() <= u32::MAX,
    ensures
        forall|i: int| block_idx() * block_dim() <= i < block_idx() * block_dim() + block_dim()
            ==> #[trigger] out[i] == bumped(old(x)[i], old(cnt)[block_idx() as int] as nat)
        by {
            let n = old(cnt)[block_idx() as int] as nat;
            let base = block_idx() * block_dim();
            assert forall|i: int| base <= i < base + block_dim() implies #[trigger] out[i] == bumped(old(x)[i], n) by {
                let t = i - base;
                let cell = |p: int| at(s, p)[t];
                assert forall|p: int| 1 <= p <= n implies cell(p + 1) == wadd(#[trigger] cell(p), 1) by {}
                after_rounds(cell, n);
                assert(at(out, n + 2)[i] == at(s, n + 1)[t]);
            }
        },
{
    let s = shared_buf(64);
    let base = block_idx() * block_dim();
    let n = cnt[block_idx()];
    s[thread_idx()] = x[base + thread_idx()];
    sync_threads();
    for r in 0..n {
        s[thread_idx()] = s[thread_idx()].wrapping_add(1);
        sync_threads();
    }
    out[base + thread_idx()] = s[thread_idx()];
}

pub fn host() {
    let mut dev = Device::new();
    let cnt = dev.alloc(2);
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&cnt, 0, 2);
    dev.upload(&cnt, 1, 3);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 20);
    dev.upload(&x, 2, 30);
    dev.upload(&x, 3, 40);
    bump::launch(&mut dev, 2, 2, &cnt, &x, &out);
    assert(bump::block(0));
    assert(bump::block(1));
    proof {
        reveal_with_fuel(bumped, 5);
    }
    let a = dev.download(&out, 1);  // block 0: two rounds
    let b = dev.download(&out, 2);  // block 1: three rounds
    assert(a == 22);
    assert(b == 33);
}

} // verus!
