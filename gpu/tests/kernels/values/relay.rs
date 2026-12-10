// A value kept in a local and stored back in every round. The invariant names the local by
// the cell at the entry of the block phase: `v == entry(s)[thread_idx()]`. The store of a
// round then stores what the cell held when the round began, so no round changes a cell.
// The number of rounds is a parameter; that the rounds leave the input in `out` is the
// `ensures`, by an induction over a cell seen phase by phase.
// CUDA:
//   __shared__ unsigned s[64];
//   s[threadIdx.x] = x[threadIdx.x];
//   __syncthreads();
//   unsigned v = s[threadIdx.x];
//   for (unsigned r = 0; r < n; r++) {
//     s[threadIdx.x] = v;
//     __syncthreads();
//     v = s[threadIdx.x];
//   }
//   out[threadIdx.x] = v;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// A cell that no round changes. `cell(p)` is the cell when the block enters block phase
/// `p`; the rounds are the phases 1 to `r`.
pub proof fn unchanged(cell: spec_fn(int) -> u32, r: nat)
    requires
        forall|p: int| 1 <= p <= r ==> cell(p + 1) == #[trigger] cell(p),
    ensures
        cell(1 + r as int) == cell(1),
    decreases r,
{
    if r > 0 {
        unchanged(cell, (r - 1) as nat);
    }
}

kernel fn relay(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        64 <= x.len(),
        64 <= out.len(),
    ensures
        forall|i: int| 0 <= i < 64 ==> #[trigger] out[i] == old(x)[i]
        by {
            assert forall|i: int| 0 <= i < 64 implies #[trigger] out[i] == old(x)[i] by {
                let cell = |p: int| at(s, p)[i];
                assert forall|p: int| 1 <= p <= n implies cell(p + 1) == #[trigger] cell(p) by {}
                unchanged(cell, n as nat);
                assert(at(out, n + 2)[i] == at(s, n + 1)[i]);
                assert(at(s, 1)[i] == old(x)[i]);
            }
        },
{
    let s = shared_buf(64);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    let mut v: u32 = s[thread_idx()];
    for r in 0..n
        invariant
            v == entry(s)[thread_idx() as int],
    {
        s[thread_idx()] = v;
        sync_threads();
        v = s[thread_idx()];
    }
    out[thread_idx()] = v;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let out = dev.alloc(64);
    dev.upload(&x, 5, 77);
    relay::launch(&mut dev, 1, 64, 3, &x, &out);
    assert(relay::block(0));
    let a = dev.download(&out, 5);
    assert(a == 77);
}

} // verus!
