// An `ensures` on a kernel whose stores the inference does not follow (here: a warp
// barrier). Nothing is known about what its phases leave in memory, so the clause cannot be
// checked: the kernel is rejected with the reason, and the clause is not taken on trust.
// CUDA: the kernel of tree_sum.rs, with `__syncwarp();` as its first statement
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

pub open spec fn tree8(x: spec_fn(int) -> u32) -> u32 {
    wadd(wadd(wadd(x(0), x(4)), wadd(x(2), x(6))), wadd(wadd(x(1), x(5)), wadd(x(3), x(7))))
}

kernel fn sum8(x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        8 <= x.len(),
        1 <= out.len(),
    ensures
        out[0] == tree8(|i: int| old(x)[i]) //~ ERROR[msg:`ensures` on a kernel whose stores the inference does not follow: the kernel has a warp barrier]
        by {
            assert forall|i: int| 0 <= i < 8 implies at(s, 1)[i] == old(x)[i] by {}
            assert forall|i: int| 0 <= i < 4 implies at(s, 2)[i] == wadd(at(s, 1)[i], at(s, 1)[i + 4]) by {}
            assert forall|i: int| 0 <= i < 2 implies at(s, 3)[i] == wadd(at(s, 2)[i], at(s, 2)[i + 2]) by {}
            assert(at(s, 4)[0] == wadd(at(s, 3)[0], at(s, 3)[1]));
        },
{
    let s = shared_buf(8);
    sync_warp();
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    let mut stride: u32 = 4;
    while stride > 0 {
        if thread_idx() < stride {
            s[thread_idx()] = s[thread_idx()].wrapping_add(s[thread_idx() + stride]);
        }
        sync_threads();
        stride = stride / 2;
    }
    if thread_idx() == 0 {
        out[0] = s[0];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(1);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    dev.upload(&x, 4, 5);
    dev.upload(&x, 5, 6);
    dev.upload(&x, 6, 7);
    dev.upload(&x, 7, 8);
    sum8::launch(&mut dev, 1, 8, &x, &out);
}

} // verus!
