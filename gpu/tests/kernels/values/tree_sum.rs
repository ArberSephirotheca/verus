// A tree reduction: three rounds, each between two barriers, halve the number of partial
// sums. What the rounds add up to is not something the launch derives; the kernel states it
// (`ensures`) and proves it (`by`), round by round: `at(s, p)[i]` is cell `i` of `s` when the
// block enters block phase `p`, and what a store of the phase before left there is known.
// The host then learns the sum from the launch.
// CUDA:
//   __shared__ unsigned s[8];
//   s[threadIdx.x] = x[threadIdx.x];
//   __syncthreads();
//   for (unsigned stride = 4; stride > 0; stride /= 2) {
//     if (threadIdx.x < stride) { s[threadIdx.x] += s[threadIdx.x + stride]; }
//     __syncthreads();
//   }
//   if (threadIdx.x == 0) { out[0] = s[0]; }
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
        out[0] == tree8(|i: int| old(x)[i])
        by {
            assert forall|i: int| 0 <= i < 8 implies at(s, 1)[i] == old(x)[i] by {}
            assert forall|i: int| 0 <= i < 4 implies at(s, 2)[i] == wadd(at(s, 1)[i], at(s, 1)[i + 4]) by {}
            assert forall|i: int| 0 <= i < 2 implies at(s, 3)[i] == wadd(at(s, 2)[i], at(s, 2)[i + 2]) by {}
            assert(at(s, 4)[0] == wadd(at(s, 3)[0], at(s, 3)[1]));
        },
{
    let s = shared_buf(8);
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
    assert(sum8::block(0));
    let total = dev.download(&out, 0);
    assert(total == 36);
}

} // verus!
