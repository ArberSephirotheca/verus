// A tree reduction over floats: two rounds, each between two barriers, halve the number of
// partial maxima. The kernel states what the rounds add up to (`ensures`) and proves it
// round by round (`by`), as for integers (values/tree_sum.rs): `at(s, p)[i]` is a float, the
// cell of `s` when the block enters block phase `p`. The clause names the pairs in the order
// in which the kernel takes them, (0, 2) and (1, 3).
// CUDA:
//   __shared__ float s[4];
//   s[threadIdx.x] = x[threadIdx.x];
//   __syncthreads();
//   for (unsigned stride = 2; stride > 0; stride /= 2) {
//     if (threadIdx.x < stride) { s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + stride]); }
//     __syncthreads();
//   }
//   if (threadIdx.x == 0) { out[0] = s[0]; }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn max4(x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= x.len(),
        1 <= out.len(),
    ensures
        out[0] == fmax(fmax(old(x)[0], old(x)[2]), fmax(old(x)[1], old(x)[3]))
        by {
            assert forall|i: int| 0 <= i < 4 implies at(s, 1)[i] == old(x)[i] by {}
            assert forall|i: int| 0 <= i < 2 implies at(s, 2)[i] == fmax(at(s, 1)[i], at(s, 1)[i + 2]) by {}
            assert(at(s, 3)[0] == fmax(at(s, 2)[0], at(s, 2)[1]));
        },
{
    let s = shared_buf::<f32>(4);
    s[thread_idx()] = x[thread_idx()];
    sync_threads();
    let mut stride: u32 = 2;
    while stride > 0 {
        if thread_idx() < stride {
            s[thread_idx()] = s[thread_idx()].max(s[thread_idx() + stride]);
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
    let x = dev.alloc(4);
    let out = dev.alloc(1);
    dev.upload(&x, 0, float_as_uint(1.0));
    dev.upload(&x, 1, float_as_uint(4.0));
    dev.upload(&x, 2, float_as_uint(3.0));
    dev.upload(&x, 3, float_as_uint(2.0));
    max4::launch(&mut dev, 1, 4, &x, &out);
    assert(max4::block(0));
    let r = uint_as_float(dev.download(&out, 0));
    assert(r == fmax(fmax(1.0f32, 3.0f32), fmax(4.0f32, 2.0f32)));
}

} // verus!
