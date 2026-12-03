// A kernel whose values the inference does not follow (a store in a loop) still says of the
// buffer it has no store to that it is as it was.
// CUDA:
//   for (unsigned j = 0; j < stride; ++j) m[threadIdx.x * stride + j] = src[j];
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn spread(stride: u32, src: &Buf, m: &Buf)
    requires
        grid_dim() == 1,
        stride <= src.len(),
        block_dim() * stride <= m.len(),
        block_dim() * stride <= u32::MAX,
{
    for j in 0..stride {
        proof {
            // the index is in bounds and does not overflow: a fact about products
            assert(thread_idx() * stride + stride <= block_dim() * stride) by (nonlinear_arith)
                requires
                    thread_idx() < block_dim(),
            ;
        }
        m[thread_idx() * stride + j] = src[j];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let src = dev.alloc(8);
    let m = dev.alloc(64);
    dev.upload(&src, 0, 7);
    spread::launch(&mut dev, 1, 8, 8, &src, &m);
    let a = dev.download(&src, 0);
    assert(a == 7);
}

} // verus!
