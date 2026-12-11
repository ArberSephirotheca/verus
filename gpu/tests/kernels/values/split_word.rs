// The two halves of a word, with Rust's own operators: `w & 0xffff` and `w >> 16`. To the
// inference a mask is a remainder and a shift right is a quotient, and the body shows Verus
// that they are (its bit-vector solver), so the launch states the cells with `%` and `/` and
// the host computes with them.
// CUDA:
//   unsigned w = x[threadIdx.x];
//   lo[threadIdx.x] = w & 0xffff;
//   hi[threadIdx.x] = w >> 16;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn split(x: &Buf, lo: &Buf, hi: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= x.len(),
        block_dim() <= lo.len(),
        block_dim() <= hi.len(),
{
    let w = x[thread_idx()];
    lo[thread_idx()] = w & 0xffff;
    hi[thread_idx()] = w >> 16;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let lo = dev.alloc(2);
    let hi = dev.alloc(2);
    dev.upload(&x, 1, 0x1234_5678);
    split::launch(&mut dev, 1, 2, &x, &lo, &hi);
    assert(split::lo_cell(0, 1));
    assert(split::hi_cell(0, 1));
    let a = dev.download(&lo, 1);
    let b = dev.download(&hi, 1);
    assert(a == 0x5678);
    assert(b == 0x1234);
}

} // verus!
