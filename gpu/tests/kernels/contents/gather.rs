// A gather through a page table (gpu/rfcs/0013): row r of a block is in the page of `kv`
// that `pt[r]` names, and every thread copies one cell of its row.
// CUDA:
//   __global__ void k(unsigned *pt, unsigned *kv, unsigned *out) {
//     unsigned r = threadIdx.x / 8, c = threadIdx.x % 8;
//     out[blockIdx.x * 64 + threadIdx.x] = kv[pt[r] * 8 + c];
//   }
// That the load of `kv` is in bounds is the last clause of the contract, a fact about what
// `pt` holds: nothing checks a page at run time. The host fills the table in a loop, and the
// launch asks it for the clause, of what the device holds at that moment.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
    requires
        grid_dim() <= 2,
        block_dim() == 64,
        pt.len() == 8,
        kv.len() == 4 * 8,
        out.len() == 2 * 64,
        forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
{
    let r = thread_idx() / 8;
    let c = thread_idx() % 8;
    out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
}

pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let out = dev.alloc(128);
    // row r is in page 3 * r mod 4
    let mut r: u32 = 0;
    while r < 8
        invariant
            r <= 8,
            pt.len() == 8,
            !pt.shared() && !kv.shared() && !out.shared(),
            dev.allocated().contains(pt.id()),
            dev.allocated().contains(kv.id()),
            dev.allocated().contains(out.id()),
            forall|i: int| 0 <= i < r ==> dev.mem(pt.id(), i) < 4,
        decreases 8 - r,
    {
        dev.upload(&pt, r, (3 * r) % 4);
        r += 1;
    }
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
}

} // verus!
