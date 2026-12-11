// The kernel of masked_gather.rs with a host that gives thread 1 an index that `x` does not
// have and claims that the thread stored what thread 0 stored all the same.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pick(n: u32, idx: &Buf, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= idx.len(),
        block_dim() <= out.len(),
        n == x.len(),
{
    let j = idx[thread_idx()];
    if j < n {
        out[thread_idx()] = x[j];
    }
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(4);
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    dev.upload(&idx, 0, 6);
    dev.upload(&idx, 1, 8);
    dev.upload(&x, 6, 41);
    dev.upload(&out, 1, 13);
    pick::launch(&mut dev, 1, 4, 8, &idx, &x, &out);
    assert(pick::out_cell(0, 1));
    let w = dev.download(&out, 1);
    assert(w == 41); //~ ERROR[msg:assertion failed]
}

} // verus!
