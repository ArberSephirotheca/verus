// The kernel of gather.rs with a host that, after filling the table, puts page 4 into
// entry 6: `kv` has four pages, and the launch is refused by the clause about `pt`.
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
    dev.upload(&pt, 6, 4);
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out); //~ ERROR[msg:launch of `gather`: the kernel requires `forall | i: int | 0 <= i < 8 ==> pt]
}

} // verus!
