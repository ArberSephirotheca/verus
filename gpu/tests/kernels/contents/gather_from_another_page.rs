// The kernel and the host of gather.rs, with a host that reads the cell of thread 13 of
// block 1 and claims the value that it put in page 1. The table that it uploaded says that
// row 1 is in page 3.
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
            pt.len() == 8 && kv.len() == 32 && out.len() == 128,
            !pt.shared() && !kv.shared() && !out.shared(),
            dev.allocated().contains(pt.id()),
            dev.allocated().contains(kv.id()),
            dev.allocated().contains(out.id()),
            forall|i: int| 0 <= i < r ==> dev.mem(pt.id(), i) == (3 * i) % 4,
        decreases 8 - r,
    {
        dev.upload(&pt, r, (3 * r) % 4);
        r += 1;
    }
    dev.upload(&kv, 1 * 8 + 5, 55);
    dev.upload(&kv, 3 * 8 + 5, 77);
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
    assert(gather::out_cell(1, 13));
    let v = dev.download(&out, 64 + 13);
    assert(v == 55); //~ ERROR[msg:assertion failed]
}

} // verus!
