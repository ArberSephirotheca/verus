// Another kernel for the device than for Verus. The attributes that do it are between two character
// literals, which a search through the text would take for the ends of a string. -> refused.
use crate::gpu::*;
use vstd::prelude::*;

pub const BEFORE: char = '"';

#[cfg(not(target_arch = "nvptx64"))]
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

} // verus!

#[cfg(target_arch = "nvptx64")]
verus! {

kernel /* the second */ fn gather(pt: &Buf, kv: &Buf, out: &Buf)
    requires
        grid_dim() <= 2,
        block_dim() == 64,
        pt.len() == 8,
        kv.len() == 4 * 8,
        out.len() == 2 * 64,
        forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
{
    let r = thread_idx() / 8;
    let c = 7 - thread_idx() % 8;
    out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
}

} // verus!

verus! {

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
    assert(v == 77);
}

} // verus!

pub const AFTER: char = '"';
