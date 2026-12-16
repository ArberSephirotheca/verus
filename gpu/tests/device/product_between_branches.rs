// Every lane takes part in the product, between two branches on the lane. LLVM, which does not know
// that the product belongs to the whole warp, copies it into the arms and drops the copy whose result
// nobody uses: eight lanes of 32 would execute it. The runtime keeps it in one place with a warp
// barrier (`rt_device.rs`), and `ptx.py` refuses the PTX without it (`ptx/product_in_one_arm.ptx`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn some_lanes(x: &Buf, y: &Buf, z: &Buf, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        x.len() == 32,
        y.len() == 32,
        z.len() == 32,
        out.len() == 32,
{
    let mut w = x[thread_idx()];
    if thread_idx() < 8 {
        w = y[thread_idx()];
        z[thread_idx()] = w;
    }
    let d = mma_bf16([0.0; 4], [w, w, w, w], [w, w]);
    if thread_idx() < 8 {
        out[thread_idx()] = d[0];
    }
}

/// With ones in every place of both matrices an element of the product is the sum of sixteen ones.
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(32);
    let y = dev.alloc(32);
    let z = dev.alloc(32);
    let out = dev.alloc(32);
    let mut i: u32 = 0;
    while i < 32
        invariant
            i <= 32,
            x.len() == 32 && y.len() == 32 && z.len() == 32 && out.len() == 32,
            !x.shared() && !y.shared() && !z.shared() && !out.shared(),
            dev.allocated() =~= set![x.id(), y.id(), z.id(), out.id()],
            x.id() != y.id() && x.id() != z.id() && x.id() != out.id(),
            y.id() != z.id() && y.id() != out.id() && z.id() != out.id(),
        decreases 32 - i,
    {
        dev.upload(&x, i, 0x3f803f80);
        dev.upload(&y, i, 0x3f803f80);
        i += 1;
    }
    some_lanes::launch(&mut dev, 1, 32, &x, &y, &z, &out);
    let r = dev.download(&out, 7);  // runs: 16.0, which is 0x41800000
}

} // verus!
