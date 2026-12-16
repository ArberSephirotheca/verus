// The same operation on the same operands, once at run time and once with operands that the compiler
// knows. The host proves that the two results have the same bits.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn twice(x: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        x.len() == 32,
        out.len() == 64,
{
    let known = uint_as_float(0x7f80_0000);  // infinity
    let loaded = x[thread_idx()];
    out[thread_idx()] = loaded - loaded;
    out[thread_idx() + 32] = known - known;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(32);
    let out = dev.alloc(64);
    dev.upload(&x, 5, 0x7f80_0000);
    let ghost before = dev;
    twice::launch(&mut dev, 1, 32, &x, &out);
    assert(twice::out_cell(0, 5));
    let a = uint_as_float(dev.download(&out, 5));
    let b = uint_as_float(dev.download(&out, 37));
    let inf = uint_as_float(0x7f80_0000);
    assert(a == fsub(inf, inf));
    assert(b == fsub(inf, inf));
    assert(a == b);  // runs: 7fffffff both times
}

} // verus!
