// FN2  rejected: the kernel of FT2 with a host that claims the maximum taken in another order.
//
// The device took `fmax(fmax(-inf, 1.5 * 2.0), 0.5 * 2.0)`: tile 0 first. This host claims
// `fmax(fmax(-inf, 0.5 * 2.0), 1.5 * 2.0)`. The two may well be the same number; what the
// launch tells the host is which operations were applied to which values in which order, and
// nothing about `fmax` that would make the two equal.
#[path = "ft2_expansion_target_running_max.rs"]
mod ft2;

use crate::gpu::*;
use ft2::*;
use vstd::prelude::*;

verus! {

pub fn host_other_order() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    dev.upload(&x, 4, float_as_uint(1.5));
    dev.upload(&x, 68, float_as_uint(0.5));
    tile_max::launch(&mut dev, 1, 64, 2, 2.0, &x, &out);
    assert(tile_max::out_cell(0, 3));
    proof {
        reveal_with_fuel(running_max, 3);
    }
    let r = uint_as_float(dev.download(&out, 3));
    // tile 1 first: not what the device did
    assert(r == fmax(fmax(neg_inf(), fmul(0.5f32, 2.0f32)), fmul(1.5f32, 2.0f32))); //~ ERROR[msg:assertion failed]
}

} // verus!
