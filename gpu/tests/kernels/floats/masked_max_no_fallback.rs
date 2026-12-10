// The kernel of masked_max.rs with a host that claims the thread stored its local: minus
// infinity, for a column without a tile. The launch says the fallback was stored there,
// since the condition on the local chose it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

/// The device's maximum of cell `c` of the first `t` tiles of 64 cells, tile after tile.
pub open spec fn running_max(x: spec_fn(int) -> f32, c: nat, t: nat) -> f32
    decreases t,
{
    if t == 0 {
        neg_inf()
    } else {
        fmax(running_max(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}

kernel fn masked_max(n: u32, x: &Buf<f32>, fallback: &Buf<f32>, out: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        n <= 1000,
        n * 64 <= x.len(),
        64 <= fallback.len(),
        64 <= out.len(),
{
    let s = shared_buf::<f32>(64);
    let mut m: f32 = uint_as_float(0xff80_0000);
    for t in 0..n
        invariant
            m == running_max(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
    {
        s[thread_idx()] = x[t * 64 + thread_idx()];
        sync_threads();
        m = m.max(s[(thread_idx() + 1) % 64]);
        sync_threads();
    }
    let mut r = m;
    if float_as_uint(m) == 0xff80_0000 {
        r = fallback[thread_idx()];
    }
    out[thread_idx()] = r;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let fallback = dev.alloc(64);
    let out = dev.alloc(64);
    dev.upload(&fallback, 3, float_as_uint(0.25));
    // no tile: every column is as it started
    masked_max::launch(&mut dev, 1, 64, 0, &x, &fallback, &out);
    assert(masked_max::out_cell(0, 3));
    proof {
        reveal_with_fuel(running_max, 1);
        lemma_bits_of_f32(0xff80_0000);
    }
    let r = uint_as_float(dev.download(&out, 3));
    assert(r == neg_inf());  //~ ERROR[msg:assertion failed]
}

} // verus!
