// tile_rows.rs on buffers of floats: a row beyond the rows of `x` is filled with zeros, and a
// cell of zero bits read as a float is +0.0. The host reads a float of `x` and the zero.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn fetch_rows(x: &Buf<f32>, out: &Buf<f32>, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() <= 16,
        block_dim() <= out.len(),
        rows >= 1,
        4 * rows <= x.len(),
{
    let s = shared_buf::<f32>(64);
    let inside = thread_idx() < rows;
    cp_async16_zfill(&s[4 * thread_idx()], &x[if inside { 4 * thread_idx() } else { 0 }], inside);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 2];
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    dev.upload(&x, 6, float_as_uint(2.5));
    fetch_rows::launch(&mut dev, 1, 4, &x, &out, 2);
    assert(fetch_rows::out_cell(0, 0));
    assert(fetch_rows::out_cell(0, 1));
    let a = uint_as_float(dev.download(&out, 0));
    let b = dev.download(&out, 1);
    assert(a == 2.5f32);  // out[0] == s[6] == x[6]
    assert(b == 0);  // out[1] == s[10]: the bits of a row beyond the two rows of x
}

} // verus!
