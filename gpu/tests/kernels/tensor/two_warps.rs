// tensor/tile.rs for a block of two warps: warp `w` multiplies tile `w` of each buffer. What
// the kernel says every lane supplies is a function of the thread, so it is about the lanes
// of each warp; the host asks about an element of the second. The kernel stores rows 0 to 7
// of each result (two of the four elements of a fragment).
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tiles(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 64,
        q.len() == 256,
        kt.len() == 128,
        c.len() == 256,
        s.len() == 256,
{
    let w = thread_idx() / 32;
    let g = thread_idx() % 32 / 4;
    let t = thread_idx() % 4;
    let a = [
        q[w * 128 + g * 8 + t],
        q[w * 128 + (g + 8) * 8 + t],
        q[w * 128 + g * 8 + t + 4],
        q[w * 128 + (g + 8) * 8 + t + 4],
    ];
    let b = [kt[w * 64 + g * 8 + t], kt[w * 64 + g * 8 + t + 4]];
    let acc = [
        c[w * 128 + g * 8 + 2 * t],
        c[w * 128 + g * 8 + 2 * t + 1],
        c[w * 128 + (g + 8) * 8 + 2 * t],
        c[w * 128 + (g + 8) * 8 + 2 * t + 1],
    ];
    let d = mma_bf16(acc, a, b);
    s[w * 128 + g * 8 + 2 * t] = d[0];
    s[w * 128 + g * 8 + 2 * t + 1] = d[1];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (1, 3) of what warp 1 computes: from the second tile of each buffer.
proof fn element_1_3_of_warp_1(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tiles::mma_0_d(qm, km, cm, 1, 1, 3) == mma_bf16_elem(1, 3, row(qm, 128, 1), row(km, 64, 3), f32_of_bits(cm((128 + 1 * 8 + 3) as int))),
{
    reveal(tiles::mma_0_d);
    assert(Seq::new(16, |k: int| tiles::mma_0_a(qm, km, cm, 1, 1, k)) =~= row(qm, 128, 1));
    assert(Seq::new(16, |k: int| tiles::mma_0_b(qm, km, cm, 1, k, 3)) =~= row(km, 64, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(256);
    let kt = dev.alloc(128);
    let c = dev.alloc(256);
    let s = dev.alloc(256);
    dev.upload(&c, 128 + 1 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    tiles::launch(&mut dev, 1, 64, &q, &kt, &c, &s);
    // element (1, 3) of the second tile is element 1 of the fragment of lane 5 of warp 1
    assert(tiles::s_cell(0, 37));
    let r = uint_as_float(dev.download(&s, 128 + 1 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_1_3_of_warp_1(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(1, 3, row(qm, 128, 1), row(km, 64, 3), 3.0f32));
}

} // verus!
