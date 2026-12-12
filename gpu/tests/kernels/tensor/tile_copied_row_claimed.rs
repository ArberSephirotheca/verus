// tensor/tile_copied.rs with a host that takes row 12 of the tile for row 12 of `q`. The
// kernel was launched on nine rows: the copies of rows 9 to 15 have source size 0, the tile
// holds zeros there, and what the device computed for element (12, 3) is the product with a
// row of zeros. The claim is rejected where it says what the row is.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        rows >= 1,
        8 * rows <= q.len(),
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let inside = thread_idx() / 2 < rows;
    cp_async16_zfill(&sq[4 * thread_idx()], &q[if inside { 4 * thread_idx() } else { 0 }], inside);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (12, 3), claimed of row 12 of `q`: the kernel did not read it, the tile holds zeros.
proof fn element_12_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tile::mma_0_d(qm, km, cm, 9, 0, 12, 3) == mma_bf16_elem(
            12,
            3,
            row(qm, 0, 12),
            row(km, 0, 3),
            f32_of_bits(cm((12 * 8 + 3) as int)),
        ),
{
    reveal(tile::mma_0_d);
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 9, 0, 12, k)) =~= row(qm, 0, 12));  //~ ERROR[msg:assertion failed]
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 9, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(72);  // nine rows of eight cells
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s, 9);
}

} // verus!
