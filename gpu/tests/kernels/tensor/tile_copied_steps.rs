// A tile of A with 32 columns fetched into shared memory with asynchronous copies, and the
// product over it in two steps of sixteen columns, accumulated in the registers.
// Thread `t` copies 32 bytes in two copies: half `t % 2` of row `t / 2`, eight cells, sixteen
// BF16 elements. A row beyond the `rows` rows that `q` holds is not read: its copies have
// source size 0 and leave zeros. After the wait and the barrier, every lane loads its four
// registers of A from the tile in each step: the cells of step `i`, which the copies of
// other threads carried. The kernel states each word as that, for every step, and the host
// learns an element of the result as two steps of the device's function: on the two halves
// of a row of `q`, or on rows of zeros where the tile has none.
// PTX: cp.async.cg.shared.global with a source size, cp.async.commit_group,
// cp.async.wait_group 0, bar.sync, ld.shared, mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, kt: &Buf, s: &Buf<f32>, rows: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        rows >= 1,
        16 * rows <= q.len(),
        kt.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(256);
    let inside = thread_idx() / 2 < rows;
    cp_async16_zfill(&sq[8 * thread_idx()], &q[if inside { 8 * thread_idx() } else { 0 }], inside);
    cp_async16_zfill(&sq[8 * thread_idx() + 4], &q[if inside { 8 * thread_idx() + 4 } else { 0 }], inside);
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut d = [0.0; 4];
    for i in 0..2 {
        let a = [
            sq[g * 16 + i * 8 + t],
            sq[(g + 8) * 16 + i * 8 + t],
            sq[g * 16 + i * 8 + t + 4],
            sq[(g + 8) * 16 + i * 8 + t + 4],
        ];
        let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
        d = mma_bf16(d, a, b);
    }
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

/// The sixteen BF16 columns of step `i` of row `r` of a matrix of 32 columns in `m`: two
/// elements to a cell and sixteen cells to a row.
pub open spec fn step_of_row(m: spec_fn(int) -> u32, r: int, i: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(r * 16 + i * 8 + k / 2), (k % 2) as nat))
}

/// Row `j` of the tile of the keys of step `i`: eight cells to a row, 64 to a tile.
pub open spec fn key_row(m: spec_fn(int) -> u32, i: int, j: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(i * 64 + j * 8 + k / 2), (k % 2) as nat))
}

/// A row of sixteen zeros.
pub open spec fn zeros() -> Seq<u32> {
    Seq::new(16, |k: int| 0u32)
}

/// Element (1, 3), which lane 5 holds in the second element of its register. Row 1 is one
/// of the nine rows of `q`: step `i` adds the product of its columns of step `i`.
proof fn step_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires
        0 <= i < 2,
    ensures
        tile::mma_0_acc(qm, km, 9, i + 1, 5, 1) == mma_bf16_elem(
            1,
            3,
            step_of_row(qm, 1, i),
            key_row(km, i, 3),
            tile::mma_0_acc(qm, km, 9, i, 5, 1),
        ),
{
    reveal(tile::mma_0_d);
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, 9, i, 0, 1, k)) =~= step_of_row(qm, 1, i));
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, 9, i, 0, k, 3)) =~= key_row(km, i, 3));
}

/// Element (12, 3), which lane 17 holds in the fourth element of its register. Row 12 is
/// beyond the nine rows of `q`, and the tile holds zeros there in both steps.
proof fn step_12_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires
        0 <= i < 2,
    ensures
        tile::mma_0_acc(qm, km, 9, i + 1, 17, 3) == mma_bf16_elem(
            12,
            3,
            zeros(),
            key_row(km, i, 3),
            tile::mma_0_acc(qm, km, 9, i, 17, 3),
        ),
{
    reveal(tile::mma_0_d);
    assert(0u32 & 0xffff == 0) by (bit_vector);
    assert(0u32 >> 16 == 0) by (bit_vector);
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, 9, i, 0, 12, k)) =~= zeros());
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, 9, i, 0, k, 3)) =~= key_row(km, i, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(144);  // nine rows of sixteen cells
    let kt = dev.alloc(128);
    let s = dev.alloc(128);
    let ghost before = dev;
    tile::launch(&mut dev, 1, 32, &q, &kt, &s, 9);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    // element (1, 3) of the result is element 1 of the register of lane 5
    assert(tile::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 1 * 8 + 3));
    proof {
        step_1_3(qm, km, 0);
        step_1_3(qm, km, 1);
    }
    assert(r == mma_bf16_elem(
        1,
        3,
        step_of_row(qm, 1, 1),
        key_row(km, 1, 3),
        mma_bf16_elem(1, 3, step_of_row(qm, 1, 0), key_row(km, 0, 3), 0.0f32),
    ));
    // element (12, 3) is element 3 of the register of lane 17
    assert(tile::s_cell(0, 17));
    let z = uint_as_float(dev.download(&s, 12 * 8 + 3));
    proof {
        step_12_3(qm, km, 0);
        step_12_3(qm, km, 1);
    }
    assert(z == mma_bf16_elem(
        12,
        3,
        zeros(),
        key_row(km, 1, 3),
        mma_bf16_elem(12, 3, zeros(), key_row(km, 0, 3), 0.0f32),
    ));
}

} // verus!
