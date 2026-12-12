// The tile of A fetched into shared memory with asynchronous copies, and the product on it.
// Thread `t` copies 16 bytes: half `t % 2` of row `t / 2`, four cells, eight BF16 elements. A
// row beyond the `rows` rows that `q` holds is not read: its copy has source size 0 and
// leaves zeros. After the wait and the barrier, every lane loads its four registers of A
// from the tile. What it finds there is what the copy of another thread carried, and the
// kernel states the word as that: a cell of `q`, or zero. The host learns an element of the
// result in terms of a row of `q`, and of a row of zeros where the tile has none.
// PTX: cp.async.cg.shared.global with a source size, cp.async.commit_group,
// cp.async.wait_group 0, bar.sync, ld.shared, mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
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

/// A row of sixteen zeros.
pub open spec fn zeros() -> Seq<u32> {
    Seq::new(16, |k: int| 0u32)
}

/// Element (1, 3): row 1 is one of the nine rows of `q`.
proof fn element_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tile::mma_0_d(qm, km, cm, 9, 0, 1, 3) == mma_bf16_elem(
            1,
            3,
            row(qm, 0, 1),
            row(km, 0, 3),
            f32_of_bits(cm((1 * 8 + 3) as int)),
        ),
{
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 9, 0, 1, k)) =~= row(qm, 0, 1));
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 9, 0, k, 3)) =~= row(km, 0, 3));
}

/// Element (12, 3): row 12 is beyond the nine rows of `q`, and the tile holds zeros there.
proof fn element_12_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tile::mma_0_d(qm, km, cm, 9, 0, 12, 3) == mma_bf16_elem(
            12,
            3,
            zeros(),
            row(km, 0, 3),
            f32_of_bits(cm((12 * 8 + 3) as int)),
        ),
{
    assert(0u32 & 0xffff == 0) by (bit_vector);
    assert(0u32 >> 16 == 0) by (bit_vector);
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 9, 0, 12, k)) =~= zeros());
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 9, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    // The definition of an element of the product stays folded here: the lemmas above say
    // what the host needs of it. Unfolded, what this function costs the solver depends on
    // the solver's seed: 0.1 units under most, more than 100 under some.
    hide(tile::mma_0_d);
    let mut dev = Device::new();
    let q = dev.alloc(72);  // nine rows of eight cells
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 1 * 8 + 3, float_as_uint(3.0));
    dev.upload(&c, 12 * 8 + 3, float_as_uint(5.0));
    let ghost before = dev;
    tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s, 9);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    // element (1, 3) of the result is element 1 of the fragment of lane 5
    assert(tile::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 1 * 8 + 3));
    proof {
        element_1_3(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(1, 3, row(qm, 0, 1), row(km, 0, 3), 3.0f32));
    // element (12, 3) is element 3 of the fragment of lane 17
    assert(tile::s_cell(0, 17));
    let z = uint_as_float(dev.download(&s, 12 * 8 + 3));
    proof {
        element_12_3(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(5.0f32);
    }
    assert(z == mma_bf16_elem(12, 3, zeros(), row(km, 0, 3), 5.0f32));
}

} // verus!
