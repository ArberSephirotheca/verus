// The tile of the keys as the B of the product, fetched by a loop of asynchronous copies.
// Column `j` of B is row `j` of the stored keys: eight cells, two copies of 16 bytes by
// thread `j`. The kernel is launched on `n` rows of keys; a column beyond them is not read
// and holds zeros (a source size of 0). The lanes of a group load the two registers of
// their column from the tile, and the host learns an element of the result in terms of a
// row of `q` and a row of `k`, or a row of zeros for a column that has no key.
// CUDA:
//   if (threadIdx.x < 8) {
//     bool in = threadIdx.x < n;
//     for (unsigned h = 0; h < 2; ++h)
//       cp_async16_zfill(&sk[8 * threadIdx.x + 4 * h], &k[in ? 8 * threadIdx.x + 4 * h : 0], in);
//   }
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, n: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        n >= 1,
        8 * n <= k.len(),
        c.len() == 128,
        s.len() == 128,
{
    let sk = shared_buf(64);
    if thread_idx() < 8 {
        let inside = thread_idx() < n;
        for h in 0..2 {
            cp_async16_zfill(&sk[8 * thread_idx() + 4 * h], &k[if inside { 8 * thread_idx() + 4 * h } else { 0 }], inside);
        }
    }
    cp_async_commit();
    cp_async_wait(0);
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [sk[g * 8 + t], sk[g * 8 + t + 4]];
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

/// Element (9, 3): column 3 of B is row 3 of the five rows of `k`.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        attend::mma_0_d(qm, km, cm, 5, 0, 9, 3) == mma_bf16_elem(
            9,
            3,
            row(qm, 0, 9),
            row(km, 0, 3),
            f32_of_bits(cm((9 * 8 + 3) as int)),
        ),
{
    assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, 5, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, 5, 0, k, 3)) =~= row(km, 0, 3));
}

/// Element (9, 6): column 6 is beyond the five rows of `k`, and the tile holds zeros there.
proof fn element_9_6(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        attend::mma_0_d(qm, km, cm, 5, 0, 9, 6) == mma_bf16_elem(
            9,
            6,
            row(qm, 0, 9),
            zeros(),
            f32_of_bits(cm((9 * 8 + 6) as int)),
        ),
{
    assert(0u32 & 0xffff == 0) by (bit_vector);
    assert(0u32 >> 16 == 0) by (bit_vector);
    assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, 5, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, 5, 0, k, 6)) =~= zeros());
}

pub fn host() {
    // The definition of an element of the product stays folded here: the lemmas above say
    // what the host needs of it. Unfolded, what this function costs the solver depends on
    // the solver's seed: 0.1 units under most, more than 100 under some.
    hide(attend::mma_0_d);
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let k = dev.alloc(40);  // five rows of eight cells
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 5);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(attend::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        element_9_3(qm, km, cm);
    }
    assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), f32_of_bits(cm(75))));
    // element (9, 6) is element 2 of the fragment of lane 7
    assert(attend::s_cell(0, 7));
    let z = uint_as_float(dev.download(&s, 9 * 8 + 6));
    proof {
        element_9_6(qm, km, cm);
    }
    assert(z == mma_bf16_elem(9, 6, row(qm, 0, 9), zeros(), f32_of_bits(cm(78))));
}

} // verus!
