// tile_rounds.rs with a register that every round scales between two products: the two
// elements of a lane's first row by a half, the two of its second row by a parameter of the
// kernel. The author writes no invariant (RFC 0015, stage 3): the register at the head of a
// round is `mma_0_acc`, by elements what the round before left of the lane's fragment of its
// product (`mma_0_frag`) and the factor, and the kernel's lemmas unfold a round
// (`mma_0_acc_is`) and say the fragment as the device's function (`mma_0_frag_is`).
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the instruction; the host learns element (9, 3) after two tiles: the product on
// tile 1, on what the product on tile 0 left by the factor, by the factor again.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32, f: f32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        128 * tiles <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for r in 0..tiles {
        cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        acc = [acc[0] * 0.5, acc[1] * 0.5, acc[2] * f, acc[3] * f];
        sync_threads();
    }
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) before tile `n`: what the host supplied, then the product on the tile
/// before by the factor.
pub open spec fn scaled(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, c0: f32, f: f32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        c0
    } else {
        fmul(
            mma_bf16_elem(9, 3, row(qm, 128 * (n - 1), 9), row(km, 0, 3), scaled(qm, km, c0, f, (n - 1) as nat)),
            f,
        )
    }
}

/// Lane 5 holds element (9, 3) in the fourth element of its register.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, f: f32, n: nat)
    ensures
        attend::mma_0_acc(qm, km, cm, f, n as int, 5, 3) == scaled(qm, km, f32_of_bits(cm(75)), f, n),
    decreases n,
{
    attend::mma_0_acc_is(qm, km, cm, f, n as int, 5);
    if n > 0 {
        element_9_3(qm, km, cm, f, (n - 1) as nat);
        attend::mma_0_frag_is(qm, km, cm, f, n - 1, 5, 3);
        assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, f, n - 1, 0, 9, k)) =~= row(qm, 128 * (n - 1), 9));
        assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, f, n - 1, 0, k, 3)) =~= row(km, 0, 3));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(256);  // two tiles of sixteen rows
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2, 0.25);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    assert(attend::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        element_9_3(qm, km, cm, 0.25f32, 2);
        lemma_f32_of_its_bits(3.0f32);
        reveal_with_fuel(scaled, 3);
    }
    assert(r == fmul(
        mma_bf16_elem(
            9,
            3,
            row(qm, 128, 9),
            row(km, 0, 3),
            fmul(mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32), 0.25f32),
        ),
        0.25f32,
    ));
}

} // verus!
