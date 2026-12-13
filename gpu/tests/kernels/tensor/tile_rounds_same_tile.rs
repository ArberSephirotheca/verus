// tile_rounds.rs with a wrong fetch: every round copies tile 0 again, where round `r` is to
// copy tile `r`. No access of it races and every lane takes part, so only what `s` holds
// can tell. The launch says the product on tile 0 for both steps, which the host can
// state; what the host of tile_rounds.rs expects, the product on tile 1 accumulated on
// the product on tile 0, is rejected at the claim.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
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
        cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);  // tile 0, in every round
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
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

/// Element (9, 3) after `n` rounds of this kernel: every round is a step of the device's
/// function on row 9 of tile 0.
pub open spec fn after(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, c0: f32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        c0
    } else {
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), after(qm, km, c0, (n - 1) as nat))
    }
}

/// Lane 5 holds element (9, 3) in the fourth element of its register.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
    ensures
        attend::mma_0_acc(qm, km, cm, n as int, 5, 3) == after(qm, km, f32_of_bits(cm((9 * 8 + 3) as int)), n),
    decreases n,
{
    reveal(attend::mma_0_d);
    if n > 0 {
        element_9_3(qm, km, cm, (n - 1) as nat);
        assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, n - 1, 0, 9, k)) =~= row(qm, 0, 9));
        assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, n - 1, 0, k, 3)) =~= row(km, 0, 3));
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
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(attend::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        element_9_3(qm, km, |i: int| before.mem(c.id(), i), 2);
        lemma_f32_of_its_bits(3.0f32);
        reveal_with_fuel(after, 3);
    }
    // what the launch says of this kernel: the product on tile 0, twice
    assert(r == mma_bf16_elem(
        9,
        3,
        row(qm, 0, 9),
        row(km, 0, 3),
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
    ));
    // what the host of tile_rounds.rs expects: the product on tile 1 accumulated on it
    assert(r == mma_bf16_elem( //~ ERROR[msg:assertion failed]
        9,
        3,
        row(qm, 128, 9),
        row(km, 0, 3),
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
    ));
}

} // verus!
