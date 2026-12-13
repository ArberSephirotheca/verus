// The kernel of tile_ahead_one.rs with a host that claims the tiles that the rounds fetch,
// where a round multiplies the tile that was fetched for it: tile 1 and then tile 2. The
// launch says tile 0 and then tile 1: rejected at the claim.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        128 * (tiles + 1) <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        sync_threads();
        cp_async16(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()]);
        cp_async_commit();
    }
    cp_async_wait(0);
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

/// Element (9, 3) after the tiles `0..n`: every tile is a step of the device's function, on
/// row 9 of the sixteen rows of that tile.
pub open spec fn after(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, c0: f32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        c0
    } else {
        mma_bf16_elem(9, 3, row(qm, 128 * (n - 1), 9), row(km, 0, 3), after(qm, km, c0, (n - 1) as nat))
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
        assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, n - 1, 0, 9, k)) =~= row(qm, 128 * (n - 1), 9));
        assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, n - 1, 0, k, 3)) =~= row(km, 0, 3));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(384);  // two tiles of sixteen rows, and the one that the last round fetches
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
    // (the tiles one too far)
    assert(r == mma_bf16_elem( //~ ERROR[msg:assertion failed]
        9,
        3,
        row(qm, 256, 9),
        row(km, 0, 3),
        mma_bf16_elem(9, 3, row(qm, 128, 9), row(km, 0, 3), 3.0f32),
    ));
}

} // verus!
