// tensor/tile_rounds.rs with the fetch running ahead of the products, as the loop over
// the tiles of the attention kernel this port aims at has it: per round a tile of keys and
// a tile of values, each fetched by a loop of 16-byte copies and each an operand of a
// product. While the warp multiplies the keys of tile r its values are still in flight,
// and while it multiplies the values the keys of tile r + 1 are; the values of a tile
// beyond the last are zeros.
// The author writes no invariant. A lane's fragment of a tile is what the copies of the
// round before carried, and in the first round what the copies before the loop did: the
// two carry the same cells of the tile of the round that loads them, so a word of a
// product is one value whichever the round is. A copy of values takes its source only
// while there is a tile after this one; every tile that a round multiplies was taken.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes each instruction; `s` and `o` hold what the rounds accumulated, and the host
// learns element (9, 3) of each after two tiles: the product on tile 1 accumulated on the
// product on tile 0, of the keys and of the values.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, k: &Buf, v: &Buf, c: &Buf<f32>, s: &Buf<f32>, o: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        q.len() == 64,
        256 * (tiles + 1) <= k.len(),
        256 * (tiles + 1) <= v.len(),
        c.len() == 128,
        s.len() == 128,
        o.len() == 128,
{
    let sk = shared_buf(256);
    let sv = shared_buf(256);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [q[g * 8 + t], q[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let mut out = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    for j in 0..2 {
        cp_async16(&sk[8 * thread_idx() + 4 * j], &k[8 * thread_idx() + 4 * j]);
    }
    cp_async_commit();
    for j in 0..2 {
        cp_async16_zfill(&sv[8 * thread_idx() + 4 * j], &v[8 * thread_idx() + 4 * j], true);
    }
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(1);
        sync_threads();
        let a = [sk[g * 8 + t], sk[(g + 8) * 8 + t], sk[g * 8 + t + 4], sk[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        sync_threads();
        for j in 0..2 {
            cp_async16(&sk[8 * thread_idx() + 4 * j], &k[256 * (r + 1) + 8 * thread_idx() + 4 * j]);
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        let w = [sv[g * 8 + t], sv[(g + 8) * 8 + t], sv[g * 8 + t + 4], sv[(g + 8) * 8 + t + 4]];
        out = mma_bf16(out, w, b);
        sync_threads();
        for j in 0..2 {
            cp_async16_zfill(&sv[8 * thread_idx() + 4 * j], &v[256 * (r + 1) + 8 * thread_idx() + 4 * j], r + 1 < tiles);
        }
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
    o[g * 8 + 2 * t] = out[0];
    o[g * 8 + 2 * t + 1] = out[1];
    o[(g + 8) * 8 + 2 * t] = out[2];
    o[(g + 8) * 8 + 2 * t + 1] = out[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) after the tiles `0..n` of `m`, of 256 cells each: every tile is a step of
/// the device's function, on row 9 of the sixteen rows of that tile.
pub open spec fn after(m: spec_fn(int) -> u32, qm: spec_fn(int) -> u32, c0: f32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        c0
    } else {
        mma_bf16_elem(9, 3, row(m, 256 * (n - 1), 9), row(qm, 0, 3), after(m, qm, c0, (n - 1) as nat))
    }
}

/// Lane 5 holds element (9, 3) of the product on the keys in the fourth element of its
/// register.
proof fn keys_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
    ensures
        attend::mma_0_acc(qm, km, cm, n as int, 5, 3) == after(km, qm, f32_of_bits(cm((9 * 8 + 3) as int)), n),
    decreases n,
{
    reveal(attend::mma_0_d);
    if n > 0 {
        keys_9_3(qm, km, cm, (n - 1) as nat);
        assert(Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, n - 1, 0, 9, k)) =~= row(km, 256 * (n - 1), 9));
        assert(Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, n - 1, 0, k, 3)) =~= row(qm, 0, 3));
    }
}

/// And of the product on the values.
proof fn values_9_3(qm: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
    ensures
        attend::mma_1_acc(qm, vm, cm, n as int, 5, 3) == after(vm, qm, f32_of_bits(cm((9 * 8 + 3) as int)), n),
    decreases n,
{
    reveal(attend::mma_1_d);
    if n > 0 {
        values_9_3(qm, vm, cm, (n - 1) as nat);
        assert(Seq::new(16, |k: int| attend::mma_1_a(qm, vm, cm, n - 1, 0, 9, k)) =~= row(vm, 256 * (n - 1), 9));
        assert(Seq::new(16, |k: int| attend::mma_1_b(qm, vm, cm, n - 1, 0, k, 3)) =~= row(qm, 0, 3));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(64);
    // two tiles, and the one that the last round fetches and no round multiplies
    let k = dev.alloc(768);
    let v = dev.alloc(768);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let o = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &v, &c, &s, &o, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let ghost vm = |i: int| before.mem(v.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    // element (9, 3) of each result is element 3 of the fragment of lane 5
    assert(attend::s_cell(0, 5));
    assert(attend::o_cell(0, 5));
    let x = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let y = uint_as_float(dev.download(&o, 9 * 8 + 3));
    proof {
        keys_9_3(qm, km, cm, 2);
        values_9_3(qm, vm, cm, 2);
        lemma_f32_of_its_bits(3.0f32);
        reveal_with_fuel(after, 3);
    }
    // the product on tile 0, then the product on tile 1 accumulated on it
    assert(x == mma_bf16_elem(
        9,
        3,
        row(km, 256, 9),
        row(qm, 0, 3),
        mma_bf16_elem(9, 3, row(km, 0, 9), row(qm, 0, 3), 3.0f32),
    ));
    assert(y == mma_bf16_elem(
        9,
        3,
        row(vm, 256, 9),
        row(qm, 0, 3),
        mma_bf16_elem(9, 3, row(vm, 0, 9), row(qm, 0, 3), 3.0f32),
    ));
}

} // verus!
