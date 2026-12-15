// One head of attention over the tiles of a cache, with the normalisation that keeps the
// weights in range: a round finds the maximum of each query's scores on its tile across the
// four lanes that hold them, takes the running maximum over the tiles, rescales what was
// accumulated so far to it, makes the weights 2^(score - maximum), keeps their sum besides,
// and accumulates the weights times the values. After the last tile the output is divided
// by the sum of the weights. The author writes no invariant. What a round computes goes
// around in a circle that the expansion opens by the order of the steps: the first two
// products are values of the round, the maxima are made of them and of the maximum before,
// the register and the multiplicand of the third product are made of the maxima, and what
// the next round finds is made of all of these (`m1_at`, `d1_at`, `mma_2_acc`).
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the three products and the eight shuffles; `o` holds what the rounds leave,
// divided, and the host learns element (9, 3) after two tiles in terms of the scores.
// The device's maximum and sum are not assumed to commute or to associate: each is stated
// as the lane takes it that uses it.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, three times a round; shfl.sync;
// max.f32, ex2.approx.f32, div.f32; cvt.rn.bf16.f32 (as the instruction the conversion
// stands for). No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, kt: &Buf, vt: &Buf, o: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        q.len() == 128,
        128 * tiles <= kt.len(),
        128 * tiles <= vt.len(),
        o.len() == 128,
{
    let sk = shared_buf(128);
    let sv = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let mut acc = [0.0; 4];
    let mut m0: f32 = uint_as_float(0xff80_0000);
    let mut m1: f32 = uint_as_float(0xff80_0000);
    let mut d0: f32 = 0.0;
    let mut d1: f32 = 0.0;
    for r in 0..tiles {
        cp_async16(&sk[4 * thread_idx()], &kt[128 * r + 4 * thread_idx()]);
        cp_async16(&sv[4 * thread_idx()], &vt[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let k0 = [sk[g * 8 + t], sk[g * 8 + t + 4]];
        let k1 = [sk[(g + 8) * 8 + t], sk[(g + 8) * 8 + t + 4]];
        let s0 = mma_bf16([0.0; 4], a, k0);
        let s1 = mma_bf16([0.0; 4], a, k1);
        // the maximum of each of the lane's two rows over the sixteen keys of the tile
        let mut n0 = s0[0].max(s0[1]).max(s1[0].max(s1[1]));
        let mut n1 = s0[2].max(s0[3]).max(s1[2].max(s1[3]));
        n0 = n0.max(shfl_xor(n0, 1));
        n0 = n0.max(shfl_xor(n0, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        // what was accumulated so far, rescaled to the new maximum
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
        // the sum of the weights of each row over the sixteen keys of the tile
        let mut w0 = (s0[0] - m0).exp2() + (s0[1] - m0).exp2() + (s1[0] - m0).exp2() + (s1[1] - m0).exp2();
        let mut w1 = (s0[2] - m1).exp2() + (s0[3] - m1).exp2() + (s1[2] - m1).exp2() + (s1[3] - m1).exp2();
        w0 = w0 + shfl_xor(w0, 1);
        w0 = w0 + shfl_xor(w0, 2);
        w1 = w1 + shfl_xor(w1, 1);
        w1 = w1 + shfl_xor(w1, 2);
        d0 = d0 * f0 + w0;
        d1 = d1 * f1 + w1;
        // the weights of the round, relative to the maximum
        let p = [
            f_to_bf16((s0[0] - m0).exp2()) | (f_to_bf16((s0[1] - m0).exp2()) << 16),
            f_to_bf16((s0[2] - m1).exp2()) | (f_to_bf16((s0[3] - m1).exp2()) << 16),
            f_to_bf16((s1[0] - m0).exp2()) | (f_to_bf16((s1[1] - m0).exp2()) << 16),
            f_to_bf16((s1[2] - m1).exp2()) | (f_to_bf16((s1[3] - m1).exp2()) << 16),
        ];
        let v = [sv[g * 8 + t], sv[g * 8 + t + 4]];
        acc = mma_bf16(acc, p, v);
        sync_threads();
    }
    o[g * 8 + 2 * t] = acc[0] / d0;
    o[g * 8 + 2 * t + 1] = acc[1] / d0;
    o[(g + 8) * 8 + 2 * t] = acc[2] / d1;
    o[(g + 8) * 8 + 2 * t + 1] = acc[3] / d1;
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// The score of query `r` against key `k` of tile `n`: a tile is 128 cells of `km`, keys 0
/// to 7 its first 64 cells and keys 8 to 15 the next 64.
pub open spec fn score(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, r: int, k: int) -> f32 {
    mma_bf16_elem(r, k % 8, row(qm, 0, r), row(km, 128 * n + (k / 8) * 64, k % 8), 0.0f32)
}

/// Query 9 is held by the lanes 4 to 7 of the warp. Lane `4 + t` has its scores against the
/// keys `2t`, `2t + 1`, `2t + 8` and `2t + 9` of a tile. `beside(t)` is the lane that a shuffle by
/// 1 names, `across(t)` the one that a shuffle by 2 names.
pub open spec fn beside(t: int) -> int {
    if t % 2 == 0 { t + 1 } else { t - 1 }
}

pub open spec fn across(t: int) -> int {
    (t + 2) % 4
}

/// The maximum of the scores of query 9 on tile `n`, as lane `4 + t` takes it: of its own four,
/// with the lane beside it, with the two lanes across.
pub open spec fn own_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, t: int) -> f32 {
    fmax(
        fmax(score(qm, km, n, 9, 2 * t), score(qm, km, n, 9, 2 * t + 1)),
        fmax(score(qm, km, n, 9, 2 * t + 8), score(qm, km, n, 9, 2 * t + 9)),
    )
}

pub open spec fn pair_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, t: int) -> f32 {
    fmax(own_max(qm, km, n, t), own_max(qm, km, n, beside(t)))
}

pub open spec fn tile_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, t: int) -> f32 {
    fmax(pair_max(qm, km, n, t), pair_max(qm, km, n, across(t)))
}

/// The running maximum after the tiles `0..n`, as that lane has it.
pub open spec fn top(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int) -> f32
    decreases n,
{
    if n == 0 {
        f32_of_bits(0xff80_0000)
    } else {
        fmax(top(qm, km, (n - 1) as nat, t), tile_max(qm, km, n - 1, t))
    }
}

/// What the lane multiplies by when the running maximum goes from before tile `n` to after it.
pub open spec fn factor(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int) -> f32 {
    fexp2(fsub(top(qm, km, n, t), top(qm, km, n + 1, t)))
}

/// The weight of key `k` of tile `n` for query 9, relative to the maximum after that tile.
pub open spec fn weight(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, k: int) -> f32 {
    fexp2(fsub(score(qm, km, n as int, 9, k), top(qm, km, n + 1, (k % 8) / 2)))
}

pub open spec fn weights(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat) -> Seq<u32> {
    Seq::new(16, |k: int| bf16_of_f32(weight(qm, km, n, k)))
}

/// The sum of the weights of tile `n`, as lane `4 + t` takes it.
pub open spec fn own_sum(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int) -> f32 {
    fadd(
        fadd(fadd(weight(qm, km, n, 2 * t), weight(qm, km, n, 2 * t + 1)), weight(qm, km, n, 2 * t + 8)),
        weight(qm, km, n, 2 * t + 9),
    )
}

pub open spec fn pair_sum(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int) -> f32 {
    fadd(own_sum(qm, km, n, t), own_sum(qm, km, n, beside(t)))
}

/// The sum of the weights of the tiles `0..n`, each relative to the maximum after them.
pub open spec fn total(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        fadd(
            fmul(total(qm, km, (n - 1) as nat, t), factor(qm, km, (n - 1) as nat, t)),
            fadd(pair_sum(qm, km, (n - 1) as nat, t), pair_sum(qm, km, (n - 1) as nat, across(t))),
        )
    }
}

/// Element (9, 3) of the weights times the values over the tiles `0..n`: what was accumulated
/// is rescaled by the factor of the round (lane 5 holds the element), and a step of the
/// device's function adds the weights of the tile times column 3 of its values.
pub open spec fn weighted(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        mma_bf16_elem(
            9,
            3,
            weights(qm, km, (n - 1) as nat),
            row(vm, 128 * (n - 1), 3),
            fmul(weighted(qm, km, vm, (n - 1) as nat), factor(qm, km, (n - 1) as nat, 1)),
        )
    }
}

/// A word that a lane packs from two conversions has the two patterns as its halves.
proof fn halves_of_pairs()
    ensures
        forall|x: f32, y: f32|
            half(#[trigger] pack16(bf16_of_f32(x), bf16_of_f32(y)), 0) == bf16_of_f32(x) && half(
                pack16(bf16_of_f32(x), bf16_of_f32(y)),
                1,
            ) == bf16_of_f32(y),
{
    assert forall|x: f32, y: f32|
        half(#[trigger] pack16(bf16_of_f32(x), bf16_of_f32(y)), 0) == bf16_of_f32(x) && half(
            pack16(bf16_of_f32(x), bf16_of_f32(y)),
            1,
        ) == bf16_of_f32(y) by {
        lemma_bf16_is_16_bits(x);
        lemma_bf16_is_16_bits(y);
        lemma_half_of_pack16(bf16_of_f32(x), bf16_of_f32(y));
    }
}

/// What the lanes of the warp supply to the two products of round `n` as row 9 of A and
/// as column `j` of B: row 9 of `q`, and key `j` of the tile (the first product has the
/// keys 0 to 7, the second the keys 8 to 15, which the tile holds from its cell 64 on).
/// One lemma for each matrix, so that a query has the layout of one fragment open.
proof fn queries_9(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int)
    ensures
        Seq::new(16, |i: int| attend::mma_0_a(qm, km, n, 0, 9, i)) == row(qm, 0, 9),
        Seq::new(16, |i: int| attend::mma_1_a(qm, km, n, 0, 9, i)) == row(qm, 0, 9),
{
    assert(Seq::new(16, |i: int| attend::mma_0_a(qm, km, n, 0, 9, i)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |i: int| attend::mma_1_a(qm, km, n, 0, 9, i)) =~= row(qm, 0, 9));
}

proof fn keys_low(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, j: int)
    requires
        0 <= j < 8,
    ensures
        Seq::new(16, |i: int| attend::mma_0_b(qm, km, n, 0, i, j)) == row(km, 128 * n, j),
{
    assert(Seq::new(16, |i: int| attend::mma_0_b(qm, km, n, 0, i, j)) =~= row(km, 128 * n, j));
}

proof fn keys_high(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, j: int)
    requires
        0 <= j < 8,
    ensures
        Seq::new(16, |i: int| attend::mma_1_b(qm, km, n, 0, i, j)) == row(km, 128 * n + 64, j),
{
    assert(Seq::new(16, |i: int| attend::mma_1_b(qm, km, n, 0, i, j)) =~= row(km, 128 * n + 64, j));
}

/// Element (9, j) of the first product of round `n`, and of the second. One lemma for
/// each product, so that a query has the device's function of one product open.
proof fn scores_9_low(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, j: int)
    requires
        0 <= j < 8,
    ensures
        attend::mma_0_d(qm, km, n, 0, 9, j) == mma_bf16_elem(9, j, row(qm, 0, 9), row(km, 128 * n, j), 0.0f32),
{
    reveal(attend::mma_0_d);
    lemma_f32_of_its_bits(0.0f32);
    queries_9(qm, km, n);
    keys_low(qm, km, n, j);
}

proof fn scores_9_high(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, j: int)
    requires
        0 <= j < 8,
    ensures
        attend::mma_1_d(qm, km, n, 0, 9, j) == mma_bf16_elem(9, j, row(qm, 0, 9), row(km, 128 * n + 64, j), 0.0f32),
{
    reveal(attend::mma_1_d);
    lemma_f32_of_its_bits(0.0f32);
    queries_9(qm, km, n);
    keys_high(qm, km, n, j);
}

/// The score of query 9 against key `k` of tile `n`, from the product that has the key.
proof fn score_9(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, k: int)
    requires
        0 <= k < 16,
    ensures
        k < 8 ==> attend::mma_0_d(qm, km, n, 0, 9, k) == score(qm, km, n, 9, k),
        k >= 8 ==> attend::mma_1_d(qm, km, n, 0, 9, k - 8) == score(qm, km, n, 9, k),
{
    if k < 8 {
        scores_9_low(qm, km, n, k);
        assert(k % 8 == k && k / 8 == 0);
    } else {
        scores_9_high(qm, km, n, k - 8);
        assert(k % 8 == k - 8 && k / 8 == 1);
    }
}

/// The lanes that the shuffles name.
proof fn named_lanes(t: nat)
    requires
        t < 4,
    ensures
        xor_lane(4 + t, 1) == 4 + beside(t as int),
        xor_lane(4 + t, 2) == 4 + across(t as int),
{
    assert(4u32 ^ 1 == 5 && 5u32 ^ 1 == 4 && 6u32 ^ 1 == 7 && 7u32 ^ 1 == 6) by (bit_vector);
    assert(4u32 ^ 2 == 6 && 5u32 ^ 2 == 7 && 6u32 ^ 2 == 4 && 7u32 ^ 2 == 5) by (bit_vector);
}

/// The four scores of query 9 that lane `4 + t` has in its registers.
proof fn scores_of_lane(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, t: nat)
    requires
        t < 4,
    ensures
        attend::mma_0_d(qm, km, n, 0, mma_row(4 + t, 2), mma_col(4 + t, 2)) == score(qm, km, n, 9, 2 * t as int),
        attend::mma_0_d(qm, km, n, 0, mma_row(4 + t, 3), mma_col(4 + t, 3)) == score(qm, km, n, 9, 2 * t as int + 1),
        attend::mma_1_d(qm, km, n, 0, mma_row(4 + t, 2), mma_col(4 + t, 2)) == score(qm, km, n, 9, 2 * t as int + 8),
        attend::mma_1_d(qm, km, n, 0, mma_row(4 + t, 3), mma_col(4 + t, 3)) == score(qm, km, n, 9, 2 * t as int + 9),
{
    score_9(qm, km, n, 2 * t as int);
    score_9(qm, km, n, 2 * t as int + 1);
    score_9(qm, km, n, 2 * t as int + 8);
    score_9(qm, km, n, 2 * t as int + 9);
}

/// What the lane supplies to the two shuffles of the maximum.
proof fn own_max_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: int, t: nat)
    requires
        t < 4,
    ensures
        attend::shfl_2(qm, km, vm, n, 4 + t) == own_max(qm, km, n, t as int),
{
    attend::shfl_is(qm, km, vm, n, 4 + t);
    scores_of_lane(qm, km, n, t);
}

proof fn pair_max_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: int, t: nat)
    requires
        t < 4,
    ensures
        attend::shfl_3(qm, km, vm, n, 4 + t) == pair_max(qm, km, n, t as int),
{
    attend::shfl_is(qm, km, vm, n, 4 + t);
    named_lanes(t);
    own_max_is(qm, km, vm, n, t);
    own_max_is(qm, km, vm, n, beside(t as int) as nat);
}

/// The running maximum that the lane carries.
proof fn top_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat, t: nat)
    requires
        t < 4,
    ensures
        attend::m1_at(qm, km, vm, n as int, 4 + t) == top(qm, km, n, t as int),
    decreases n,
{
    attend::m_at_is(qm, km, vm, n as int, 4 + t);
    if n > 0 {
        top_is(qm, km, vm, (n - 1) as nat, t);
        named_lanes(t);
        pair_max_is(qm, km, vm, n - 1, t);
        pair_max_is(qm, km, vm, n - 1, across(t as int) as nat);
    }
}

/// Their weights: all four are relative to the maximum that this lane has.
proof fn weights_of_lane(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat, t: int)
    requires
        0 <= t < 4,
    ensures
        weight(qm, km, n, 2 * t) == fexp2(fsub(score(qm, km, n as int, 9, 2 * t), top(qm, km, n + 1, t))),
        weight(qm, km, n, 2 * t + 1) == fexp2(fsub(score(qm, km, n as int, 9, 2 * t + 1), top(qm, km, n + 1, t))),
        weight(qm, km, n, 2 * t + 8) == fexp2(fsub(score(qm, km, n as int, 9, 2 * t + 8), top(qm, km, n + 1, t))),
        weight(qm, km, n, 2 * t + 9) == fexp2(fsub(score(qm, km, n as int, 9, 2 * t + 9), top(qm, km, n + 1, t))),
{
    hide(score);
    hide(top);
}

/// What the lane supplies to the two shuffles of the sum.
proof fn own_sum_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat, t: nat)
    requires
        t < 4,
    ensures
        attend::shfl_6(qm, km, vm, n as int, 4 + t) == own_sum(qm, km, n, t as int),
{
    hide(score);
    hide(top);
    hide(weight);
    attend::shfl_is(qm, km, vm, n as int, 4 + t);
    scores_of_lane(qm, km, n as int, t);
    top_is(qm, km, vm, n + 1, t);
    weights_of_lane(qm, km, n, t as int);
}

proof fn pair_sum_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat, t: nat)
    requires
        t < 4,
    ensures
        attend::shfl_7(qm, km, vm, n as int, 4 + t) == pair_sum(qm, km, n, t as int),
{
    hide(own_sum);
    attend::shfl_is(qm, km, vm, n as int, 4 + t);
    named_lanes(t);
    own_sum_is(qm, km, vm, n, t);
    own_sum_is(qm, km, vm, n, beside(t as int) as nat);
}

/// The sum of the weights that the lane carries.
proof fn total_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat, t: nat)
    requires
        t < 4,
    ensures
        attend::d1_at(qm, km, vm, n as int, 4 + t) == total(qm, km, n, t as int),
    decreases n,
{
    hide(top);
    hide(pair_sum);
    attend::m_at_is(qm, km, vm, n as int, 4 + t);
    if n > 0 {
        total_is(qm, km, vm, (n - 1) as nat, t);
        top_is(qm, km, vm, (n - 1) as nat, t);
        top_is(qm, km, vm, n, t);
        named_lanes(t);
        pair_sum_is(qm, km, vm, (n - 1) as nat, t);
        pair_sum_is(qm, km, vm, (n - 1) as nat, across(t as int) as nat);
    }
}

/// Row 9 of the multiplicand of the third product: the weights of the round, which the lanes
/// 4 to 7 packed two to a word. And column 3 of its multiplier: the values of the tile.
proof fn weights_are(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat)
    ensures
        Seq::new(16, |k: int| attend::mma_2_a(qm, km, vm, n as int, 0, 9, k)) == weights(qm, km, n),
{
    halves_of_pairs();
    assert forall|k: int| 0 <= k < 16 implies #[trigger] attend::mma_2_a(qm, km, vm, n as int, 0, 9, k)
        == bf16_of_f32(weight(qm, km, n, k)) by {
        let t = ((k % 8) / 2) as nat;
        attend::mma_2_ab_is(qm, km, vm, n as int, 4 + t);
        scores_of_lane(qm, km, n as int, t);
        top_is(qm, km, vm, n + 1, t);
    }
    assert(Seq::new(16, |k: int| attend::mma_2_a(qm, km, vm, n as int, 0, 9, k)) =~= weights(qm, km, n));
}

proof fn values_are(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat)
    ensures
        Seq::new(16, |k: int| attend::mma_2_b(qm, km, vm, n as int, 0, k, 3)) == row(vm, 128 * n as int, 3),
{
    assert forall|k: int| 0 <= k < 16 implies #[trigger] attend::mma_2_b(qm, km, vm, n as int, 0, k, 3)
        == row(vm, 128 * n as int, 3)[k] by {
        attend::mma_2_ab_is(qm, km, vm, n as int, (12 + (k % 8) / 2) as nat);
    }
    assert(Seq::new(16, |k: int| attend::mma_2_b(qm, km, vm, n as int, 0, k, 3)) =~= row(vm, 128 * n as int, 3));
}

/// Lane 5 holds element (9, 3) in the fourth element of its register.
proof fn weighted_is(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat)
    ensures
        attend::mma_2_acc(qm, km, vm, n as int, 5, 3) == weighted(qm, km, vm, n),
    decreases n,
{
    attend::mma_2_acc_is(qm, km, vm, n as int, 5);
    if n > 0 {
        let p = (n - 1) as nat;
        weighted_is(qm, km, vm, p);
        attend::mma_2_held_is(qm, km, vm, p as int, 5);
        top_is(qm, km, vm, p, 1);
        top_is(qm, km, vm, n, 1);
        weights_are(qm, km, vm, p);
        values_are(qm, km, vm, p);
        attend::mma_2_frag_is(qm, km, vm, p as int, 5, 3);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(256);  // two tiles of sixteen keys
    let vt = dev.alloc(256);  // and of their values
    let o = dev.alloc(128);
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &kt, &vt, &o, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    let ghost vm = |i: int| before.mem(vt.id(), i);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(attend::o_cell(0, 5));
    let r = uint_as_float(dev.download(&o, 9 * 8 + 3));
    proof {
        weighted_is(qm, km, vm, 2);
        total_is(qm, km, vm, 2, 1);
    }
    // the weighted values over the two tiles, divided by the sum of the weights
    assert(r == fdiv(weighted(qm, km, vm, 2), total(qm, km, 2, 1)));
}

} // verus!
