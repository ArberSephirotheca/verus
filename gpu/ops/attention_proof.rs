// The proof that a kernel `attend` of the file that loads this one leaves the result of
// `gpu/spec/attention.rs` in the registers of its lanes. It names the kernel only by what the
// kernel syntax generates for it, so it serves every kernel with this layout of the tensor
// cores. What is the kernel's own is the order in which the four lanes of a query combine what
// they have, and its file says it:
//   `max4`, `sum4`        what a lane makes of its own four numbers, and
//   `max4_is`, `sum4_is`  that these are a maximum and a sum of them;
//   `first`, `second`     the masks of the two shuffles, and
//   `four_lanes`          that they reach all four lanes.
use super::orders::*;
use super::{attend, first, four_lanes, max4, max4_is, second, sum4, sum4_is};
use crate::gpu::*;
use crate::spec::attention::*;
use vstd::prelude::*;

verus! {

/// The keys of the tile from key `b` on whose scores lane `t` of the four lanes of a query has.
pub open spec fn own(b: int, t: int) -> Set<int> {
    Set::range(b, b + 16).filter(|k: int| ((k - b) % 8) / 2 == t)
}

/// Those of the lane and of the lane that its first shuffle names.
pub open spec fn pair(b: int, lane: nat) -> Set<int> {
    own(b, (lane % 4) as int).union(own(b, (xor_lane(lane, first()) % 4) as int))
}

/// The lanes that a lane reaches by the two shuffles: the four lanes of its queries.
pub open spec fn reaches_all(lane: nat) -> bool {
    let a = xor_lane(lane, first());
    let b = xor_lane(lane, second());
    let c = xor_lane(b, first());
    &&& a < 32 && b < 32 && c < 32
    &&& a / 4 == lane / 4 && b / 4 == lane / 4 && c / 4 == lane / 4
    &&& lane % 4 != a % 4 && lane % 4 != b % 4 && lane % 4 != c % 4
    &&& a % 4 != b % 4 && a % 4 != c % 4 && b % 4 != c % 4
}

// ---- the scores

proof fn queries(g: Head, n: nat, r: int)
    requires
        0 <= r < 16,
    ensures
        Seq::new(16, |i: int| attend::mma_0_a(g.q, g.k, n as int, 0, r, i)) == row(g.q, 0, r),
        Seq::new(16, |i: int| attend::mma_1_a(g.q, g.k, n as int, 0, r, i)) == row(g.q, 0, r),
{
    assert(Seq::new(16, |i: int| attend::mma_0_a(g.q, g.k, n as int, 0, r, i)) =~= row(g.q, 0, r));
    assert(Seq::new(16, |i: int| attend::mma_1_a(g.q, g.k, n as int, 0, r, i)) =~= row(g.q, 0, r));
}

proof fn keys(g: Head, n: nat, j: int)
    requires
        0 <= j < 8,
    ensures
        Seq::new(16, |i: int| attend::mma_0_b(g.q, g.k, n as int, 0, i, j)) == row(g.k, 128 * n as int, j),
        Seq::new(16, |i: int| attend::mma_1_b(g.q, g.k, n as int, 0, i, j)) == row(g.k, 128 * n as int + 64, j),
{
    assert(Seq::new(16, |i: int| attend::mma_0_b(g.q, g.k, n as int, 0, i, j)) =~= row(g.k, 128 * n as int, j));
    assert(Seq::new(16, |i: int| attend::mma_1_b(g.q, g.k, n as int, 0, i, j)) =~= row(g.k, 128 * n as int + 64, j));
}

proof fn score_is(g: Head, n: nat, r: int, j: int)
    requires
        0 <= r < 16,
        0 <= j < 8,
    ensures
        attend::mma_0_d(g.q, g.k, n as int, 0, r, j) == g.score(r, 16 * n + j),
        attend::mma_1_d(g.q, g.k, n as int, 0, r, j) == g.score(r, 16 * n + 8 + j),
{
    reveal(attend::mma_0_d);
    reveal(attend::mma_1_d);
    lemma_f32_of_its_bits(0.0f32);
    queries(g, n, r);
    keys(g, n, j);
    assert(64 * ((16 * n + j) / 8) == 128 * n && (16 * n + j) % 8 == j);
    assert(64 * ((16 * n + 8 + j) / 8) == 128 * n + 64 && (16 * n + 8 + j) % 8 == j);
}

/// The eight scores that a lane has in its registers: elements 0 and 1 of a product belong to
/// query `lane / 4`, elements 2 and 3 to query `lane / 4 + 8`.
proof fn scores_of_lane(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        ({
            let t = (lane % 4) as int;
            let r = (lane / 4) as int;
            let b = 16 * n;
            &&& attend::mma_0_d(g.q, g.k, n as int, 0, mma_row(lane, 0), mma_col(lane, 0)) == g.score(r, b + 2 * t)
            &&& attend::mma_0_d(g.q, g.k, n as int, 0, mma_row(lane, 1), mma_col(lane, 1)) == g.score(r, b + 2 * t + 1)
            &&& attend::mma_1_d(g.q, g.k, n as int, 0, mma_row(lane, 0), mma_col(lane, 0)) == g.score(r, b + 2 * t + 8)
            &&& attend::mma_1_d(g.q, g.k, n as int, 0, mma_row(lane, 1), mma_col(lane, 1)) == g.score(r, b + 2 * t + 9)
            &&& attend::mma_0_d(g.q, g.k, n as int, 0, mma_row(lane, 2), mma_col(lane, 2)) == g.score(r + 8, b + 2 * t)
            &&& attend::mma_0_d(g.q, g.k, n as int, 0, mma_row(lane, 3), mma_col(lane, 3)) == g.score(r + 8, b + 2 * t + 1)
            &&& attend::mma_1_d(g.q, g.k, n as int, 0, mma_row(lane, 2), mma_col(lane, 2)) == g.score(r + 8, b + 2 * t + 8)
            &&& attend::mma_1_d(g.q, g.k, n as int, 0, mma_row(lane, 3), mma_col(lane, 3)) == g.score(r + 8, b + 2 * t + 9)
        }),
{
    let t = (lane % 4) as int;
    let r = (lane / 4) as int;
    score_is(g, n, r, 2 * t);
    score_is(g, n, r, 2 * t + 1);
    score_is(g, n, r + 8, 2 * t);
    score_is(g, n, r + 8, 2 * t + 1);
}

// ---- the maximum

proof fn own_max(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        max_of(own(16 * n as int, (lane % 4) as int), g.scores((lane / 4) as int), attend::shfl_0(g.q, g.k, g.v, n as int, lane)),
        max_of(own(16 * n as int, (lane % 4) as int), g.scores((lane / 4) as int + 8), attend::shfl_2(g.q, g.k, g.v, n as int, lane)),
{
    attend::shfl_is(g.q, g.k, g.v, n as int, lane);
    scores_of_lane(g, n, lane);
    max4_is(g.scores((lane / 4) as int), 16 * n as int, (lane % 4) as int);
    max4_is(g.scores((lane / 4) as int + 8), 16 * n as int, (lane % 4) as int);
}

proof fn pair_max(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        max_of(pair(16 * n as int, lane), g.scores((lane / 4) as int), attend::shfl_1(g.q, g.k, g.v, n as int, lane)),
        max_of(pair(16 * n as int, lane), g.scores((lane / 4) as int + 8), attend::shfl_3(g.q, g.k, g.v, n as int, lane)),
{
    attend::shfl_is(g.q, g.k, g.v, n as int, lane);
    four_lanes(lane);
    let other = xor_lane(lane, first());
    own_max(g, n, lane);
    own_max(g, n, other);
    let (a, b) = (own(16 * n as int, (lane % 4) as int), own(16 * n as int, (other % 4) as int));
    max_both(a, b, g.scores((lane / 4) as int), attend::shfl_0(g.q, g.k, g.v, n as int, lane), attend::shfl_0(g.q, g.k, g.v, n as int, other));
    max_both(a, b, g.scores((lane / 4) as int + 8), attend::shfl_2(g.q, g.k, g.v, n as int, lane), attend::shfl_2(g.q, g.k, g.v, n as int, other));
}

proof fn tile_max(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        ({
            let other = xor_lane(lane, second());
            let keys = Set::range(16 * n as int, 16 * n as int + 16);
            &&& max_of(keys, g.scores((lane / 4) as int), fmax(
                attend::shfl_1(g.q, g.k, g.v, n as int, lane),
                attend::shfl_1(g.q, g.k, g.v, n as int, other),
            ))
            &&& max_of(keys, g.scores((lane / 4) as int + 8), fmax(
                attend::shfl_3(g.q, g.k, g.v, n as int, lane),
                attend::shfl_3(g.q, g.k, g.v, n as int, other),
            ))
        }),
{
    four_lanes(lane);
    let other = xor_lane(lane, second());
    pair_max(g, n, lane);
    pair_max(g, n, other);
    let (a, b) = (pair(16 * n as int, lane), pair(16 * n as int, other));
    assert(a.union(b) =~= Set::range(16 * n as int, 16 * n as int + 16));
    max_both(a, b, g.scores((lane / 4) as int), attend::shfl_1(g.q, g.k, g.v, n as int, lane), attend::shfl_1(g.q, g.k, g.v, n as int, other));
    max_both(a, b, g.scores((lane / 4) as int + 8), attend::shfl_3(g.q, g.k, g.v, n as int, lane), attend::shfl_3(g.q, g.k, g.v, n as int, other));
}

/// One tile more: the maximum `m` so far, and the maximum `t` of the tile.
proof fn next_maximum(g: Head, r: int, p: nat, m: f32, t: f32)
    requires
        g.maximum(r, p, m),
        max_of(Set::range(16 * p as int, 16 * p as int + 16), g.scores(r), t),
    ensures
        g.maximum(r, p + 1, fmax(m, t)),
{
    let (a, b) = (Set::range(-1, 16 * p as int), Set::range(16 * p as int, 16 * p as int + 16));
    max_both(a, b, g.scores(r), m, t);
    assert(a.union(b) =~= Set::range(-1, 16 * (p + 1) as int));
}

/// The running maximum that a lane has after `n` tiles.
proof fn maximum_is(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        g.maximum((lane / 4) as int, n, attend::m0_at(g.q, g.k, g.v, n as int, lane)),
        g.maximum((lane / 4) as int + 8, n, attend::m1_at(g.q, g.k, g.v, n as int, lane)),
    decreases n,
{
    hide(Order::max);
    let r = (lane / 4) as int;
    attend::m_at_is(g.q, g.k, g.v, n as int, lane);
    if n == 0 {
        max_one(g.scores(r), -1);
        max_one(g.scores(r + 8), -1);
        assert(set![-1int] =~= Set::range(-1, 16 * n as int));
    } else {
        let p = (n - 1) as nat;
        let other = xor_lane(lane, second());
        maximum_is(g, p, lane);
        tile_max(g, p, lane);
        next_maximum(g, r, p, attend::m0_at(g.q, g.k, g.v, p as int, lane), fmax(
            attend::shfl_1(g.q, g.k, g.v, p as int, lane),
            attend::shfl_1(g.q, g.k, g.v, p as int, other),
        ));
        next_maximum(g, r + 8, p, attend::m1_at(g.q, g.k, g.v, p as int, lane), fmax(
            attend::shfl_3(g.q, g.k, g.v, p as int, lane),
            attend::shfl_3(g.q, g.k, g.v, p as int, other),
        ));
    }
}

/// What the lane multiplies its sums by in the round on tile `p`, for each of its two queries.
proof fn factor_is(g: Head, p: nat, lane: nat)
    requires
        lane < 32,
    ensures
        g.rescales(
            (lane / 4) as int,
            p + 1,
            fexp2(fsub(attend::m0_at(g.q, g.k, g.v, p as int, lane), attend::m0_at(g.q, g.k, g.v, p + 1 as int, lane))),
        ),
        g.rescales(
            (lane / 4) as int + 8,
            p + 1,
            fexp2(fsub(attend::m1_at(g.q, g.k, g.v, p as int, lane), attend::m1_at(g.q, g.k, g.v, p + 1 as int, lane))),
        ),
{
    maximum_is(g, p, lane);
    maximum_is(g, p + 1, lane);
    assert(((p + 1) - 1) as nat == p);
}

// ---- the weights

/// The maximum of query `r` after `n` tiles, as lane `t` of its four lanes has it.
pub open spec fn maximum_at(g: Head, n: nat, r: int, t: int) -> f32 {
    let lane = ((r % 8) * 4 + t) as nat;
    if r < 8 {
        attend::m0_at(g.q, g.k, g.v, n as int, lane)
    } else {
        attend::m1_at(g.q, g.k, g.v, n as int, lane)
    }
}

/// The weights of the round on tile `p`: each lane has those of its own four keys.
pub open spec fn weights_at(g: Head, p: nat, r: int) -> Seq<f32> {
    Seq::new(16, |j: int| fexp2(fsub(g.score(r, 16 * p + j), maximum_at(g, p + 1, r, (j % 8) / 2))))
}

proof fn weights_are(g: Head, p: nat, r: int)
    requires
        0 <= r < 16,
    ensures
        g.weights(r, p + 1, weights_at(g, p, r)),
{
    let w = weights_at(g, p, r);
    assert forall|j: int| 0 <= j < 16 implies g.weight(r, p + 1, 16 * ((p + 1) - 1) + j, #[trigger] w[j]) by {
        let t = (j % 8) / 2;
        maximum_is(g, p + 1, ((r % 8) * 4 + t) as nat);
        assert(g.maximum(r, p + 1, maximum_at(g, p + 1, r, t)));
    }
}

// ---- their sum

/// The numbers `x` and `y` are the weights of the two queries of the lane.
pub open spec fn weighs(g: Head, p: nat, lane: nat, x: spec_fn(int) -> f32, y: spec_fn(int) -> f32) -> bool {
    &&& forall|j: int| 0 <= j < 16 ==> #[trigger] x(j) == weights_at(g, p, (lane / 4) as int)[j]
    &&& forall|j: int| 0 <= j < 16 ==> #[trigger] y(j) == weights_at(g, p, (lane / 4) as int + 8)[j]
}

/// The weight that a lane makes of its score against key `2t + i` of tile `p`: relative to the
/// maximum that this lane has.
proof fn own_weight(g: Head, p: nat, lane: nat, r: int, i: int, x: spec_fn(int) -> f32)
    requires
        lane < 32,
        r == lane / 4 || r == lane / 4 + 8,
        i == 0 || i == 1 || i == 8 || i == 9,
        forall|j: int| 0 <= j < 16 ==> #[trigger] x(j) == weights_at(g, p, r)[j],
    ensures
        x(2 * (lane % 4) + i) == fexp2(fsub(
            g.score(r, 16 * p + 2 * (lane % 4) + i),
            maximum_at(g, p + 1, r, (lane % 4) as int),
        )),
        maximum_at(g, p + 1, r, (lane % 4) as int) == if r < 8 {
            attend::m0_at(g.q, g.k, g.v, p + 1 as int, lane)
        } else {
            attend::m1_at(g.q, g.k, g.v, p + 1 as int, lane)
        },
{
    hide(Head::score);
    let j = 2 * (lane % 4) + i;
    assert((j % 8) / 2 == lane % 4);
    assert((r % 8) * 4 + lane % 4 == lane);
    assert(x(j) == weights_at(g, p, r)[j]);
}

proof fn own_sum(g: Head, p: nat, lane: nat, x: spec_fn(int) -> f32, y: spec_fn(int) -> f32)
    requires
        lane < 32,
        weighs(g, p, lane, x, y),
    ensures
        sum_of(own(0, (lane % 4) as int), x, attend::shfl_4(g.q, g.k, g.v, p as int, lane)),
        sum_of(own(0, (lane % 4) as int), y, attend::shfl_6(g.q, g.k, g.v, p as int, lane)),
{
    hide(sum_of);
    hide(weights_at);
    hide(maximum_at);
    hide(Head::score);
    let t = (lane % 4) as int;
    let r = (lane / 4) as int;
    attend::shfl_is(g.q, g.k, g.v, p as int, lane);
    scores_of_lane(g, p, lane);
    own_weight(g, p, lane, r, 0, x);
    own_weight(g, p, lane, r, 1, x);
    own_weight(g, p, lane, r, 8, x);
    own_weight(g, p, lane, r, 9, x);
    own_weight(g, p, lane, r + 8, 0, y);
    own_weight(g, p, lane, r + 8, 1, y);
    own_weight(g, p, lane, r + 8, 8, y);
    own_weight(g, p, lane, r + 8, 9, y);
    sum4_is(x, t);
    sum4_is(y, t);
}

proof fn pair_sum(g: Head, p: nat, lane: nat, x: spec_fn(int) -> f32, y: spec_fn(int) -> f32)
    requires
        lane < 32,
        weighs(g, p, lane, x, y),
    ensures
        sum_of(pair(0, lane), x, attend::shfl_5(g.q, g.k, g.v, p as int, lane)),
        sum_of(pair(0, lane), y, attend::shfl_7(g.q, g.k, g.v, p as int, lane)),
{
    attend::shfl_is(g.q, g.k, g.v, p as int, lane);
    four_lanes(lane);
    let other = xor_lane(lane, first());
    own_sum(g, p, lane, x, y);
    own_sum(g, p, other, x, y);
    let (a, b) = (own(0, (lane % 4) as int), own(0, (other % 4) as int));
    sum_both(a, b, x, attend::shfl_4(g.q, g.k, g.v, p as int, lane), attend::shfl_4(g.q, g.k, g.v, p as int, other));
    sum_both(a, b, y, attend::shfl_6(g.q, g.k, g.v, p as int, lane), attend::shfl_6(g.q, g.k, g.v, p as int, other));
}

proof fn tile_sum(g: Head, p: nat, lane: nat, x: spec_fn(int) -> f32, y: spec_fn(int) -> f32)
    requires
        lane < 32,
        weighs(g, p, lane, x, y),
    ensures
        ({
            let other = xor_lane(lane, second());
            &&& sum_of(Set::range(0, 16), x, fadd(
                attend::shfl_5(g.q, g.k, g.v, p as int, lane),
                attend::shfl_5(g.q, g.k, g.v, p as int, other),
            ))
            &&& sum_of(Set::range(0, 16), y, fadd(
                attend::shfl_7(g.q, g.k, g.v, p as int, lane),
                attend::shfl_7(g.q, g.k, g.v, p as int, other),
            ))
        }),
{
    four_lanes(lane);
    let other = xor_lane(lane, second());
    pair_sum(g, p, lane, x, y);
    pair_sum(g, p, other, x, y);
    let (a, b) = (pair(0, lane), pair(0, other));
    assert(a.union(b) =~= Set::range(0, 16));
    sum_both(a, b, x, attend::shfl_5(g.q, g.k, g.v, p as int, lane), attend::shfl_5(g.q, g.k, g.v, p as int, other));
    sum_both(a, b, y, attend::shfl_7(g.q, g.k, g.v, p as int, lane), attend::shfl_7(g.q, g.k, g.v, p as int, other));
}

/// What a lane adds up in the round on tile `p`: its sum so far, rescaled, as number -1, and
/// the sixteen weights.
pub open spec fn numbers(g: Head, p: nat, r: int, before: f32, f: f32) -> spec_fn(int) -> f32 {
    let w = weights_at(g, p, r);
    |j: int| if j < 0 { fmul(before, f) } else { w[j] }
}

/// One tile more: the sum `before` so far, the factor `f`, and the sum `t` of the tile.
proof fn next_weight_sum(g: Head, r: int, p: nat, before: f32, f: f32, t: f32)
    requires
        0 <= r < 16,
        g.weight_sum(r, p, before),
        g.rescales(r, p + 1, f),
        sum_of(Set::range(0, 16), numbers(g, p, r, before, f), t),
    ensures
        g.weight_sum(r, p + 1, fadd(fmul(before, f), t)),
{
    hide(Head::rescales);
    hide(Head::weights);
    let x = numbers(g, p, r, before, f);
    let w = weights_at(g, p, r);
    weights_are(g, p, r);
    sum_one(x, -1);
    sum_both(set![-1int], Set::range(0, 16), x, fmul(before, f), t);
    assert(set![-1int].union(Set::range(0, 16)) =~= Set::range(-1, 16));
    assert(((p + 1) - 1) as nat == p);
    assert(g.weights(r, p + 1, w));
}

/// The sums of the weights that a lane has after `n` tiles.
proof fn weight_sum_is(g: Head, n: nat, lane: nat)
    requires
        lane < 32,
    ensures
        g.weight_sum((lane / 4) as int, n, attend::d0_at(g.q, g.k, g.v, n as int, lane)),
        g.weight_sum((lane / 4) as int + 8, n, attend::d1_at(g.q, g.k, g.v, n as int, lane)),
    decreases n,
{
    hide(Head::rescales);
    attend::m_at_is(g.q, g.k, g.v, n as int, lane);
    if n > 0 {
        let p = (n - 1) as nat;
        let r = (lane / 4) as int;
        let other = xor_lane(lane, second());
        weight_sum_is(g, p, lane);
        factor_is(g, p, lane);
        let (d0, d1) = (attend::d0_at(g.q, g.k, g.v, p as int, lane), attend::d1_at(g.q, g.k, g.v, p as int, lane));
        let f0 = fexp2(fsub(attend::m0_at(g.q, g.k, g.v, p as int, lane), attend::m0_at(g.q, g.k, g.v, p + 1 as int, lane)));
        let f1 = fexp2(fsub(attend::m1_at(g.q, g.k, g.v, p as int, lane), attend::m1_at(g.q, g.k, g.v, p + 1 as int, lane)));
        tile_sum(g, p, lane, numbers(g, p, r, d0, f0), numbers(g, p, r + 8, d1, f1));
        next_weight_sum(g, r, p, d0, f0, fadd(
            attend::shfl_5(g.q, g.k, g.v, p as int, lane),
            attend::shfl_5(g.q, g.k, g.v, p as int, other),
        ));
        next_weight_sum(g, r + 8, p, d1, f1, fadd(
            attend::shfl_7(g.q, g.k, g.v, p as int, lane),
            attend::shfl_7(g.q, g.k, g.v, p as int, other),
        ));
    }
}

// ---- the weighted values

/// A word that a lane packs from two conversions has the two patterns as its halves.
proof fn halves(x: f32, y: f32)
    ensures
        half(pack16(bf16_of_f32(x), bf16_of_f32(y)), 0) == bf16_of_f32(x),
        half(pack16(bf16_of_f32(x), bf16_of_f32(y)), 1) == bf16_of_f32(y),
{
    lemma_bf16_is_16_bits(x);
    lemma_bf16_is_16_bits(y);
    lemma_half_of_pack16(bf16_of_f32(x), bf16_of_f32(y));
}

/// Element (r, j) of the first matrix of the third product: the weight of key `j` of the tile.
proof fn packed_weight(g: Head, p: nat, r: int, j: int)
    requires
        0 <= r < 16,
        0 <= j < 16,
    ensures
        attend::mma_2_a(g.q, g.k, g.v, p as int, 0, r, j) == bf16_of_f32(weights_at(g, p, r)[j]),
{
    hide(Head::score);
    let t = (j % 8) / 2;
    let lane = ((r % 8) * 4 + t) as nat;
    let m = maximum_at(g, p + 1, r, t);
    let k = 16 * p as int + 2 * t + if j < 8 { 0int } else { 8int };
    assert(lane / 4 == r % 8 && lane % 4 == t);
    assert(16 * p + j == k + j % 2);
    attend::mma_2_ab_is(g.q, g.k, g.v, p as int, lane);
    scores_of_lane(g, p, lane);
    halves(fexp2(fsub(g.score(r, k), m)), fexp2(fsub(g.score(r, k + 1), m)));
}

/// Row `r` of that matrix.
proof fn multiplicand(g: Head, p: nat, r: int)
    requires
        0 <= r < 16,
    ensures
        Seq::new(16, |j: int| attend::mma_2_a(g.q, g.k, g.v, p as int, 0, r, j)) == Seq::new(
            16,
            |j: int| bf16_of_f32(weights_at(g, p, r)[j]),
        ),
{
    hide(Head::score);
    hide(weights_at);
    let w = weights_at(g, p, r);
    assert forall|j: int| 0 <= j < 16 implies #[trigger] attend::mma_2_a(g.q, g.k, g.v, p as int, 0, r, j) == bf16_of_f32(w[j]) by {
        packed_weight(g, p, r, j);
    }
    assert(Seq::new(16, |j: int| attend::mma_2_a(g.q, g.k, g.v, p as int, 0, r, j)) =~= Seq::new(16, |j: int| bf16_of_f32(w[j])));
}

/// Column `c` of the second: the values of the tile.
proof fn multiplier(g: Head, p: nat, c: int)
    requires
        0 <= c < 8,
    ensures
        Seq::new(16, |j: int| attend::mma_2_b(g.q, g.k, g.v, p as int, 0, j, c)) == row(g.v, 128 * p as int, c),
{
    assert forall|j: int| 0 <= j < 16 implies #[trigger] attend::mma_2_b(g.q, g.k, g.v, p as int, 0, j, c) == row(g.v, 128 * p as int, c)[j] by {
        attend::mma_2_ab_is(g.q, g.k, g.v, p as int, (c * 4 + (j % 8) / 2) as nat);
    }
    assert(Seq::new(16, |j: int| attend::mma_2_b(g.q, g.k, g.v, p as int, 0, j, c)) =~= row(g.v, 128 * p as int, c));
}

/// Element `e` of the register of a lane after `n` tiles.
proof fn weighted_sum_is(g: Head, n: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
    ensures
        g.weighted_sum(mma_row(lane, e), mma_col(lane, e), n, attend::mma_2_acc(g.q, g.k, g.v, n as int, lane, e)),
    decreases n,
{
    attend::mma_2_acc_is(g.q, g.k, g.v, n as int, lane);
    if n > 0 {
        let p = (n - 1) as nat;
        let (r, c) = (mma_row(lane, e), mma_col(lane, e));
        weighted_sum_is(g, p, lane, e);
        factor_is(g, p, lane);
        weights_are(g, p, r);
        multiplicand(g, p, r);
        multiplier(g, p, c);
        attend::mma_2_held_is(g.q, g.k, g.v, p as int, lane);
        attend::mma_2_frag_is(g.q, g.k, g.v, p as int, lane, e);
        let before = attend::mma_2_acc(g.q, g.k, g.v, p as int, lane, e);
        let f = if e < 2 {
            fexp2(fsub(attend::m0_at(g.q, g.k, g.v, p as int, lane), attend::m0_at(g.q, g.k, g.v, p + 1 as int, lane)))
        } else {
            fexp2(fsub(attend::m1_at(g.q, g.k, g.v, p as int, lane), attend::m1_at(g.q, g.k, g.v, p + 1 as int, lane)))
        };
        assert(attend::mma_2_held(g.q, g.k, g.v, p as int, lane, e) == fmul(before, f));
        assert(g.weighted_sum(r, c, (n - 1) as nat, before) && g.rescales(r, n, f) && g.weights(r, n, weights_at(g, p, r)));
        assert(attend::mma_2_acc(g.q, g.k, g.v, n as int, lane, e) == mma_bf16_elem(
            r,
            c,
            Seq::new(16, |j: int| bf16_of_f32(weights_at(g, p, r)[j])),
            row(g.v, 128 * (n - 1), c),
            fmul(before, f),
        ));
    }
}

/// The quotient that a lane stores for element `e` of its register is the result.
pub proof fn lane_holds(g: Head, n: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
    ensures
        g.result(
            mma_row(lane, e),
            mma_col(lane, e),
            n,
            fdiv(
                attend::mma_2_acc(g.q, g.k, g.v, n as int, lane, e),
                if e < 2 { attend::d0_at(g.q, g.k, g.v, n as int, lane) } else { attend::d1_at(g.q, g.k, g.v, n as int, lane) },
            ),
        ),
{
    weighted_sum_is(g, n, lane, e);
    weight_sum_is(g, n, lane);
}

} // verus!
