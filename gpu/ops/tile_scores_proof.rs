// The proof that a kernel `attend` of the file that loads this one leaves the matrix of
// `gpu/spec/tile_scores.rs` in the registers of its lanes. It names the kernel only by what the
// kernel syntax generates for it (`attend::mma_0_acc`, `attend::m0_at`, `attend::shfl_N` and
// their lemmas), so the same text serves a kernel that fetches a tile in the round that
// uses it and one that fetches it a round ahead.
use super::attend;
use crate::gpu::*;
use crate::spec::tile_scores::*;
use vstd::prelude::*;

verus! {

/// The lane that a shuffle names is in the same group of four lanes, so it holds elements of
/// the same two rows: the neighbour for 1, the lane two further or two back for 2.
proof fn xor_lanes(lane: nat)
    requires
        lane < 32,
    ensures
        xor_lane(lane, 1) < 32,
        xor_lane(lane, 1) / 4 == lane / 4,
        (xor_lane(lane, 1) % 4) as int == (if (lane % 4) % 2 == 0 { (lane % 4) as int + 1 } else { (lane % 4) as int - 1 }),
        xor_lane(lane, 2) < 32,
        xor_lane(lane, 2) / 4 == lane / 4,
        (xor_lane(lane, 2) % 4) as int == (lane % 4 + 2) % 4,
{
    let x = lane as u32;
    assert(x < 32 ==> (x ^ 1) < 32 && (x ^ 1) / 4 == x / 4 && (x ^ 2) < 32 && (x ^ 2) / 4 == x / 4) by (bit_vector);
    assert(x < 32 && (x % 4) % 2 == 0 ==> (x ^ 1) % 4 == x % 4 + 1) by (bit_vector);
    assert(x < 32 && (x % 4) % 2 != 0 ==> (x ^ 1) % 4 + 1 == x % 4) by (bit_vector);
    assert(x < 32 ==> (x ^ 2) % 4 == (x % 4 + 2) % 4) by (bit_vector);
}

/// Row i of the A of the product on tile `n` is row i of that tile.
proof fn a_row(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int)
    requires
        0 <= i < 16,
    ensures
        Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, n as int, 0, i, k)) =~= row(qm, 128 * (n as int), i),
{
}

/// Column j of its B is row j of the keys.
proof fn b_column(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, j: int)
    requires
        0 <= j < 8,
    ensures
        Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, n as int, 0, k, j)) =~= row(km, 0, j),
{
}

/// The fragment of a lane is its four elements of the product, when its register held its
/// four elements of the accumulator.
proof fn fragment(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
        attend::mma_0_acc(qm, km, cm, n as int, lane, e) == o(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)),
    ensures
        attend::mma_0_frag(qm, km, cm, n as int, lane, e) == d(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)),
{
    attend::mma_0_frag_is(qm, km, cm, n as int, lane, e);
    a_row(qm, km, cm, n, mma_row(lane, e));
    b_column(qm, km, cm, n, mma_col(lane, e));
}

/// The registers of every lane before tile `n` are the accumulator: lane 4g + t holds
/// elements (g, 2t), (g, 2t + 1), (g + 8, 2t) and (g + 8, 2t + 1).
pub open spec fn registers(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat) -> bool {
    forall|lane: nat, e: nat|
        lane < 32 && e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, n as int, lane, e)) == o(
            qm,
            km,
            cm,
            n,
            mma_row(lane, e),
            mma_col(lane, e),
        )
}

/// The running maxima that every lane keeps before tile `n` are those of its two rows.
pub open spec fn maxima(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat) -> bool {
    &&& forall|lane: nat|
        lane < 32 ==> (#[trigger] attend::m0_at(qm, km, cm, n as int, lane)) == mx(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int)
    &&& forall|lane: nat|
        lane < 32 ==> (#[trigger] attend::m1_at(qm, km, cm, n as int, lane)) == mx(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int)
}

/// What a lane supplies to its shuffles, and what it has of a row after them: the maximum of
/// its pair, of its pair and its neighbour's, of the row.
proof fn own_pair(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        attend::shfl_0(qm, km, cm, n as int, lane) == pair(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        attend::shfl_2(qm, km, cm, n as int, lane) == pair(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::shfl_is(qm, km, cm, n as int, lane);
    fragment(qm, km, cm, n, lane, 0);
    fragment(qm, km, cm, n, lane, 1);
    fragment(qm, km, cm, n, lane, 2);
    fragment(qm, km, cm, n, lane, 3);
}

proof fn two_pairs(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        attend::shfl_1(qm, km, cm, n as int, lane) == quad(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        attend::shfl_3(qm, km, cm, n as int, lane) == quad(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::shfl_is(qm, km, cm, n as int, lane);
    let other = xor_lane(lane, 1);
    xor_lanes(lane);
    own_pair(qm, km, cm, n, lane);
    own_pair(qm, km, cm, n, other);
    assert(attend::shfl_1(qm, km, cm, n as int, lane) == fmax(
        attend::shfl_0(qm, km, cm, n as int, lane),
        attend::shfl_0(qm, km, cm, n as int, other),
    ));
    assert(attend::shfl_3(qm, km, cm, n as int, lane) == fmax(
        attend::shfl_2(qm, km, cm, n as int, lane),
        attend::shfl_2(qm, km, cm, n as int, other),
    ));
}

proof fn whole_row(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        fmax(attend::shfl_1(qm, km, cm, n as int, lane), attend::shfl_1(qm, km, cm, n as int, xor_lane(lane, 2)))
            == row_max(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        fmax(attend::shfl_3(qm, km, cm, n as int, lane), attend::shfl_3(qm, km, cm, n as int, xor_lane(lane, 2)))
            == row_max(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    xor_lanes(lane);
    two_pairs(qm, km, cm, n, lane);
    two_pairs(qm, km, cm, n, xor_lane(lane, 2));
}

/// Before the first tile a lane holds what the host supplied, and no maximum yet.
proof fn first(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, lane: nat)
    requires
        lane < 32,
    ensures
        forall|e: nat| e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(qm, km, cm, 0, mma_row(lane, e), mma_col(lane, e)),
        attend::m0_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int, (lane % 4) as int),
        attend::m1_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::mma_0_acc_is(qm, km, cm, 0, lane);
    attend::m_at_is(qm, km, cm, 0, lane);
}

/// A round keeps the running maxima of a lane: the old one and the maximum of the row.
proof fn next_maxima(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, p: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, p),
        maxima(qm, km, cm, p),
    ensures
        attend::m0_at(qm, km, cm, (p + 1) as int, lane) == mx(qm, km, cm, p + 1, (lane / 4) as int, (lane % 4) as int),
        attend::m1_at(qm, km, cm, (p + 1) as int, lane) == mx(qm, km, cm, p + 1, (lane / 4) as int + 8, (lane % 4) as int),
{
    whole_row(qm, km, cm, p, lane);
    attend::m_at_is(qm, km, cm, (p + 1) as int, lane);
    assert(attend::m0_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int, (lane % 4) as int));
    assert(attend::m1_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int + 8, (lane % 4) as int));
}

/// A round keeps the register of a lane: its fragment of the product by the factor of the row.
proof fn next_register(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, p: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
        registers(qm, km, cm, p),
        maxima(qm, km, cm, p),
    ensures
        attend::mma_0_acc(qm, km, cm, (p + 1) as int, lane, e) == o(qm, km, cm, p + 1, mma_row(lane, e), mma_col(lane, e)),
{
    next_maxima(qm, km, cm, p, lane);
    fragment(qm, km, cm, p, lane, e);
    attend::mma_0_acc_is(qm, km, cm, (p + 1) as int, lane);
    assert(attend::m0_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int, (lane % 4) as int));
    assert(attend::m1_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int + 8, (lane % 4) as int));
}

/// What the lanes hold is the matrix.
pub proof fn lanes(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
    ensures
        registers(qm, km, cm, n),
        maxima(qm, km, cm, n),
    decreases n,
{
    if n == 0 {
        assert forall|lane: nat| lane < 32 implies (forall|e: nat|
            e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(qm, km, cm, 0, mma_row(lane, e), mma_col(lane, e)))
            && (#[trigger] attend::m0_at(qm, km, cm, 0, lane)) == mx(qm, km, cm, 0, (lane / 4) as int, (lane % 4) as int)
            && attend::m1_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int + 8, (lane % 4) as int) by {
            first(qm, km, cm, lane);
        }
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m1_at(qm, km, cm, 0, lane)) == mx(
            qm,
            km,
            cm,
            0,
            (lane / 4) as int + 8,
            (lane % 4) as int,
        ) by {
            first(qm, km, cm, lane);
        }
        assert forall|lane: nat, e: nat| lane < 32 && e < 4 implies (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(
            qm,
            km,
            cm,
            0,
            mma_row(lane, e),
            mma_col(lane, e),
        ) by {
            first(qm, km, cm, lane);
        }
    } else {
        let p = (n - 1) as nat;
        lanes(qm, km, cm, p);
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m0_at(qm, km, cm, n as int, lane)) == mx(
            qm,
            km,
            cm,
            n,
            (lane / 4) as int,
            (lane % 4) as int,
        ) by {
            next_maxima(qm, km, cm, p, lane);
        }
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m1_at(qm, km, cm, n as int, lane)) == mx(
            qm,
            km,
            cm,
            n,
            (lane / 4) as int + 8,
            (lane % 4) as int,
        ) by {
            next_maxima(qm, km, cm, p, lane);
        }
        assert forall|lane: nat, e: nat| lane < 32 && e < 4 implies (#[trigger] attend::mma_0_acc(
            qm,
            km,
            cm,
            n as int,
            lane,
            e,
        )) == o(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)) by {
            next_register(qm, km, cm, p, lane, e);
        }
    }
}

} // verus!
