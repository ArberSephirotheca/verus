// tile_rounds_rescaled.rs with the fetch one round ahead, as in tile_ahead_one.rs: the tile
// of the first round is fetched before the loop, and every round, once it has multiplied
// its tile, taken the maxima of its rows and scaled its register, issues the copies of the
// tile of the next round. The shape of the loop over the tiles of the attention kernel this
// port aims at first, with one tile in flight.
// The author writes no invariant, and the author's part is that of tile_rounds_rescaled.rs:
// what the rounds leave does not depend on when a tile is fetched. Two of its lemmas,
// `a_row` and `fragment`, say more of their steps here. As they are there they verify here
// too, at a cost that varied with the seed of the solver.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the product and the shuffles and supplies to a shuffle what the kernel says
// every lane supplies; the host learns element (9, 3) after two tiles.
// No twin, as tensor/tile.rs.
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
    let mut m0: f32 = uint_as_float(0xff80_0000);
    let mut m1: f32 = uint_as_float(0xff80_0000);
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        let mut n0 = acc[0].max(acc[1]);
        let mut n1 = acc[2].max(acc[3]);
        n0 = n0.max(shfl_xor(n0, 1));
        n0 = n0.max(shfl_xor(n0, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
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

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

/// Element (i, j) of the accumulator (sixteen rows, eight columns) before tile `n`: what the
/// host supplied, then what the product on the tile before left there, multiplied by the
/// factor of its row. The factor is the one of the lane that holds the element, lane j / 2
/// of the four lanes of the row.
pub open spec fn o(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 1int,
{
    if n == 0 {
        f32_of_bits(cm(i * 8 + j))
    } else {
        fmul(
            d(qm, km, cm, (n - 1) as nat, i, j),
            fexp2(fsub(mx(qm, km, cm, (n - 1) as nat, i, j / 2), mx(qm, km, cm, n, i, j / 2))),
        )
    }
}

/// Element (i, j) of what the product on tile `n` leaves: a step of the device's function,
/// on row i of the sixteen rows of that tile.
pub open spec fn d(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 2int,
{
    mma_bf16_elem(i, j, row(qm, 128 * (n as int), i), row(km, 0, j), o(qm, km, cm, n, i, j))
}

/// The maximum of row i of that product, as lane t of the four lanes of the row takes it.
/// The device's maximum is not assumed to commute or to associate, so the four lanes do not
/// take the same expression: a lane takes its own two elements (columns 2t and 2t + 1),
/// then the pair of its neighbour, then what the other two lanes have at that point.
pub open spec fn pair(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 3int,
{
    fmax(d(qm, km, cm, n, i, 2 * t), d(qm, km, cm, n, i, 2 * t + 1))
}

pub open spec fn quad(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 4int,
{
    fmax(pair(qm, km, cm, n, i, t), pair(qm, km, cm, n, i, if t % 2 == 0 { t + 1 } else { t - 1 }))
}

pub open spec fn row_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 5int,
{
    fmax(quad(qm, km, cm, n, i, t), quad(qm, km, cm, n, i, (t + 2) % 4))
}

/// The running maximum of row i before tile `n`, as that lane keeps it.
pub open spec fn mx(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 0int,
{
    if n == 0 {
        neg_inf()
    } else {
        fmax(mx(qm, km, cm, (n - 1) as nat, i, t), row_max(qm, km, cm, (n - 1) as nat, i, t))
    }
}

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
    assert forall|k: int| 0 <= k < 16 implies attend::mma_0_a(qm, km, cm, n as int, 0, i, k) == half(
        qm(128 * (n as int) + i * 8 + k / 2),
        (k % 2) as nat,
    ) by {
        // the lane that holds the element, and which of its registers
        let lane = (i % 8) * 4 + (k % 8) / 2;
        assert(lane / 4 == i % 8 && lane % 4 == (k % 8) / 2);
    }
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
    let (i, j) = (mma_row(lane, e), mma_col(lane, e));
    assert(lane % 32 == lane && lane / 32 == 0);
    assert(0 <= i < 16 && 0 <= j < 8);
    attend::mma_0_frag_is(qm, km, cm, n as int, lane, e);
    a_row(qm, km, cm, n, i);
    b_column(qm, km, cm, n, j);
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
proof fn lanes(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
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

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(384);  // two tiles of sixteen rows
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(attend::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        lanes(qm, km, cm, 2);
        assert(attend::mma_0_acc(qm, km, cm, 2, 5, 3) == o(qm, km, cm, 2, mma_row(5, 3), mma_col(5, 3)));
    }
    // what the two rounds leave of element (9, 3)
    assert(r == o(qm, km, cm, 2, 9, 3));
    proof {
        lemma_f32_of_its_bits(3.0f32);
        reveal_with_fuel(o, 3);
        reveal_with_fuel(mx, 3);
    }
    // and its first round, written out: the product on tile 0 from what the host supplied,
    // by the factor of row 9 as lane 5 has it (it holds columns 2 and 3)
    assert(o(qm, km, cm, 1, 9, 3) == fmul(
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
        fexp2(fsub(neg_inf(), fmax(neg_inf(), row_max(qm, km, cm, 0, 9, 1)))),
    ));
}

} // verus!
