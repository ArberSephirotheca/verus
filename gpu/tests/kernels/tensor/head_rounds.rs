// One head of attention over the tiles of a cache, without the normalisation: two products
// in a row in every round of a loop with barriers. A round fetches a tile of sixteen keys
// and the tile of their values, and passes a barrier. The first pair of multiply-accumulates
// gives the scores of sixteen queries against the keys of the tile, as floats in the
// registers of the lanes. Each lane turns its scores into weights (`exp2`), converts them to
// BF16 and packs two to a word: the registers of the multiplicand of the second product,
// which multiplies the weights with the values of the tile and accumulates over the rounds.
// The author writes no invariant. The first two products accumulate into no register: what
// the lanes supply to them are values of the round (the queries, and the keys that the
// copies of the round carried), so they are stated for every round, and what the lanes
// supply to the third is made of their results in the same round.
// Checked: no data race, no access to a cell of a copy in flight, every lane of the warp
// executes the three instructions; `o` holds what the rounds accumulated, and the host
// learns element (9, 3) after two tiles: the weights of query 9 against the keys of tile 1
// times the values of tile 1, accumulated on the same of tile 0.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, three times a round;
// cvt.rn.bf16.f32 (as the instruction the conversion stands for). No twin, as tensor/tile.rs.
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
    for r in 0..tiles {
        cp_async16(&sk[4 * thread_idx()], &kt[128 * r + 4 * thread_idx()]);
        cp_async16(&sv[4 * thread_idx()], &vt[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        // the scores against keys 0 to 7 of the tile, and against keys 8 to 15
        let k0 = [sk[g * 8 + t], sk[g * 8 + t + 4]];
        let k1 = [sk[(g + 8) * 8 + t], sk[(g + 8) * 8 + t + 4]];
        let s0 = mma_bf16([0.0; 4], a, k0);
        let s1 = mma_bf16([0.0; 4], a, k1);
        // the weights of the lane's two queries, as the fragment of a 16 by 16 BF16 matrix
        let p = [
            f_to_bf16(s0[0].exp2()) | (f_to_bf16(s0[1].exp2()) << 16),
            f_to_bf16(s0[2].exp2()) | (f_to_bf16(s0[3].exp2()) << 16),
            f_to_bf16(s1[0].exp2()) | (f_to_bf16(s1[1].exp2()) << 16),
            f_to_bf16(s1[2].exp2()) | (f_to_bf16(s1[3].exp2()) << 16),
        ];
        let v = [sv[g * 8 + t], sv[g * 8 + t + 4]];
        acc = mma_bf16(acc, p, v);
        sync_threads();
    }
    o[g * 8 + 2 * t] = acc[0];
    o[g * 8 + 2 * t + 1] = acc[1];
    o[(g + 8) * 8 + 2 * t] = acc[2];
    o[(g + 8) * 8 + 2 * t + 1] = acc[3];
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

/// The weights of query `r` on tile `n`: sixteen BF16 elements.
pub open spec fn weights(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| bf16_of_f32(fexp2(score(qm, km, n, r, k))))
}

/// Element (9, 3) of the output after the tiles `0..n`: every tile is a step of the device's
/// function, on the weights of query 9 on that tile and column 3 of its values.
pub open spec fn after(
    qm: spec_fn(int) -> u32,
    km: spec_fn(int) -> u32,
    vm: spec_fn(int) -> u32,
    n: nat,
) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        mma_bf16_elem(
            9,
            3,
            weights(qm, km, n - 1, 9),
            row(vm, 128 * (n - 1), 3),
            after(qm, km, vm, (n - 1) as nat),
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

/// Lane 5 holds element (9, 3) in the fourth element of its register. In a round, row 9 of
/// the multiplicand of the third product is what the lanes 4 to 7 packed from their scores
/// of that round.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32, n: nat)
    ensures
        attend::mma_2_acc(qm, km, vm, n as int, 5, 3) == after(qm, km, vm, n),
    decreases n,
{
    reveal(attend::mma_2_d);
    if n > 0 {
        element_9_3(qm, km, vm, (n - 1) as nat);
        halves_of_pairs();
        assert forall|k: int| 0 <= k < 16 implies #[trigger] attend::mma_2_a(qm, km, vm, n - 1, 0, 9, k)
            == bf16_of_f32(fexp2(score(qm, km, n - 1, 9, k))) by {
            score_9(qm, km, n - 1, k);
        }
        assert(Seq::new(16, |k: int| attend::mma_2_a(qm, km, vm, n - 1, 0, 9, k)) =~= weights(qm, km, n - 1, 9));
        assert(Seq::new(16, |k: int| attend::mma_2_b(qm, km, vm, n - 1, 0, k, 3)) =~= row(vm, 128 * (n - 1), 3));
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
        element_9_3(qm, km, vm, 2);
        reveal_with_fuel(after, 3);
    }
    // the weights on tile 0 times its values, then the same of tile 1 accumulated on it
    assert(r == mma_bf16_elem(
        9,
        3,
        weights(qm, km, 1, 9),
        row(vm, 128, 3),
        mma_bf16_elem(9, 3, weights(qm, km, 0, 9), row(vm, 0, 3), 0.0f32),
    ));
}

} // verus!
