// Two products in a row, the skeleton of attention on the tensor cores. The first pair of
// multiply-accumulates gives the scores of sixteen queries against sixteen keys, as floats in
// the registers of the lanes. Each lane turns its scores into weights (`exp2`), converts them
// to BF16 and packs two to a word: the registers of the multiplicand of the second product,
// which multiplies the weights with the values. Its result is converted and packed again and
// stored, two BF16 elements to a cell. The host learns one element of the output as the
// device's functions applied in that order: nothing is loaded from memory in between, so what
// a lane supplies to the second product is something every lane can state of every other lane.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, three times; cvt.rn.bf16.f32 (as
// the instruction the conversion stands for). No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn attend(q: &Buf, kt: &Buf, vt: &Buf, o: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 128,
        vt.len() == 64,
        o.len() == 64,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    // the scores against keys 0 to 7, and against keys 8 to 15
    let k0 = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let k1 = [kt[(g + 8) * 8 + t], kt[(g + 8) * 8 + t + 4]];
    let s0 = mma_bf16([0.0; 4], a, k0);
    let s1 = mma_bf16([0.0; 4], a, k1);
    // the weights of the lane's two queries, as the fragment of a 16 by 16 BF16 matrix
    let p = [
        f_to_bf16(s0[0].exp2()) | (f_to_bf16(s0[1].exp2()) << 16),
        f_to_bf16(s0[2].exp2()) | (f_to_bf16(s0[3].exp2()) << 16),
        f_to_bf16(s1[0].exp2()) | (f_to_bf16(s1[1].exp2()) << 16),
        f_to_bf16(s1[2].exp2()) | (f_to_bf16(s1[3].exp2()) << 16),
    ];
    let v = [vt[g * 8 + t], vt[g * 8 + t + 4]];
    let d = mma_bf16([0.0; 4], p, v);
    o[g * 4 + t] = f_to_bf16(d[0]) | (f_to_bf16(d[1]) << 16);
    o[(g + 8) * 4 + t] = f_to_bf16(d[2]) | (f_to_bf16(d[3]) << 16);
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// The score of query `r` against key `k`: keys 0 to 7 are the first 64 cells of `km`, keys 8
/// to 15 the next 64.
pub open spec fn score(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, r: int, k: int) -> f32 {
    mma_bf16_elem(r, k % 8, row(qm, 0, r), row(km, (k / 8) * 64, k % 8), 0.0f32)
}

/// The weights of query `r`: sixteen BF16 elements.
pub open spec fn weights(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| bf16_of_f32(fexp2(score(qm, km, r, k))))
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

/// The score of query 9 against key `k`, from the product that has the key: both take row 9
/// of `q`, the first the keys 0 to 7 and the second the keys 8 to 15. One lemma for each
/// product, so that a query has the device's function of one product open.
proof fn score_9_low(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, k: int)
    requires
        0 <= k < 8,
    ensures
        attend::mma_0_d(qm, km, 0, 9, k) == score(qm, km, 9, k),
{
    reveal(attend::mma_0_d);
    lemma_f32_of_its_bits(0.0f32);
    assert(Seq::new(16, |i: int| attend::mma_0_a(qm, km, 0, 9, i)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |i: int| attend::mma_0_b(qm, km, 0, i, k)) =~= row(km, 0, k));
}

proof fn score_9_high(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, k: int)
    requires
        8 <= k < 16,
    ensures
        attend::mma_1_d(qm, km, 0, 9, k - 8) == score(qm, km, 9, k),
{
    reveal(attend::mma_1_d);
    lemma_f32_of_its_bits(0.0f32);
    assert(Seq::new(16, |i: int| attend::mma_1_a(qm, km, 0, 9, i)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |i: int| attend::mma_1_b(qm, km, 0, i, k - 8)) =~= row(km, 64, k - 8));
}

proof fn score_9(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, k: int)
    requires
        0 <= k < 16,
    ensures
        k < 8 ==> attend::mma_0_d(qm, km, 0, 9, k) == score(qm, km, 9, k),
        k >= 8 ==> attend::mma_1_d(qm, km, 0, 9, k - 8) == score(qm, km, 9, k),
{
    if k < 8 {
        score_9_low(qm, km, k);
    } else {
        score_9_high(qm, km, k);
    }
}

/// Element (9, 3) of the second product: the weights of query 9 against column 3 of the
/// values. Row 9 of its multiplicand is what the lanes 4 to 7 packed from their scores.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, vm: spec_fn(int) -> u32)
    ensures
        attend::mma_2_d(qm, km, vm, 0, 9, 3) == mma_bf16_elem(
            9,
            3,
            weights(qm, km, 9),
            row(vm, 0, 3),
            0.0f32,
        ),
{
    reveal(attend::mma_2_d);
    halves_of_pairs();
    lemma_f32_of_its_bits(0.0f32);
    assert forall|k: int| 0 <= k < 16 implies #[trigger] attend::mma_2_a(qm, km, vm, 0, 9, k)
        == bf16_of_f32(fexp2(score(qm, km, 9, k))) by {
        score_9(qm, km, k);
    }
    assert(Seq::new(16, |k: int| attend::mma_2_a(qm, km, vm, 0, 9, k)) =~= weights(qm, km, 9));
    assert(Seq::new(16, |k: int| attend::mma_2_b(qm, km, vm, 0, k, 3)) =~= row(vm, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(128);
    let vt = dev.alloc(64);
    let o = dev.alloc(64);
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &kt, &vt, &o);
    assert(attend::o_cell(0, 5));
    // elements (9, 2) and (9, 3) of the output are the two halves of this cell
    let w = dev.download(&o, 9 * 4 + 1);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    let ghost vm = |i: int| before.mem(vt.id(), i);
    proof {
        element_9_3(qm, km, vm);
        lemma_bf16_is_16_bits(attend::mma_2_d(qm, km, vm, 0, 9, 3));
        lemma_half_of_pack16(
            bf16_of_f32(attend::mma_2_d(qm, km, vm, 0, 9, 2)),
            bf16_of_f32(attend::mma_2_d(qm, km, vm, 0, 9, 3)),
        );
    }
    assert(half(w, 1) == bf16_of_f32(
        mma_bf16_elem(9, 3, weights(qm, km, 9), row(vm, 0, 3), 0.0f32),
    ));
}

} // verus!
