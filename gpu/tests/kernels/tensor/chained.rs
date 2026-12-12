// Two multiply-accumulates, the result of the first as the C of the second: `(c + q * kt) +
// q * kt`. What a lane supplies to the second is then not something it loaded: it is its
// fragment of the first result, which every lane can state of every other lane, because the
// kernel says what the lanes supplied to the first. The host learns the element as the
// device's function applied twice.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, twice. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn twice(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let once = mma_bf16(acc, a, b);
    let d = mma_bf16(once, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) of the second result: both instructions take row 9 of `q` and row 3 of
/// `kt`, and the C of the second is the float whose bits lane 5 supplied, the first result.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        twice::mma_1_d(qm, km, cm, 0, 9, 3) == mma_bf16_elem(
            9,
            3,
            row(qm, 0, 9),
            row(km, 0, 3),
            mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), f32_of_bits(cm((9 * 8 + 3) as int))),
        ),
{
    reveal(twice::mma_0_d);
    reveal(twice::mma_1_d);
    assert(Seq::new(16, |k: int| twice::mma_0_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| twice::mma_0_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
    assert(Seq::new(16, |k: int| twice::mma_1_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| twice::mma_1_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
    lemma_f32_of_its_bits(twice::mma_0_d(qm, km, cm, 0, 9, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    twice::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
    assert(twice::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_9_3(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(
        9,
        3,
        row(qm, 0, 9),
        row(km, 0, 3),
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
    ));
}

} // verus!
