// Registers that are not loaded whole: an accumulator that starts as zeros (`[0.0; 4]`) and
// gets two of its elements assigned, and a register of B with one word from a parameter.
// What a lane supplies is then a load, a literal, a parameter or an operation on those, and
// the kernel says so of every lane. The host learns element (1, 3): its C is the parameter
// `x`, and the upper half of its column of B is the two halves of `n`.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn patched(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>, n: u32, x: f32)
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
    let mut acc = [0.0; 4];
    acc[0] = c[g * 8 + 2 * t];
    acc[1] = x;
    acc[3] = acc[0] * 2.0;
    let mut b2 = b;
    b2[1] = n;
    let d = mma_bf16(acc, a, b2);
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

/// Column 3 of B: its lower half from row 3 of `kt`, its upper half the two halves of `n`.
pub open spec fn column_3(km: spec_fn(int) -> u32, n: u32) -> Seq<u32> {
    Seq::new(
        16,
        |k: int|
            if k < 8 {
                half(km(3 * 8 + k / 2), (k % 2) as nat)
            } else {
                half(n, (k % 2) as nat)
            },
    )
}

proof fn element_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: u32, x: f32)
    ensures
        patched::mma_0_d(qm, km, cm, n, x, 0, 1, 3) == mma_bf16_elem(1, 3, row(qm, 0, 1), column_3(km, n), x),
{
    reveal(patched::mma_0_d);
    assert(Seq::new(16, |k: int| patched::mma_0_a(qm, km, cm, n, x, 0, 1, k)) =~= row(qm, 0, 1));
    assert(Seq::new(16, |k: int| patched::mma_0_b(qm, km, cm, n, x, 0, k, 3)) =~= column_3(km, n));
    lemma_f32_of_its_bits(x);
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let ghost before = dev;
    patched::launch(&mut dev, 1, 32, &q, &kt, &c, &s, 7, 1.5);
    // element (1, 3) of the result is element 1 of the fragment of lane 5
    assert(patched::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 1 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_1_3(qm, km, |i: int| before.mem(c.id(), i), 7, 1.5f32);
    }
    assert(r == mma_bf16_elem(1, 3, row(qm, 0, 1), column_3(km, 7), 1.5f32));
}

} // verus!
