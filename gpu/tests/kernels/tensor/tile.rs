// One 16x16 tile of `S = C + Q * K^T` on the tensor cores (RFC 0012): a block of one
// warp, and every lane fills its registers from the buffers by the layout of the fragments
// (A and B as pairs of BF16 in a cell, C and D as floats). `q` holds Q by rows, `kt` holds
// K by rows (B = K^T by columns), eight cells a row.
//
// The kernel is checked for: every lane of a complete warp executes the instruction (the
// participation pass and `complete-warp`), no race, and that every lane supplies what the
// kernel says every lane supplies (`operand-inv`: the words are loads from buffers that no
// thread stores to, at indices of the lane). The host then learns an element of the result as
// the device's function of a row of `q`, a row of `kt` and a cell of `c`: a function that is
// named, not computed (PTX does not give the order of the sixteen sums).
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin: the reference reads `mma_sync` on `wmma` fragments, not registers that a kernel
// fills itself.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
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
    let d = mma_bf16(acc, a, b);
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

/// Element (9, 3) of what the kernel computes, in the host's terms: the device's function of
/// row 9 of `q`, of row 3 of `kt` (`kt` holds B transposed, so that is column 3 of B) and of
/// cell (9, 3) of `c`. Here the layout of the fragments is used: which lane holds which
/// element in which register.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        tile::mma_0_d(qm, km, cm, 0, 9, 3) == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), f32_of_bits(cm((9 * 8 + 3) as int))),
{
    reveal(tile::mma_0_d);
    assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(tile::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_9_3(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32));
}

} // verus!
