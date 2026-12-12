// tensor/staged.rs with two registers staged by a loop: thread `31 - L` stores, in
// iteration `i`, what lane `L` needs as register `i` of A. The cell that the lane loads is
// then of one iteration of the loop of one thread, and the kernel states the word as what
// that thread stored in that iteration.
// PTX: st.shared in a loop, bar.sync, ld.shared, mma.sync. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn staged(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(64);
    let m = 31 - thread_idx();
    for i in 0..2 {
        sq[2 * thread_idx() + i] = q[(m / 4 + 8 * i) * 8 + m % 4];
    }
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [sq[2 * (31 - thread_idx())], sq[2 * (31 - thread_idx()) + 1], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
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

/// Element (9, 3): row 9 of A is in the second and the fourth register of lanes 4 to 7, and
/// the second is one of the staged two.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        staged::mma_0_d(qm, km, cm, 0, 9, 3) == mma_bf16_elem(
            9,
            3,
            row(qm, 0, 9),
            row(km, 0, 3),
            f32_of_bits(cm((9 * 8 + 3) as int)),
        ),
{
    reveal(staged::mma_0_d);
    assert(Seq::new(16, |k: int| staged::mma_0_a(qm, km, cm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| staged::mma_0_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let ghost before = dev;
    staged::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
    assert(staged::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    proof {
        element_9_3(qm, km, cm);
    }
    assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), f32_of_bits(cm(75))));
}

} // verus!
