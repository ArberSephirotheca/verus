// An accumulator over four multiply-accumulates in a loop: `d = mma_bf16(d, a, b)`, the
// result of one iteration is the C of the next. No invariant is written. The kernel says
// what every lane supplies in every iteration: its registers of A and B, and the bits of what
// its register `d` holds at the head of the iteration, which is a function defined by
// recursion on the loop variable (`mma_0_acc`: before the first iteration zero, then the
// lane's fragment of what the instruction computed in the iteration before). After the loop
// the register is `mma_0_acc` at the last value of the variable, and that is what the host
// learns of a cell: here, by an induction of its own, element (9, 3) as the device's
// function applied four times to row 9 of `q` and row 3 of `kt`.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, four times. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rounds(q: &Buf, kt: &Buf, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let mut d = [0.0; 4];
    for i in 0..4 {
        d = mma_bf16(d, a, b);
    }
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

/// Element (9, 3) after `n` rounds, in the host's terms.
pub open spec fn after(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), after(qm, km, (n - 1) as nat))
    }
}

/// Lane 5 holds element (9, 3) in the fourth element of its register: what the register
/// holds at the head of iteration `n` is `after(.., n)`. Every round takes row 9 of `q` and
/// row 3 of `kt`.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat)
    ensures
        rounds::mma_0_acc(qm, km, n as int, 5, 3) == after(qm, km, n),
    decreases n,
{
    reveal(rounds::mma_0_d);
    if n > 0 {
        element_9_3(qm, km, (n - 1) as nat);
        assert(Seq::new(16, |k: int| rounds::mma_0_a(qm, km, n - 1, 0, 9, k)) =~= row(qm, 0, 9));
        assert(Seq::new(16, |k: int| rounds::mma_0_b(qm, km, n - 1, 0, k, 3)) =~= row(km, 0, 3));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let s = dev.alloc(128);
    let ghost before = dev;
    rounds::launch(&mut dev, 1, 32, &q, &kt, &s);
    assert(rounds::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_9_3(qm, km, 4);
    }
    assert(r == after(qm, km, 4));
}

} // verus!
