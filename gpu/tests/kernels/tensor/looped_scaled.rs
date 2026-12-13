// A loop that does more to its register than accumulate: after the multiply-accumulate each
// iteration halves an element. The register is still a function of the iteration (RFC 0015,
// stage 3), and no invariant is written: what the register holds at the head of an iteration
// is `mma_0_acc`, before the first iteration zero and then, element by element, what the
// iteration before left of the lane's fragment of its product (`mma_0_frag`), the first
// element by a half. The kernel has a lemma that says so of an iteration (`mma_0_acc_is`)
// and one that says the fragment as the device's function (`mma_0_frag_is`); the functions
// themselves stay folded. The host learns a cell from them: here, by an induction of its
// own, element (1, 2), which lane 5 holds first in its register and halves in every round.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 and mul.f32 in a loop. No twin,
// as tensor/tile.rs.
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
        d[0] = d[0] * 0.5;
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

/// Element (1, 2) after `n` rounds, in the host's terms: a half of what the product leaves.
pub open spec fn halved(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        fmul(mma_bf16_elem(1, 2, row(qm, 0, 1), row(km, 0, 2), halved(qm, km, (n - 1) as nat)), 0.5f32)
    }
}

/// Element (9, 3) after `n` rounds: the element is not halved.
pub open spec fn whole(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), whole(qm, km, (n - 1) as nat))
    }
}

/// Lane 5 holds element (1, 2) in the first element of its register and element (9, 3) in
/// the fourth.
proof fn lane_5(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat)
    ensures
        rounds::mma_0_acc(qm, km, n as int, 5, 0) == halved(qm, km, n),
        rounds::mma_0_acc(qm, km, n as int, 5, 3) == whole(qm, km, n),
    decreases n,
{
    rounds::mma_0_acc_is(qm, km, n as int, 5);
    if n > 0 {
        lane_5(qm, km, (n - 1) as nat);
        rounds::mma_0_frag_is(qm, km, n - 1, 5, 0);
        rounds::mma_0_frag_is(qm, km, n - 1, 5, 3);
        assert(Seq::new(16, |k: int| rounds::mma_0_a(qm, km, n - 1, 0, 1, k)) =~= row(qm, 0, 1));
        assert(Seq::new(16, |k: int| rounds::mma_0_b(qm, km, n - 1, 0, k, 2)) =~= row(km, 0, 2));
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
    let h = uint_as_float(dev.download(&s, 1 * 8 + 2));
    let w = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        lane_5(qm, km, 4);
    }
    assert(h == halved(qm, km, 4));
    assert(w == whole(qm, km, 4));
}

} // verus!
