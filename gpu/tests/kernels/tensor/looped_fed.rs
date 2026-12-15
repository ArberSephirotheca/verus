// Two registers that a loop accumulates into, where what one product takes is made of what
// the iteration has done before it: `e` is halved in an element before its product takes it,
// and the A of the second product has an element that the first one returned and one of the
// register `d` that the product itself accumulates into, as bits. No barrier, no local
// besides. The functions of the iteration are defined by recursion (`mma_0_held` what the
// first product takes as C, `mma_1_ab` what the second takes as A and B), and the author
// writes no invariant.
// The host learns element (1, 2) of `e`, which lane 5 holds first in its register: halved
// before each of the three products.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, twice, and mul.f32 in a loop. No
// twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn rounds(q: &Buf, kt: &Buf, s: &Buf<f32>, z: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        s.len() == 32,
        z.len() == 32,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let mut e = [0.0; 4];
    let mut d = [0.0; 4];
    for i in 0..3 {
        let half = [e[0] * 0.5, e[1], e[2], e[3]];
        e = mma_bf16(half, a, b);
        let fed = [float_as_uint(e[0]), float_as_uint(d[1]), a[2], a[3]];
        d = mma_bf16(d, fed, b);
    }
    s[thread_idx()] = e[0];
    z[thread_idx()] = d[0];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (1, 2) of the first register after `n` iterations: each takes a half of it.
pub open spec fn halved(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat) -> f32
    decreases n,
{
    if n == 0 {
        0.0f32
    } else {
        mma_bf16_elem(1, 2, row(qm, 0, 1), row(km, 0, 2), fmul(halved(qm, km, (n - 1) as nat), 0.5f32))
    }
}

proof fn lane_5(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, n: nat)
    ensures
        rounds::mma_0_acc(qm, km, n as int, 5, 0) == halved(qm, km, n),
    decreases n,
{
    rounds::mma_0_acc_is(qm, km, n as int, 5);
    if n > 0 {
        lane_5(qm, km, (n - 1) as nat);
        rounds::mma_0_held_is(qm, km, n - 1, 5);
        rounds::mma_0_frag_is(qm, km, n - 1, 5, 0);
        assert(Seq::new(16, |k: int| rounds::mma_0_a(qm, km, n - 1, 0, 1, k)) =~= row(qm, 0, 1));
        assert(Seq::new(16, |k: int| rounds::mma_0_b(qm, km, n - 1, 0, k, 2)) =~= row(km, 0, 2));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let s = dev.alloc(32);
    let z = dev.alloc(32);
    let ghost before = dev;
    rounds::launch(&mut dev, 1, 32, &q, &kt, &s, &z);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    assert(rounds::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 5));
    proof {
        lane_5(qm, km, 3);
    }
    assert(r == halved(qm, km, 3));
}

} // verus!
