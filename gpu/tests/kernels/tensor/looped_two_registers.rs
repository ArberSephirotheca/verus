// Two registers that a loop carries, each the C of a product of its own in every round and
// each changed after it: an element of the first is halved, and an element of the second
// takes what the first holds in the same round. The author writes no invariant (RFC 0015,
// stage 3). The registers at the head of a round are `mma_0_acc` and `mma_1_acc`, and the
// second is stated by the fragments of both products of the round before: the functions of
// a loop are one group, defined together by recursion on the round. The host learns one
// round of it for lane 5: the element is the sum of the lane's fragments of the two
// products of round 3.
// No twin, as tensor/tile.rs.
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
    let mut e = [1.0; 4];
    for i in 0..4 {
        d = mma_bf16(d, a, b);
        e = mma_bf16(e, a, b);
        d[0] = d[0] * 0.5;
        e[1] = e[1] + d[1];
    }
    d[2] = e[1];
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let s = dev.alloc(128);
    let ghost before = dev;
    rounds::launch(&mut dev, 1, 32, &q, &kt, &s);
    assert(rounds::s_cell(0, 5));
    // lane 5 stores element 1 of its second register where its element 2 of the first goes
    let r = uint_as_float(dev.download(&s, 9 * 8 + 2));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        rounds::mma_1_acc_is(qm, km, 4, 5);
    }
    assert(r == fadd(rounds::mma_1_frag(qm, km, 3, 5, 1), rounds::mma_0_frag(qm, km, 3, 5, 1)));
}

} // verus!
