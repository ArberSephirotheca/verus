// A second implementation of `gpu/spec/tile_scores.rs`: the tile of a round is fetched during
// the round before, so the copies are in flight while the product of that round runs. The
// kernel is the one of gpu/tests/kernels/tensor/tile_ahead_rescaled.rs, for up to 4096 tiles.
// The specification, the proof (tile_scores_proof.rs) and the host function are those of
// tile_scores_rounds.rs, word for word.
use crate::gpu::*;
use crate::host::*;
use crate::spec::tile_scores::*;
use vstd::prelude::*;

#[path = "tile_scores_proof.rs"]
mod proof;

verus! {

kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4096,
        128 * (tiles + 1) <= q.len(),
        k.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
    let mut m0: f32 = uint_as_float(0xff80_0000);
    let mut m1: f32 = uint_as_float(0xff80_0000);
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    for r in 0..tiles {
        cp_async_wait(0);
        sync_threads();
        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
        acc = mma_bf16(acc, a, b);
        let mut n0 = acc[0].max(acc[1]);
        let mut n1 = acc[2].max(acc[3]);
        n0 = n0.max(shfl_xor(n0, 1));
        n0 = n0.max(shfl_xor(n0, 2));
        n1 = n1.max(shfl_xor(n1, 1));
        n1 = n1.max(shfl_xor(n1, 2));
        let p0 = m0;
        let p1 = m1;
        m0 = m0.max(n0);
        m1 = m1.max(n1);
        let f0 = (p0 - m0).exp2();
        let f1 = (p1 - m1).exp2();
        acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
        sync_threads();
        cp_async16(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()]);
        cp_async_commit();
    }
    cp_async_wait(0);
    s[g * 8 + 2 * t] = acc[0];
    s[g * 8 + 2 * t + 1] = acc[1];
    s[(g + 8) * 8 + 2 * t] = acc[2];
    s[(g + 8) * 8 + 2 * t + 1] = acc[3];
}

pub struct Impl;

impl TileScores for Impl {
    fn run(dev: &mut Device, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) {
        let ghost before = *dev;
        attend::launch(dev, 1, 32, q, k, c, s, tiles);
        let ghost qm = |a: int| before.mem(q.id(), a);
        let ghost km = |a: int| before.mem(k.id(), a);
        let ghost cm = |a: int| before.mem(c.id(), a);
        proof {
            proof::lanes(qm, km, cm, tiles as nat);
            assert forall|i: int| 0 <= i < 128 implies f32_of_bits(#[trigger] dev.mem(s.id(), i)) == o(
                qm,
                km,
                cm,
                tiles as nat,
                i / 8,
                i % 8,
            ) by {
                // element (r, j) is element e of the register of the lane that holds it
                let r = i / 8;
                let j = i % 8;
                let lane = ((r % 8) * 4 + j / 2) as nat;
                let e = (j % 2 + if r < 8 { 0int } else { 2int }) as nat;
                assert(lane < 32 && e < 4);
                assert(mma_row(lane, e) == r && mma_col(lane, e) == j);
                assert(attend::s_cell(0, lane));
                assert(attend::mma_0_acc(qm, km, cm, tiles as int, lane, e) == o(qm, km, cm, tiles as nat, r, j));
                let base = 8 * (lane / 4) + 2 * (lane % 4);
                assert(i == base + (if e == 0 { 0int } else if e == 1 { 1int } else if e == 2 { 64int } else { 65int }));
                assert(f32_of_bits(dev.mem(s.id(), i)) == attend::mma_0_acc(qm, km, cm, tiles as int, lane, e));
            }
        }
    }
}

} // verus!
