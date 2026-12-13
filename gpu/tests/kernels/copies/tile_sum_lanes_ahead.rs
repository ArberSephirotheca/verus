// copies/tile_sum_lanes.rs with the fetch one round ahead of the loads: the tile of round 0
// is fetched before the loop, round `r` waits for its tile and after its second barrier
// issues the copies of tile `r + 1`, and the copies of the last round are waited for after
// the loop. `q` has one tile more than the rounds add up.
// A lane's cell is then one that a copy of the round before staged, or the copy before the
// loop. At each load the expansion names the thread of each of those copies and gives
// every cell of the copy a case; the case that holds says what the copy carried
// (RFC 0015).
// Checked: no data race, no access to a cell of a copy in flight; `out` holds the sums,
// and the host learns a number.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

pub open spec fn part(x: spec_fn(int) -> u32, g: int, t: int, r: nat) -> u32
    decreases r,
{
    if r == 0 {
        0
    } else {
        let at = 128 * (r - 1);
        wadd(wadd(part(x, g, t, (r - 1) as nat), x(at + g * 8 + t)), x(at + (g + 8) * 8 + t))
    }
}

kernel fn attend(q: &Buf, out: &Buf, tiles: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        tiles >= 1,
        tiles <= 4,
        128 * (tiles + 1) <= q.len(),
        32 <= out.len(),
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut acc: u32 = 0;
    cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);
    cp_async_commit();
    for r in 0..tiles
        invariant
            acc == part(|i: int| old(q)[i], (thread_idx() / 4) as int, (thread_idx() % 4) as int, r as nat),
    {
        cp_async_wait(0);
        sync_threads();
        let a0 = sq[g * 8 + t];
        let a1 = sq[(g + 8) * 8 + t];
        acc = acc.wrapping_add(a0).wrapping_add(a1);
        sync_threads();
        cp_async16(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()]);
        cp_async_commit();
    }
    cp_async_wait(0);
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(384);  // two tiles, and the one fetched in the last round
    let out = dev.alloc(32);
    // what lane 5 (g = 1, t = 1) loads of tile 0 and of tile 1
    dev.upload(&q, 9, 1);
    dev.upload(&q, 73, 2);
    dev.upload(&q, 128 + 9, 10);
    dev.upload(&q, 128 + 73, 20);
    attend::launch(&mut dev, 1, 32, &q, &out, 2);
    assert(attend::out_cell(0, 5));
    proof {
        reveal_with_fuel(part, 3);
    }
    let a = dev.download(&out, 5);
    assert(a == 33);
}

} // verus!
