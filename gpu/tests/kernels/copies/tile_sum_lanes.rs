// The copies of tensor/tile_rounds.rs and two of its loads, with a sum in the place of the
// product: every round fetches a tile of sixteen rows with copies of 16 bytes, and after
// the barrier a lane adds two cells of its fragment.
// The author writes one invariant, about the local `acc`, and nothing about the tile. Lane
// `4g + t` loads cell `t` of the copies of threads `2g` and `2g + 16`: which of the four
// cells of a copy a load reads depends on the thread that loads. The kernel has a lemma
// for each load that says what the cell holds whichever of the four it is, cell
// `128 r + 8g + t` of `q` for the first, and the round is verified in stretches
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
        128 * tiles <= q.len(),
        32 <= out.len(),
{
    let sq = shared_buf(128);
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut acc: u32 = 0;
    for r in 0..tiles
        invariant
            acc == part(|i: int| old(q)[i], (thread_idx() / 4) as int, (thread_idx() % 4) as int, r as nat),
    {
        cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);
        cp_async_commit();
        cp_async_wait(0);
        sync_threads();
        let a0 = sq[g * 8 + t];
        let a1 = sq[(g + 8) * 8 + t];
        acc = acc.wrapping_add(a0).wrapping_add(a1);
        sync_threads();
    }
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(256);  // two tiles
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
