// fetch_ahead_two_halves.rs with the invariant of the author and a host that learns a
// number: the tiles are fetched one ahead into two shared arrays in turn, each thread's
// row by a loop of 16-byte copies, and the loop adds up one column of the input.
// At a load the expansion asks which copy filled the cell in the block phase before: one
// of the copies before the loop (for tile 0) or one of the previous iteration, issued
// under the condition that the tile is an even or an odd one; of the two copies of a row
// and the four cells of each, the one that covers the cell. The stretches in which an
// iteration is verified carry what `acc` holds and what the loads found.
// Checked: no data race, no access to a cell of a copy in flight; `out` holds the sums,
// and the host learns a number.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

pub open spec fn partial(x: spec_fn(int) -> u32, c: nat, t: nat) -> u32
    decreases t,
{
    if t == 0 {
        0
    } else {
        wadd(partial(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}

kernel fn ahead(n: u32, x: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        n * 64 <= x.len(),
        8 <= out.len(),
{
    let s0 = shared_buf(64);
    let s1 = shared_buf(64);
    let mut acc = 0u32;
    for r in 0..2 {
        cp_async16(&s0[8 * thread_idx() + 4 * r], &x[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for t in 0..n
        invariant
            acc == partial(|i: int| old(x)[i], 8 * ((thread_idx() + 1) % 8) + 5, t as nat),
    {
        if t + 1 < n {
            if (t + 1) % 2 == 0 {
                for r in 0..2 {
                    cp_async16(&s0[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            } else {
                for r in 0..2 {
                    cp_async16(&s1[8 * thread_idx() + 4 * r], &x[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
                }
            }
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        if t % 2 == 0 {
            acc = acc.wrapping_add(s0[8 * ((thread_idx() + 1) % 8) + 5]);
        } else {
            acc = acc.wrapping_add(s1[8 * ((thread_idx() + 1) % 8) + 5]);
        }
        sync_threads();
    }
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(8);
    dev.upload(&x, 37, 10);
    dev.upload(&x, 101, 20);
    ahead::launch(&mut dev, 1, 8, 2, &x, &out);
    assert(ahead::out_cell(0, 3));
    proof {
        reveal_with_fuel(partial, 3);
    }
    let a = dev.download(&out, 3);
    assert(a == 30);
}

} // verus!
