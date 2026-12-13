// fetch_ahead.rs with the invariant of the author and a host that learns a number: keys
// and values of a tile are fetched by loops of 16-byte copies, one group ahead of the
// work (`cp_async_wait(1)` completes the older of two groups), and the loop adds up one
// column of the keys and of the values.
// The copies of the values that the last iteration issues are completed by the wait after
// the loop, the others by a wait of the next iteration: one copy of the kernel is
// completed in a block phase that depends on which iteration issued it, and the expansion
// keeps both cases. The loop over the tiles is verified on its own, with what it needs
// from before it as invariants of the expansion.
// Checked: no data race, no access to a cell of a copy in flight; `out` holds the sums,
// and the host learns a number.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

pub open spec fn partial(k: spec_fn(int) -> u32, v: spec_fn(int) -> u32, c: nat, t: nat) -> u32
    decreases t,
{
    if t == 0 {
        0
    } else {
        wadd(wadd(partial(k, v, c, (t - 1) as nat), k((t - 1) * 64 + c)), v((t - 1) * 64 + c))
    }
}

kernel fn kv(n: u32, k: &Buf, v: &Buf, out: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 8,
        1 <= n,
        n <= 1000,
        (n + 1) * 64 <= k.len(),
        (n + 1) * 64 <= v.len(),
        8 <= out.len(),
{
    let sk = shared_buf(64);
    let sv = shared_buf(64);
    let mut acc = 0u32;
    for r in 0..2 {
        cp_async16(&sk[8 * thread_idx() + 4 * r], &k[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for r in 0..2 {
        cp_async16(&sv[8 * thread_idx() + 4 * r], &v[8 * thread_idx() + 4 * r]);
    }
    cp_async_commit();
    for t in 0..n
        invariant
            acc == partial(|i: int| old(k)[i], |i: int| old(v)[i], 8 * ((thread_idx() + 1) % 8) + 5, t as nat),
    {
        cp_async_wait(1);
        sync_threads();
        acc = acc.wrapping_add(sk[8 * ((thread_idx() + 1) % 8) + 5]);
        sync_threads();
        for r in 0..2 {
            cp_async16(&sk[8 * thread_idx() + 4 * r], &k[(t + 1) * 64 + 8 * thread_idx() + 4 * r]);
        }
        cp_async_commit();
        cp_async_wait(1);
        sync_threads();
        acc = acc.wrapping_add(sv[8 * ((thread_idx() + 1) % 8) + 5]);
        sync_threads();
        for r in 0..2 {
            cp_async16_zfill(&sv[8 * thread_idx() + 4 * r], &v[(t + 1) * 64 + 8 * thread_idx() + 4 * r], t + 1 < n);
        }
        cp_async_commit();
    }
    cp_async_wait(0);
    sync_threads();
    out[thread_idx()] = acc;
}

pub fn host() {
    let mut dev = Device::new();
    let k = dev.alloc(192);
    let v = dev.alloc(192);
    let out = dev.alloc(8);
    dev.upload(&k, 37, 1);
    dev.upload(&v, 37, 2);
    dev.upload(&k, 101, 3);
    dev.upload(&v, 101, 4);
    kv::launch(&mut dev, 1, 8, 2, &k, &v, &out);
    assert(kv::out_cell(0, 3));
    proof {
        reveal_with_fuel(partial, 3);
    }
    let a = dev.download(&out, 3);
    assert(a == 10);
}

} // verus!
