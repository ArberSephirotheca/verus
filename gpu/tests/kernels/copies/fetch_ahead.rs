// A fetch that runs ahead of the work, as the loop over the tiles of the attention kernel
// this port aims at has it: two tiles of rows per round, keys and values, each fetched by
// a loop of 16-byte copies. While the block works on the keys of tile t its values are
// still in flight; while it works on the values, the keys of tile t + 1 are. So the copies
// of a loop are in flight where the loop over the tiles begins an iteration, and
// `cp_async_wait(1)` lands the older of the two groups. The values of a tile beyond the
// last are zeros.
// Checked: no data race, no access to a cell of a copy in flight. An iteration is verified
// in stretches, each a function of the expansion. What `out` holds is not derived (the
// kernel has an asynchronous copy in a loop with barriers), and the host claims nothing.
// CUDA:
//   __shared__ unsigned sk[64], sv[64];
//   unsigned acc = 0;
//   for (unsigned r = 0; r < 2; ++r) cp_async16(&sk[8 * threadIdx.x + 4 * r], &k[8 * threadIdx.x + 4 * r]);
//   cp_async_commit();
//   for (unsigned r = 0; r < 2; ++r) cp_async16(&sv[8 * threadIdx.x + 4 * r], &v[8 * threadIdx.x + 4 * r]);
//   cp_async_commit();
//   for (unsigned t = 0; t < n; ++t) {
//     cp_async_wait<1>();                       // the keys of tile t are complete
//     __syncthreads();
//     acc += sk[8 * ((threadIdx.x + 1) % 8) + 5];
//     __syncthreads();                          // before the keys are fetched again
//     for (unsigned r = 0; r < 2; ++r) cp_async16(&sk[..], &k[(t + 1) * 64 + ..]);
//     cp_async_commit();
//     cp_async_wait<1>();                       // the values of tile t are complete
//     __syncthreads();
//     acc += sv[8 * ((threadIdx.x + 1) % 8) + 5];
//     __syncthreads();
//     for (unsigned r = 0; r < 2; ++r) cp_async16_zfill(&sv[..], &v[(t + 1) * 64 + ..], t + 1 < n);
//     cp_async_commit();
//   }
//   cp_async_wait<0>();
//   __syncthreads();
//   out[threadIdx.x] = acc;
use crate::gpu::*;
use vstd::prelude::*;

verus! {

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
    for t in 0..n {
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
    let k = dev.alloc(704);
    let v = dev.alloc(704);
    let out = dev.alloc(8);
    kv::launch(&mut dev, 1, 8, 10, &k, &v, &out);
}

} // verus!
