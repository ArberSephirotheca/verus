// After examples/drf/drf-warp.cu of faial-subgroup (listed there as documented, not checked):
//   unsigned tid = threadIdx.x;
//   int v = 0;
//   v += shmem[tid+16]; __syncwarp();
//   shmem[tid] = v; __syncwarp();
//   v += shmem[tid+8]; __syncwarp();
//   shmem[tid] = v; __syncwarp();
//   ...
// Loads and stores alternate between warp barriers. A warp barrier orders one warp only,
// hence one warp per block.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy_racefree(shmem: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() + 16 <= shmem.len(),
{
    let tid = thread_idx();
    let mut v: u32 = 0;
    v = v.wrapping_add(shmem[tid + 16]);
    sync_warp();
    shmem[tid] = v;
    sync_warp();
    v = v.wrapping_add(shmem[tid + 8]);
    sync_warp();
    shmem[tid] = v;
    sync_warp();
    v = v.wrapping_add(shmem[tid + 4]);
    sync_warp();
    shmem[tid] = v;
    sync_warp();
    v = v.wrapping_add(shmem[tid + 2]);
    sync_warp();
    shmem[tid] = v;
    sync_warp();
    v = v.wrapping_add(shmem[tid + 1]);
    sync_warp();
    shmem[tid] = v;
}

} // verus!
