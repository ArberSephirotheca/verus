// Paper benchmark X5, after examples/drf/racy-warp.cu of faial-subgroup ("incorrect use of
// __syncwarp()"; listed there as documented, not checked):
//   shmem[tid] += shmem[tid+16]; __syncwarp();
//   shmem[tid] += shmem[tid+8];  __syncwarp();
//   ...
// In each warp phase thread t stores shmem[t] and loads the cell another thread stores.
//@ oracle: --subgroup-size=32 --block-dim=32
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy_racy(shmem: &Buf)
    requires
        grid_dim() == 1,
        block_dim() <= 32,
        block_dim() + 16 <= shmem.len(),
{
    let tid = thread_idx();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 16]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    sync_warp();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 8]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    sync_warp();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 4]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    sync_warp();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 2]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    sync_warp();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 1]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    sync_warp();
}

} // verus!
