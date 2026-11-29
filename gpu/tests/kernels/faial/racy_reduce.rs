// After examples/drf/racy-reduce.cu of faial-subgroup:
//   unsigned tid = threadIdx.x;
//   shmem[tid] += shmem[tid+16];
//   shmem[tid] += shmem[tid+8];
//   ...
// A tree reduction without any barrier.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn saxpy_racy(shmem: &Buf)
    requires
        grid_dim() == 1,
        block_dim() + 16 <= shmem.len(),
{
    let tid = thread_idx();
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 16]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 8]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 4]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 2]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
    shmem[tid] = shmem[tid].wrapping_add(shmem[tid + 1]); //~ ERROR[msg:can touch the same cell of `shmem` from two threads in the same phase]
}

} // verus!
