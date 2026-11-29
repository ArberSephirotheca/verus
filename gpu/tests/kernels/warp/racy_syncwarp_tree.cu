__global__ void saxpy_racy(unsigned int *shmem) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 32ul));
  // not a fact about the launch in C: block_dim() + 16 <= shmem.len()
  unsigned int tid = threadIdx.x;
  shmem[tid] = (shmem[tid] + shmem[tid + 16]);
  __syncwarp();
  shmem[tid] = (shmem[tid] + shmem[tid + 8]);
  __syncwarp();
  shmem[tid] = (shmem[tid] + shmem[tid + 4]);
  __syncwarp();
  shmem[tid] = (shmem[tid] + shmem[tid + 2]);
  __syncwarp();
  shmem[tid] = (shmem[tid] + shmem[tid + 1]);
  __syncwarp();
}
