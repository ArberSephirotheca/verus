__global__ void mm_ids(unsigned int *ids) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 16 <= ids.len()
  __shared__ unsigned int shared[16];
  if ((threadIdx.x % 2) == 0) {
    shared[threadIdx.x / 2] = threadIdx.x;
  }
  unsigned int head = __shfl_sync(0xffffffffu, threadIdx.x, 0);
  __syncwarp();
  if (threadIdx.x < 16) {
    ids[threadIdx.x] = (shared[threadIdx.x] + head);
  }
}
