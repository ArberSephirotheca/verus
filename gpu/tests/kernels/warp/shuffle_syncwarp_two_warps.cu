__global__ void syncwarp_orders_memory_after_shuffle(unsigned int *output) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 64ul));
  // not a fact about the launch in C: block_dim() <= output.len()
  __shared__ unsigned int scratch[1];
  if (threadIdx.x == 0) {
    scratch[0] = threadIdx.x;
  }
  unsigned int value = __shfl_sync(0xffffffffu, threadIdx.x, 0);
  __syncwarp();
  output[threadIdx.x] = (scratch[0] + value);
}
