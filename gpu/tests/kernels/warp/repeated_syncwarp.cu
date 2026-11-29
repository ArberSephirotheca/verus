__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void repeated_syncwarp(unsigned int *output) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= output.len()
  unsigned int value = threadIdx.x;
  for (unsigned int iteration = 0; iteration < 2; iteration++) {
    value = warp_reduce_sum(value);
    __syncwarp();
  }
  output[threadIdx.x] = value;
}
