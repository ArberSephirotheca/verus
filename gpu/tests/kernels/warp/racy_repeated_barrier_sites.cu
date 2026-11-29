__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void repeated_barrier_sites(unsigned int iterations, unsigned int *output) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 32ul));
  // not a fact about the launch in C: block_dim() <= output.len()
  __shared__ unsigned int row_state[1];
  if (threadIdx.x == 0) {
    row_state[0] = 0;
  }
  __syncthreads();
  unsigned int value = 0;
  for (unsigned int iteration = 0; iteration < iterations; iteration++) {
    unsigned int previous = row_state[0];
    value = warp_reduce_sum((previous + threadIdx.x));
    if (threadIdx.x == 0) {
      row_state[0] = value;
    }
    __syncthreads();
  }
  output[threadIdx.x] = value;
}
