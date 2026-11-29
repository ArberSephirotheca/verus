__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void repeated_barrier(unsigned int *output) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 32ul));
  // not a fact about the launch in C: block_dim() <= output.len()
  __shared__ unsigned int values[32];
  unsigned int value = threadIdx.x;
  for (unsigned int iteration = 0; iteration < 2; iteration++) {
    values[threadIdx.x] = value;
    __syncthreads();
    value = warp_reduce_sum(values[threadIdx.x]);
    __syncthreads();
  }
  output[threadIdx.x] = value;
}
