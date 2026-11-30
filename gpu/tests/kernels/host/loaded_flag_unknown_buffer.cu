__global__ void gated(unsigned int *flag, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 1 <= flag.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  if (flag[0] > 0) {
    __syncthreads();
  }
  y[threadIdx.x] = threadIdx.x;
}
