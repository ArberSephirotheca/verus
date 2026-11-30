__global__ void k(unsigned int *flag) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= flag.len()
  if (flag[threadIdx.x] > 0) {
    __syncthreads();
  }
}
