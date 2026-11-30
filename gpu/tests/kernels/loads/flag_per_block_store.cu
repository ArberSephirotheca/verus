__global__ void k(unsigned int *flag) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: 1 + grid_dim() <= flag.len()
  if (flag[0] > 0) {
    __syncthreads();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    flag[1 + blockIdx.x] = threadIdx.x + 7;
  }
}
