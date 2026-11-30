__global__ void k(unsigned int *g) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 1 <= g.len()
  if (threadIdx.x == 0) {
    g[0] = threadIdx.x + 1;
  }
  __syncwarp();
  if (g[0] > 0) {
    __syncthreads();
  }
}
