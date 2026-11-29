__global__ void k(unsigned int n, unsigned int m) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  for (unsigned int r = 0; r < n; r++) {
    for (unsigned int j = 0; j < m; j++) {
      __syncthreads();
    }
  }
}
