__global__ void k(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= y.len()
  for (unsigned int j = 0; j < n; j++) {
    if (j == threadIdx.x) {
      return;
    }
  }
  y[threadIdx.x] = 1;
}
