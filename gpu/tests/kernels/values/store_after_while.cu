__global__ void after_a_loop(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= y.len()
  unsigned int i = 0;
  while (i < n) {
    i = i + 1;
  }
  y[threadIdx.x] = 1;
}
