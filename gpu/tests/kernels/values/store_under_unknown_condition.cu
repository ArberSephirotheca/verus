__global__ void under_a_condition(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= y.len()
  unsigned int c = 0;
  for (unsigned int i = 0; i < n; i++) {
    c = i;
  }
  if (c > 2) {
    y[threadIdx.x] = 1;
  }
}
