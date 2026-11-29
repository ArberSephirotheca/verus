__global__ void shift(unsigned int n, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= (unsigned long)n));
  // not a fact about the launch in C: n + 1 <= x.len()
  // not a fact about the launch in C: n <= y.len()
  y[threadIdx.x] = x[threadIdx.x + 1];
}
