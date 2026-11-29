__global__ void saxpy(unsigned int a, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() + 1 <= y.len()
  unsigned int i = threadIdx.x;
  y[i] = ((a * x[i]) + y[i + 1]);
}
