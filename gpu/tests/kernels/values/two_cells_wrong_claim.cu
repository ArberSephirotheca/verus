__global__ void pairs(unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: 2 * block_dim() <= y.len()
  unsigned int v = x[threadIdx.x];
  y[2 * threadIdx.x] = v;
  y[(2 * threadIdx.x) + 1] = (v + 1);
}
