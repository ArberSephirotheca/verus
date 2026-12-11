__global__ void split(unsigned int *x, unsigned int *lo, unsigned int *hi) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= lo.len()
  // not a fact about the launch in C: block_dim() <= hi.len()
  unsigned int w = x[threadIdx.x];
  lo[threadIdx.x] = w & 65535;
  hi[threadIdx.x] = w >> 16;
}
