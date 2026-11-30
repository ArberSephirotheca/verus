__global__ void gated_shuffle(unsigned int *mode, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  // not a fact about the launch in C: 2 <= mode.len()
  // not a fact about the launch in C: 64 <= x.len()
  // not a fact about the launch in C: 64 <= y.len()
  unsigned int v = x[threadIdx.x];
  if (mode[threadIdx.x / 32] == 1) {
    v = (v + __shfl_xor_sync(0xffffffffu, v, 1));
  }
  y[threadIdx.x] = v;
}
