__global__ void warp_sum(unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 32 <= x.len()
  // not a fact about the launch in C: 32 <= out.len()
  unsigned int v = x[threadIdx.x];
  unsigned int offset = 16;
  while (offset > 0) {
    v = (v + __shfl_xor_sync(0xffffffffu, v, offset));
    offset = offset / 2;
  }
  out[threadIdx.x] = v;
}
