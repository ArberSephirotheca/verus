__global__ void k(float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 32 <= x.len()
  // not a fact about the launch in C: 32 <= out.len()
  float v = x[threadIdx.x];
  unsigned int w = __shfl_xor_sync(0xffffffffu, v, 1);
  out[threadIdx.x] = w;
}
