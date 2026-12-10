__global__ void pair_sum(float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  // not a fact about the launch in C: 64 <= x.len()
  // not a fact about the launch in C: 64 <= out.len()
  float v = x[threadIdx.x];
  v = v + __shfl_xor_sync(0xffffffffu, v, 1);
  v = v + __shfl_sync(0xffffffffu, v, 0);
  out[threadIdx.x] = v;
}
