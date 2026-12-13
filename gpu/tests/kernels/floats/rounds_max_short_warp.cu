__global__ void pair_max(float *x, float *out, unsigned int rounds) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 48ul));
  __assume(((unsigned long)rounds <= 4ul));
  // not a fact about the launch in C: 64 * rounds <= x.len()
  // not a fact about the launch in C: 64 <= out.len()
  float m = __uint_as_float(4286578688);
  for (unsigned int r = 0; r < rounds; r++) {
    float v = x[(64 * r) + threadIdx.x];
    float w = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    m = fmaxf(m, w);
  }
  out[threadIdx.x] = m;
}
