__global__ void clamp(float lo, float hi, float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  float v = x[threadIdx.x];
  if (v < lo) {
    v = lo;
  }
  if (v > hi) {
    v = hi;
  }
  out[threadIdx.x] = v;
}
