__global__ void clamp_below(float lo, float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  float v = x[threadIdx.x];
  if (v < lo) {
    out[threadIdx.x] = lo;
  } else {
    out[threadIdx.x] = v;
  }
}
