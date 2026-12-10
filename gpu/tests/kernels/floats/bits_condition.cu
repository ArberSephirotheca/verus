__global__ void mask_nan(float a, float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  float v = x[threadIdx.x] * a;
  float r = v;
  if (__float_as_uint(v) == 2143289344) {
    r = 0.0f;
  }
  out[threadIdx.x] = r;
}
