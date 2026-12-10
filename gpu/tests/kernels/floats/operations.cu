__global__ void operations(float a, float *x, float *y, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  float v = exp2f((x[threadIdx.x] - a));
  v += log2f(y[threadIdx.x]);
  float half = v / 2.0f;
  out[threadIdx.x] = fmaxf(half, -1.0f);
}
