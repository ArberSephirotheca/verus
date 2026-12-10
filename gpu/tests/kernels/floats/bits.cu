__global__ void bits(float *x, unsigned int *raw, unsigned int *bits, float *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= raw.len()
  // not a fact about the launch in C: block_dim() <= bits.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  bits[threadIdx.x] = __float_as_uint(x[threadIdx.x] * 2.0f);
  y[threadIdx.x] = __uint_as_float(raw[threadIdx.x]);
}
