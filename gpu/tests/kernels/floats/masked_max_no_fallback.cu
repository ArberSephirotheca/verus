__global__ void masked_max(unsigned int n, float *x, float *fallback, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  __assume(((unsigned long)n <= 1000ul));
  // not a fact about the launch in C: n * 64 <= x.len()
  // not a fact about the launch in C: 64 <= fallback.len()
  // not a fact about the launch in C: 64 <= out.len()
  __shared__ float s[64];
  float m = __uint_as_float(4286578688);
  for (unsigned int t = 0; t < n; t++) {
    s[threadIdx.x] = x[(t * 64) + threadIdx.x];
    __syncthreads();
    m = fmaxf(m, s[(threadIdx.x + 1) % 64]);
    __syncthreads();
  }
  float r = m;
  if (__float_as_uint(m) == 4286578688) {
    r = fallback[threadIdx.x];
  }
  out[threadIdx.x] = r;
}
