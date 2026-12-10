__global__ void relay(unsigned int n, unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  __assume(((unsigned long)n <= 1000ul));
  // not a fact about the launch in C: 64 <= x.len()
  // not a fact about the launch in C: 64 <= out.len()
  __shared__ unsigned int s[64];
  s[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  unsigned int v = s[threadIdx.x];
  for (unsigned int r = 0; r < n; r++) {
    s[threadIdx.x] = v;
    __syncthreads();
    v = s[threadIdx.x];
  }
  out[threadIdx.x] = v;
}
