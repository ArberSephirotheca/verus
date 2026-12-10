__global__ void tiles(unsigned int n, unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  __assume(((unsigned long)n <= 1000ul));
  // not a fact about the launch in C: n * 64 <= x.len()
  // not a fact about the launch in C: 64 <= out.len()
  __shared__ unsigned int s[64];
  unsigned int acc = 0;
  for (unsigned int t = 0; t < n; t++) {
    s[threadIdx.x] = x[(t * 64) + threadIdx.x];
    __syncthreads();
    acc = (acc + s[(threadIdx.x + 1) % 64]);
    __syncthreads();
  }
  out[threadIdx.x] = acc;
}
