__global__ void aligned(unsigned int n, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  __assume((((unsigned long)n % 32ul) == 0ul));
  // not a fact about the launch in C: 32 <= out.len()
  unsigned int i0 = (blockDim.x * blockIdx.x) + threadIdx.x;
  unsigned int v = threadIdx.x;
  if (i0 < n) {
    v = __shfl_sync(0xffffffffu, v, 0);
  }
  out[threadIdx.x] = v;
}
