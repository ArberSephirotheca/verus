__global__ void k(unsigned int *a, unsigned int n) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume((1ul <= (unsigned long)n));
  // not a fact about the launch in C: n <= a.len()
  __assume(((unsigned long)n <= 1000000ul));
  __assume((((unsigned long)gridDim.x * (unsigned long)blockDim.x) <= 1000000ul));
  unsigned int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  unsigned int stride = gridDim.x * blockDim.x;
  unsigned int rounded = (((n - 1) / stride) + 1) * stride;
  for (unsigned int i = idx; i < rounded; i += stride) {
    for (unsigned int j = 0; j < 4; j++) {
      unsigned int li = i + (stride * j);
      if (li < n) {
        a[li] = threadIdx.x;
      }
    }
    __syncthreads();
  }
}
