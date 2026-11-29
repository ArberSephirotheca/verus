__global__ void cav21(unsigned int n, unsigned int a, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() + n <= y.len()
  __assume((((unsigned long)blockDim.x + (unsigned long)n) <= 4294967295ul));
  for (unsigned int r = 0; r < n; r++) {
    for (unsigned int i = 0; i < n; i++) {
      y[threadIdx.x] = (a * x[threadIdx.x]);
    }
    __syncthreads();
    for (unsigned int j = 0; j < n; j++) {
      x[threadIdx.x] = y[threadIdx.x + j];
    }
    __syncthreads();
  }
}
