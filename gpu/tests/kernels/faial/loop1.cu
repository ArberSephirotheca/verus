__global__ void saxpy(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)n > 0ul));
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() + n <= y.len()
  __assume((((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) + (unsigned long)n) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  unsigned int f = 0;
  y[0] = 0;
  for (unsigned int j = 1; j < n; j++) {
    f = (f + y[j]);
  }
  y[i + n] = f;
}
