__global__ void saxpy(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)n > 0ul));
  // not a fact about the launch in C: n <= y.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() + 1 <= y.len()
  __assume((((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) + 1ul) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  unsigned int f = 0;
  y[i] = 0;
  __syncthreads();
  for (unsigned int j = 1; j < n; j++) {
    f = (f + y[j]);
    __syncthreads();
  }
  y[i + 1] = 0;
}
