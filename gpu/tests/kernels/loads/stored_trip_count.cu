__global__ void k(unsigned int *n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 2 <= n.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  unsigned int rounds = n[0];
  for (unsigned int r = 0; r < rounds; r++) {
    y[threadIdx.x] = r;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    n[1] = 0;
  }
}
