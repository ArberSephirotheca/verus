__global__ void pingpong(unsigned int rounds, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  unsigned int v = threadIdx.x;
  for (unsigned int r = 0; r < rounds; r++) {
    if ((r % 2) == 0) {
      x[threadIdx.x] = v;
    } else {
      y[threadIdx.x] = v;
    }
    __syncthreads();
    unsigned int neighbour = (threadIdx.x + 1) % blockDim.x;
    if ((r % 2) == 0) {
      v = (v + x[neighbour]);
    } else {
      v = (v + y[neighbour]);
    }
  }
}
