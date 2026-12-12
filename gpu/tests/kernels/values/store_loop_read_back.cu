__global__ void spread(unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x <= 8ul));
  // not a fact about the launch in C: block_dim() <= y.len()
  __shared__ unsigned int s[64];
  for (unsigned int j = 0; j < 4; j++) {
    s[(4 * threadIdx.x) + j] = (10 * threadIdx.x) + j;
  }
  __syncthreads();
  y[threadIdx.x] = s[(4 * ((threadIdx.x + 1) % blockDim.x)) + 2];
}
