__global__ void k(unsigned int n) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  unsigned int i = 0;
  while (i < n) {
    __syncthreads();
    i = i + 1;
  }
}
