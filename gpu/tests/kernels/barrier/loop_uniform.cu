__global__ void k(unsigned int count) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  for (unsigned int i = 0; i < count; i++) {
    __syncthreads();
  }
}
