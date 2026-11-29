__global__ void k(unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 3ul));
  // not a fact about the launch in C: 1 <= y.len()
  unsigned int i = threadIdx.x;
  if (!((i & 1) != 0)) {
    y[0] = i;
  }
}
