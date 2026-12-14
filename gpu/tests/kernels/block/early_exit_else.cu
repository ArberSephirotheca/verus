__global__ void fill(unsigned int n, unsigned int *y, unsigned int *z) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: n <= y.len()
  // not a fact about the launch in C: n < z.len()
  unsigned int i = threadIdx.x;
  if (i >= n) {
    return;
  } else {
    unsigned int i = threadIdx.x + 1;
    z[i] = 1;
  }
  y[i] = i;
}
