__global__ void fill(unsigned int n, unsigned int *a) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume((2ul <= (unsigned long)blockDim.x));
  // not a fact about the launch in C: n <= a.len()
  for (unsigned int i = threadIdx.x; i < n; i += blockDim.x - 1) {
    a[i] = i;
  }
}
