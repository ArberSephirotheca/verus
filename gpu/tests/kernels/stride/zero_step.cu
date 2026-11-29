__global__ void fill(unsigned int n, unsigned int s, unsigned int *a) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: n <= a.len()
  for (unsigned int i = threadIdx.x; i < n; i += s) {
    unsigned int v = a[i];
  }
}
