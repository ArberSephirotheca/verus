__global__ void copy_some(unsigned int *x, unsigned int *out, unsigned int n) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: n <= x.len()
  // not a fact about the launch in C: n <= out.len()
  if (threadIdx.x < n) {
    out[threadIdx.x] = x[threadIdx.x];
  }
}
