__global__ void fill(unsigned int n, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: n <= y.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i >= n) {
    return;
  }
  y[i] = i;
}
