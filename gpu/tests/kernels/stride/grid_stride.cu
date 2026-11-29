__global__ void fill(unsigned int n, unsigned int *a) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: n <= a.len()
  __assume((((unsigned long)gridDim.x * (unsigned long)blockDim.x) <= 4294967295ul));
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= ((unsigned long)gridDim.x * (unsigned long)blockDim.x)));
  for (unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    a[i] = i;
  }
}
