__global__ void saxpy(unsigned int n, unsigned int a, unsigned int *x) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)n < 1024ul));
  // not a fact about the launch in C: n <= x.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  __shared__ unsigned int y[1024];
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i < n) {
    y[i] = ((a * x[i]) + y[i + 1]);
  }
}
