__global__ void k(unsigned int n) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)n <= 256ul));
  __shared__ unsigned int a[256];
  for (unsigned int i = 0; i < n; i++) {
    __syncthreads();
    a[i] = threadIdx.x;
  }
}
