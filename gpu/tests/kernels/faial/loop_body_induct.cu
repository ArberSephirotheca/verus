__global__ void k(unsigned int rounds) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((((unsigned long)rounds * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 1024ul));
  __shared__ unsigned int buf[1024];
  unsigned int base = threadIdx.x;
  for (unsigned int t = 0; t < rounds; t++) {
    buf[base] = threadIdx.x;
    base += blockDim.x;
  }
}
