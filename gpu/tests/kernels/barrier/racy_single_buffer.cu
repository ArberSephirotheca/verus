__global__ void relax(unsigned int rounds, unsigned int *a) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= a.len()
  unsigned int v = threadIdx.x;
  for (unsigned int r = 0; r < rounds; r++) {
    a[threadIdx.x] = v;
    __syncthreads();
    v = (v + a[(threadIdx.x + 1) % blockDim.x]);
  }
}
