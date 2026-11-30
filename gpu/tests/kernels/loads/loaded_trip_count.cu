__global__ void rounds(unsigned int *len, unsigned int *s) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 1 <= len.len()
  // not a fact about the launch in C: block_dim() <= s.len()
  unsigned int n = len[0];
  for (unsigned int i = 0; i < n; i++) {
    s[threadIdx.x] = i;
    __syncthreads();
  }
}
