__global__ void gather(unsigned int n, unsigned int *idx, unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= idx.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  // not a fact about the launch in C: n == x.len()
  unsigned int j = idx[threadIdx.x];
  if (j < n) {
    out[threadIdx.x] = x[j];
  }
}
