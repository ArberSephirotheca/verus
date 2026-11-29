__global__ void k(unsigned int n, unsigned int *y, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= y.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  if (n == 0) {
    return;
  }
  y[threadIdx.x] = n;
  __syncthreads();
  out[threadIdx.x] = y[(threadIdx.x + 1) % blockDim.x];
}
