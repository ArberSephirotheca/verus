__global__ void scatter(unsigned int *a, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= a.len()
  unsigned int target = a[threadIdx.x];
  if (target < 64) {
    out[target] = threadIdx.x;
  }
}
