__global__ void k(unsigned int n, bool flag, unsigned int *dst) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() + n <= dst.len()
  __assume((((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) + (unsigned long)n) <= 4294967295ul));
  unsigned int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  unsigned int idx = i;
  if (flag) {
    idx = i + n;
  }
  dst[idx] = 0;
}
