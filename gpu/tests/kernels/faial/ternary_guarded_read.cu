__global__ void k(unsigned int n, unsigned int *out, unsigned int *s) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= out.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= s.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  unsigned int tid = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (tid > n) {
    s[tid - 1] = 1;
  }
  unsigned int v = ((tid < n) ? s[tid] : 0);
  out[tid] = v;
}
