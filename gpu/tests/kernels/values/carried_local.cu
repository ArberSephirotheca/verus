__global__ void pair_sum(unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x <= 64ul));
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= x.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= out.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  __shared__ unsigned int s[64];
  unsigned int base = blockIdx.x * blockDim.x;
  unsigned int mine = x[base + threadIdx.x];
  s[threadIdx.x] = mine;
  __syncthreads();
  out[base + threadIdx.x] = (mine + s[(threadIdx.x + 1) % blockDim.x]);
}
