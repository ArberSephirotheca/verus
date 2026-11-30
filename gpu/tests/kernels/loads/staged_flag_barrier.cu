__global__ void staged(unsigned int *cfg, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: grid_dim() <= cfg.len()
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= y.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  __shared__ unsigned int s[1];
  if (threadIdx.x == 0) {
    s[0] = cfg[blockIdx.x];
  }
  __syncthreads();
  if (s[0] > 0) {
    __syncthreads();
  }
  y[(blockIdx.x * blockDim.x) + threadIdx.x] = threadIdx.x;
}
