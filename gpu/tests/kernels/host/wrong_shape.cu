__global__ void per_block(unsigned int *x) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: block_idx() * block_dim() + block_dim() <= x.len()
  __assume(((((unsigned long)blockIdx.x * (unsigned long)blockDim.x) + (unsigned long)blockDim.x) <= 4294967295ul));
  x[(blockIdx.x * blockDim.x) + threadIdx.x] = threadIdx.x;
}
