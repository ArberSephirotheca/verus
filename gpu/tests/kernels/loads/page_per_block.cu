__global__ void paged(unsigned int *table, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x <= 16ul));
  // not a fact about the launch in C: grid_dim() <= table.len()
  // not a fact about the launch in C: 4096 <= out.len()
  unsigned int page = table[blockIdx.x];
  if (page < 256) {
    out[(page * 16) + threadIdx.x] = threadIdx.x;
  }
}
