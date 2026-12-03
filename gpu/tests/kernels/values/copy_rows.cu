__global__ void bump_rows(unsigned int w, unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() * w <= x.len()
  // not a fact about the launch in C: block_dim() * w <= out.len()
  __assume((((unsigned long)blockDim.x * (unsigned long)w) <= 4294967295ul));
  for (unsigned int j = 0; j < w; j++) {
    out[(threadIdx.x * w) + j] = (x[(threadIdx.x * w) + j] + 1);
  }
}
