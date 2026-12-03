__global__ void fill_rows(unsigned int stride, unsigned int *m) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() * stride <= m.len()
  __assume((((unsigned long)blockDim.x * (unsigned long)stride) <= 4294967295ul));
  for (unsigned int j = 0; j < stride; j++) {
    m[(threadIdx.x * stride) + j] = j;
  }
}
