__global__ void fill_rows(unsigned int *w, unsigned int *m) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 1 <= w.len()
  // not a fact about the launch in C: block_dim() * 64 <= m.len()
  unsigned int stride = w[0];
  if (stride <= 64) {
    for (unsigned int j = 0; j < stride; j++) {
      m[(threadIdx.x * stride) + j] = j;
    }
  }
}
