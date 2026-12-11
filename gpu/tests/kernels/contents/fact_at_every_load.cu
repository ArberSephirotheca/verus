__global__ void sums(unsigned int n, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: n <= x.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < x.len() ==> x[i] < 1000
  unsigned int acc = 0;
  for (unsigned int j = 0; j < n; j++) {
    acc = (acc + (x[j] + 1));
  }
  y[threadIdx.x] = acc;
}
