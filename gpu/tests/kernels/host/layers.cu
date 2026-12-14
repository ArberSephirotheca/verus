__global__ void scale(unsigned int *w, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 4ul));
  // not a fact about the launch in C: 4 <= w.len()
  // not a fact about the launch in C: 4 <= x.len()
  // not a fact about the launch in C: 4 <= y.len()
  y[threadIdx.x] = (w[threadIdx.x] * x[threadIdx.x]);
}
