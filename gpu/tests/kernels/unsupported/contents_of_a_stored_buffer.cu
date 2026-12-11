__global__ void bump(unsigned int *x) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= x.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < x.len() ==> x[i] < 1000
  x[threadIdx.x] = x[threadIdx.x] + 1;
}
