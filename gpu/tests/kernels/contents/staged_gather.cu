__global__ void gather(unsigned int *idx, unsigned int *x, unsigned int *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x == 16ul));
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 16 <= idx.len()
  // not a fact about the launch in C: 16 <= x.len()
  // not a fact about the launch in C: 16 <= y.len()
  // not a fact about the launch in C: forall | i: int | 0 <= i < idx.len() ==> idx[i] < 16
  __shared__ unsigned int s[16];
  s[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  y[threadIdx.x] = s[idx[threadIdx.x]];
}
