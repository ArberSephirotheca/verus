__global__ void fold(unsigned int *x, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 4ul));
  // not a fact about the launch in C: 4 <= x.len()
  // not a fact about the launch in C: 4 <= out.len()
  __shared__ unsigned int s[4];
  s[threadIdx.x] = (x[threadIdx.x] + 1);
  __syncthreads();
  unsigned int acc = 0;
  for (unsigned int j = 0; j < 4; j++) {
    acc = (acc + s[j]);
  }
  out[threadIdx.x] = acc;
}
