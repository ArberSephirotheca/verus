__global__ void max4(float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 4ul));
  // not a fact about the launch in C: 4 <= x.len()
  // not a fact about the launch in C: 1 <= out.len()
  __shared__ float s[4];
  s[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  unsigned int stride = 2;
  while (stride > 0) {
    if (threadIdx.x < stride) {
      s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + stride]);
    }
    __syncthreads();
    stride = stride / 2;
  }
  if (threadIdx.x == 0) {
    out[0] = s[0];
  }
}
