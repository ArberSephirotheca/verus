__device__ unsigned int warp_reduce_sum(unsigned int value);

__global__ void k(float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 32ul));
  // not a fact about the launch in C: 32 <= x.len()
  // not a fact about the launch in C: 32 <= out.len()
  float v = x[threadIdx.x];
  unsigned int w = warp_reduce_sum(v);
  out[threadIdx.x] = w;
}
