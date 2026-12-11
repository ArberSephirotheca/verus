__device__ unsigned int f_to_bf16(float x);
__device__ float bf16_to_f(unsigned int h);

__global__ void saxpy16(float a, float *x, float *y, unsigned int *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: 2 * block_dim() <= x.len()
  // not a fact about the launch in C: 2 * block_dim() <= y.len()
  // not a fact about the launch in C: block_dim() <= out.len()
  unsigned int i = threadIdx.x;
  unsigned int lo = f_to_bf16((a * x[2 * i]) + y[2 * i]);
  unsigned int hi = f_to_bf16((a * x[(2 * i) + 1]) + y[(2 * i) + 1]);
  out[i] = lo | (hi << 16);
}
