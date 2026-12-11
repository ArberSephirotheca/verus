__device__ unsigned int f_to_bf16(float x);
__device__ float bf16_to_f(unsigned int h);

__global__ void widen(float a, unsigned int *x, float *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  // not a fact about the launch in C: block_dim() <= 2 * x.len()
  // not a fact about the launch in C: block_dim() <= y.len()
  unsigned int i = threadIdx.x;
  unsigned int w = x[i / 2];
  unsigned int h = (((i % 2) == 0) ? (w & 65535) : (w >> 16));
  y[i] = a * bf16_to_f(h);
}
