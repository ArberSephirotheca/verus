__global__ void gated_rotate(float gain, float *x, float *out) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __assume(((unsigned long)blockDim.x == 64ul));
  // not a fact about the launch in C: 64 <= x.len()
  // not a fact about the launch in C: 64 <= out.len()
  __shared__ float s[64];
  float v = x[threadIdx.x];
  if (gain > 1.0f) {
    s[threadIdx.x] = v * gain;
    __syncthreads();
    v = s[(threadIdx.x + 1) % 64];
  }
  out[threadIdx.x] = v;
}
