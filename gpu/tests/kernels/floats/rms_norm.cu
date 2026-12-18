__global__ void rms_norm(float *x, float *w, float *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)blockDim.x == 32ul));
  __assume(((unsigned long)gridDim.x <= 64ul));
  // not a fact about the launch in C: grid_dim() * 32 <= x.len()
  // not a fact about the launch in C: grid_dim() * 32 <= y.len()
  // not a fact about the launch in C: 32 <= w.len()
  __shared__ float s[32];
  float v = x[(blockIdx.x * 32) + threadIdx.x];
  s[threadIdx.x] = v * v;
  __syncthreads();
  float acc = 0.0f;
  for (unsigned int j = 0; j < 32; j++) {
    acc = acc + s[j];
  }
  float r = sqrtf(((acc / 32.0f) + 0.000001f));
  y[(blockIdx.x * 32) + threadIdx.x] = (v / r) * w[threadIdx.x];
}
